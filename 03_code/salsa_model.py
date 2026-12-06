# -*- coding: utf-8 -*-
"""SalsaNextLite backbone and optional depth-guided final upsampling.

This module is pure and free of training/config side effects so inference,
diagnostic scripts, and trainers can import it safely on any machine.
"""

import math
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(in_c, out_c, k=3, stride=1, pad=1, dilation=1):
    """Standard Conv-BN-ReLU block without bias."""
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride, pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    """SalsaNext residual block: two 3x3 conv layers plus identity skip."""

    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            conv_bn_relu(ch, ch),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + x)


class DilatedContext(nn.Module):
    """Multi-branch dilated context aggregation used in SalsaNextLite."""

    def __init__(self, ch, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(ch, ch // 4, 3, 1, d, d) for d in dilations]
        )
        self.fuse = conv_bn_relu((ch // 4) * len(dilations), ch, 1, 1, 0)

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


def compute_coarse_grid(range_img, mask):
    """Compute 2x2 coarse-cell valid range medians, valid counts, and depth spans.

    For even valid sample counts (2 or 4), the median is the mean of the two
    middle sorted values. Cells with zero valid returns are marked invalid.
    """
    if range_img.ndim != 3 or mask.shape != range_img.shape:
        raise ValueError("expected matching (B, H, W) range_img and mask")
    bsz, height, width = range_img.shape
    if height % 2 or width % 2:
        raise ValueError(f"expected even height and width, got {(height, width)}")

    r = range_img.float()
    m = mask.bool() & torch.isfinite(r) & (r > 0)
    block_r = r.view(bsz, height // 2, 2, width // 2, 2).permute(0, 1, 3, 2, 4).reshape(
        bsz, height // 2, width // 2, 4
    )
    block_m = m.view(bsz, height // 2, 2, width // 2, 2).permute(0, 1, 3, 2, 4).reshape(
        bsz, height // 2, width // 2, 4
    )

    count = block_m.sum(dim=-1)
    coarse_valid = count > 0

    pos_inf = torch.full_like(block_r, float("inf"))
    neg_inf = torch.full_like(block_r, float("-inf"))
    sorted_vals, _ = torch.where(block_m, block_r, pos_inf).sort(dim=-1)

    med = torch.zeros((bsz, height // 2, width // 2), device=r.device, dtype=torch.float32)
    med = torch.where(count == 1, sorted_vals[..., 0], med)
    med = torch.where(count == 2, 0.5 * (sorted_vals[..., 0] + sorted_vals[..., 1]), med)
    med = torch.where(count == 3, sorted_vals[..., 1], med)
    med = torch.where(count == 4, 0.5 * (sorted_vals[..., 1] + sorted_vals[..., 2]), med)

    r_max = torch.where(block_m, block_r, neg_inf).amax(dim=-1)
    r_min = torch.where(block_m, block_r, pos_inf).amin(dim=-1)
    span = torch.where(count >= 2, r_max - r_min, torch.zeros_like(med))
    return med, coarse_valid, count, span


@lru_cache(maxsize=8)
def _bilinear_grid_cpu(height, width, hc, wc):
    """Exact PyTorch bilinear (align_corners=False) neighbor slots, deduplicated."""
    with torch.inference_mode(False):
        rows = torch.arange(height, dtype=torch.float32)
        cols = torch.arange(width, dtype=torch.float32)
        u = ((rows + 0.5) * (hc / float(height)) - 0.5).clamp(0.0, max(hc - 1, 0))
        v = ((cols + 0.5) * (wc / float(width)) - 0.5).clamp(0.0, max(wc - 1, 0))

        i0 = torch.floor(u).long()
        j0 = torch.floor(v).long()
        i1 = (i0 + 1).clamp(max=hc - 1)
        j1 = (j0 + 1).clamp(max=wc - 1)
        wy1 = u - i0.float()
        wx1 = v - j0.float()
        wy0 = 1.0 - wy1
        wx0 = 1.0 - wx1

        i0g = i0[:, None].expand(height, width)
        i1g = i1[:, None].expand(height, width)
        j0g = j0[None, :].expand(height, width)
        j1g = j1[None, :].expand(height, width)

        raw_idx = torch.stack(
            (
                i0g * wc + j0g,
                i0g * wc + j1g,
                i1g * wc + j0g,
                i1g * wc + j1g,
            ),
            dim=0,
        )  # (4, H, W)
        raw_b = torch.stack(
            (
                wy0[:, None] * wx0[None, :],
                wy0[:, None] * wx1[None, :],
                wy1[:, None] * wx0[None, :],
                wy1[:, None] * wx1[None, :],
            ),
            dim=0,
        )  # (4, H, W)

        # Deduplicate repeated coarse indices (e.g. boundary row/col clamping)
        merged_b = torch.zeros_like(raw_b)
        is_unique = torch.zeros((4, height, width), dtype=torch.bool)
        for k in range(4):
            idx_k = raw_idx[k]
            seen_before = torch.zeros((height, width), dtype=torch.bool)
            for prev in range(k):
                seen_before |= raw_idx[prev] == idx_k
            unique_k = ~seen_before
            is_unique[k] = unique_k
            if unique_k.any():
                sum_k = torch.zeros((height, width), dtype=torch.float32)
                for m in range(k, 4):
                    sum_k += torch.where(raw_idx[m] == idx_k, raw_b[m], 0.0)
                merged_b[k] = torch.where(unique_k, sum_k, 0.0)

        positive_b = is_unique & (merged_b > 0.0)
        return raw_idx, merged_b, positive_b


def bilinear_neighbors(height, width, hc, wc, device):
    """Return (flat_idx, merged_b, positive_b) on requested device."""
    idx, b, pos = _bilinear_grid_cpu(int(height), int(width), int(hc), int(wc))
    if idx.is_inference() or b.is_inference() or pos.is_inference():
        _bilinear_grid_cpu.cache_clear()
        idx, b, pos = _bilinear_grid_cpu(int(height), int(width), int(hc), int(wc))
    return idx.to(device), b.to(device), pos.to(device)


def compute_conflict_info(range_img, mask, hc=None, wc=None, j_thresh=0.20):
    """Compute per-pixel coarse neighbor depths, conflict J, support, and region R."""
    bsz, height, width = range_img.shape
    hc = height // 2 if hc is None else hc
    wc = width // 2 if wc is None else wc

    coarse_r, coarse_valid, block_count, block_span = compute_coarse_grid(range_img, mask)
    flat_idx, merged_b, pos_b = bilinear_neighbors(height, width, hc, wc, range_img.device)

    flat_coarse_r = coarse_r.reshape(bsz, hc * wc)
    flat_coarse_v = coarse_valid.reshape(bsz, hc * wc)

    r_target = torch.where(mask.bool(), range_img.float(), 0.0)
    valid_target = mask.bool() & torch.isfinite(r_target) & (r_target > 0)

    slot_valid = []
    slot_r = []
    for k in range(4):
        idx_k = flat_idx[k].reshape(-1)
        vr_k = flat_coarse_r[:, idx_k].view(bsz, height, width)
        vv_k = flat_coarse_v[:, idx_k].view(bsz, height, width) & pos_b[k][None]
        slot_valid.append(vv_k)
        slot_r.append(vr_k)

    slot_valid_t = torch.stack(slot_valid, dim=0)  # (4, B, H, W)
    slot_r_t = torch.stack(slot_r, dim=0)  # (4, B, H, W)
    n_valid = slot_valid_t.sum(dim=0)
    sufficient = valid_target & (n_valid >= 2)

    r_max = torch.where(slot_valid_t, slot_r_t, float("-inf")).amax(dim=0)
    r_min = torch.where(slot_valid_t, slot_r_t, float("inf")).amin(dim=0)
    j_score = torch.where(
        sufficient,
        (r_max - r_min) / r_max.clamp_min(1.0),
        torch.zeros_like(r_target),
    )
    region_r = sufficient & (j_score >= float(j_thresh))

    return {
        "coarse_r": coarse_r,
        "coarse_valid": coarse_valid,
        "block_count": block_count,
        "block_span": block_span,
        "flat_idx": flat_idx,
        "merged_b": merged_b,
        "pos_b": pos_b,
        "slot_valid": slot_valid_t,
        "slot_r": slot_r_t,
        "n_valid_neighbors": n_valid,
        "sufficient": sufficient,
        "j_score": j_score,
        "region_r": region_r,
        "valid_target": valid_target,
    }


def _permute_valid_slots(slot_valid_t, slot_r_t, flat_idx, region_r, permute_seed):
    """Derangement permutation across valid coarse neighbors per pixel in R."""
    bsz, height, width = region_r.shape
    num_pos = int(region_r.sum().item())
    if num_pos == 0:
        return slot_valid_t, slot_r_t, torch.arange(4, device=region_r.device)[:, None, None, None].expand(
            4, bsz, height, width
        ), 0

    device = region_r.device
    # Start with identity slot mapping (4, B, H, W)
    slot_map = torch.arange(4, device=device, dtype=torch.long)[:, None, None, None].expand(
        4, bsz, height, width
    ).clone()
    new_valid = slot_valid_t.clone()
    new_r = slot_r_t.clone()

    sv_flat = slot_valid_t[:, region_r]  # (4, N)
    sr_flat = slot_r_t[:, region_r]      # (4, N)
    orig_map = slot_map[:, region_r]     # (4, N)

    gen = torch.Generator(device="cpu").manual_seed(int(permute_seed))
    # Work on CPU indices for deterministic seed across CPU/GPU, then transfer
    sv_cpu = sv_flat.cpu()
    n_pts = sv_cpu.shape[1]
    perm_map = torch.zeros_like(orig_map.cpu())
    new_sv_cpu = torch.zeros_like(sv_cpu)
    new_sr_cpu = torch.zeros_like(sr_flat.cpu())
    sr_cpu = sr_flat.cpu()

    # Deterministic cyclic non-zero shift among valid slots per pixel (guaranteed derangement when count>=2)
    rand_u = torch.rand(n_pts, generator=gen)
    changed = 0
    for idx in range(n_pts):
        valid_slots = torch.nonzero(sv_cpu[:, idx], as_tuple=False).flatten().tolist()
        m = len(valid_slots)
        if m >= 2:
            shift = 1 + int(rand_u[idx].item() * (m - 1))
            if shift >= m:
                shift = m - 1
            rotated = valid_slots[shift:] + valid_slots[:shift]
            mapping = list(range(4))
            for dst_s, src_s in zip(valid_slots, rotated):
                mapping[dst_s] = src_s
            changed += 1
        else:
            mapping = list(range(4))
        for dst_s, src_s in enumerate(mapping):
            perm_map[dst_s, idx] = src_s
            new_sv_cpu[dst_s, idx] = sv_cpu[src_s, idx]
            new_sr_cpu[dst_s, idx] = sr_cpu[src_s, idx]

    slot_map[:, region_r] = perm_map.to(device)
    new_valid[:, region_r] = new_sv_cpu.to(device)
    new_r[:, region_r] = new_sr_cpu.to(device)
    return new_valid, new_r, slot_map, changed


class SalsaNextLite(nn.Module):
    """Lightweight SalsaNext-style encoder-decoder for 64x2048 range-view."""

    def __init__(self, in_ch=2, n_classes=20, width=20, upsample="bilinear", tau=0.20, init_a=0.05):
        super().__init__()
        if upsample not in ("bilinear", "range_guided"):
            raise ValueError(f"Unsupported upsample mode: {upsample!r}")
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.width = width
        self.upsample = upsample
        self.tau = float(tau)
        self.init_a = float(init_a)

        self.stem = conv_bn_relu(in_ch, width)
        self.e1 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.e2 = nn.Sequential(
            conv_bn_relu(width, width * 2, stride=2),
            ResidualBlock(width * 2),
            ResidualBlock(width * 2),
        )
        self.e3 = nn.Sequential(
            conv_bn_relu(width * 2, width * 4, stride=2),
            ResidualBlock(width * 4),
            ResidualBlock(width * 4),
        )
        self.ctx = DilatedContext(width * 4)
        self.d2 = conv_bn_relu(width * 4 + width * 2, width * 2)
        self.d1 = conv_bn_relu(width * 2 + width, width)
        self.head = nn.Conv2d(width, n_classes, 1)
        self.drop = nn.Dropout2d(0.1)

        if upsample == "range_guided":
            a_clamped = min(max(self.init_a, 1e-6), 1.0 - 1e-6)
            self.alpha_logit = nn.Parameter(
                torch.tensor(math.log(a_clamped / (1.0 - a_clamped)), dtype=torch.float32)
            )

    def current_alpha(self):
        if self.upsample != "range_guided":
            return 0.0
        return float(torch.sigmoid(self.alpha_logit).detach().cpu().item())

    def _range_guided_upsample(
        self, d2, target_size, range_img, mask, blend_a=None, tau=None, permute_seed=None, j_thresh=0.20
    ):
        """Memory-safe 4-slot accumulation for range-guided d2->f1 upsampling in FP32."""
        u = F.interpolate(d2, size=target_size, mode="bilinear", align_corners=False)
        if blend_a is not None and float(blend_a) == 0.0:
            return u, {"changed_pixels": 0, "active_pixels": 0, "alpha": 0.0}

        bsz, ch, hc, wc = d2.shape
        height, width = target_size
        info = compute_conflict_info(range_img, mask, hc=hc, wc=wc, j_thresh=j_thresh)
        region_r = info["region_r"]
        slot_valid = info["slot_valid"]
        slot_r = info["slot_r"]
        flat_idx = info["flat_idx"]
        merged_b = info["merged_b"]

        changed_pixels = 0
        slot_map = None
        if permute_seed is not None:
            slot_valid, slot_r, slot_map, changed_pixels = _permute_valid_slots(
                slot_valid, slot_r, flat_idx, region_r, permute_seed
            )

        tau_val = float(self.tau if tau is None else tau)
        r_i = range_img.float()
        d2_flat = d2.float().reshape(bsz, ch, hc * wc)
        num = torch.zeros((bsz, ch, height, width), device=d2.device, dtype=torch.float32)
        den = torch.zeros((bsz, 1, height, width), device=d2.device, dtype=torch.float32)

        for k in range(4):
            valid_k = slot_valid[k] & region_r
            # Unpermuted bilinear weight stays anchored to slot k's spatial factor
            b_k = merged_b[k][None]  # (1, H, W)
            r_j = slot_r[k]
            sim = torch.exp(
                -(r_i - r_j).abs() / (tau_val * torch.maximum(r_i, r_j).clamp_min(1.0))
            )
            w_k = torch.where(valid_k, b_k * sim, torch.zeros_like(sim)).unsqueeze(1)  # (B, 1, H, W)

            if slot_map is None:
                idx_k = flat_idx[k].reshape(-1)
                feat_k = d2_flat[:, :, idx_k].view(bsz, ch, height, width)
            else:
                src_slot = slot_map[k]  # (B, H, W) values in 0..3
                src_lin = torch.gather(
                    flat_idx.unsqueeze(1).expand(4, bsz, height, width),
                    0,
                    src_slot.unsqueeze(0),
                ).squeeze(0).reshape(bsz, 1, height * width).expand(bsz, ch, height * width)
                feat_k = torch.gather(d2_flat, 2, src_lin).view(bsz, ch, height, width)

            num += w_k * feat_k
            den += w_k

        active = region_r.unsqueeze(1) & (den > 1e-6)
        g = num / den.clamp_min(1e-6)
        if blend_a is None:
            if hasattr(self, "alpha_logit"):
                a = torch.sigmoid(self.alpha_logit).to(dtype=torch.float32)
            else:
                a = torch.zeros((), device=d2.device, dtype=torch.float32)
        else:
            a = torch.as_tensor(float(blend_a), device=d2.device, dtype=torch.float32)

        u_fp32 = u.float()
        mixed = u_fp32 + a * (g - u_fp32)
        out = torch.where(active, mixed, u_fp32).to(dtype=u.dtype)
        stats = {
            "changed_pixels": int(changed_pixels),
            "active_pixels": int(active.sum().item()),
            "alpha": float(a.detach().cpu().item()),
            "region_r_pixels": int(region_r.sum().item()),
        }
        return out, stats

    def forward_with_info(
        self, x, mask=None, force_guided=False, blend_a=None, tau=None, permute_seed=None, j_thresh=0.20
    ):
        """Forward pass returning (logits, aux_none, info_dict) for diagnostics/intervention."""
        f0 = self.stem(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f3 = self.ctx(f3)
        d2 = self.d2(
            torch.cat(
                [F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False), f2],
                dim=1,
            )
        )
        use_guided = force_guided or (self.upsample == "range_guided")
        if use_guided:
            if mask is None:
                mask = x[:, 0] > 0
            up_d2, info = self._range_guided_upsample(
                d2,
                f1.shape[2:],
                x[:, 0],
                mask,
                blend_a=blend_a,
                tau=tau,
                permute_seed=permute_seed,
                j_thresh=j_thresh,
            )
        else:
            up_d2 = F.interpolate(d2, size=f1.shape[2:], mode="bilinear", align_corners=False)
            info = {"changed_pixels": 0, "active_pixels": 0, "alpha": 0.0, "region_r_pixels": 0}
        d1 = self.d1(torch.cat([up_d2, f1], dim=1))
        logits = self.head(self.drop(d1))
        return logits, None, info

    def forward(self, x, mask=None, blend_a=None, tau=None, permute_seed=None):
        logits, aux, _ = self.forward_with_info(
            x, mask=mask, force_guided=False, blend_a=blend_a, tau=tau, permute_seed=permute_seed
        )
        return logits, aux
