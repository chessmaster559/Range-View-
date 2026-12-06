# -*- coding: utf-8 -*-
"""Read-only SALSA diagnostics (Tasks A & B) and frozen depth intervention (Task C)."""

import csv
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rv_core import CLASS_NAMES, FrameDataset, NUM_CLASSES, file_sha256, salsa_module
from rv_eval import load_model_with_meta


FOCUS_CLASSES = (1, 6, 16, 18, 19)  # car, person, trunk, pole, traffic-sign
J_BINS = (
    ("0.0_0.1", 0.0, 0.1),
    ("0.1_0.2", 0.1, 0.2),
    ("0.2_0.4", 0.2, 0.4),
    ("0.4_1.0", 0.4, 1.0001),
)
DIST_BINS = (
    ("0_15m", 0.0, 15.0),
    ("15_35m", 15.0, 35.0),
    ("35m_inf", 35.0, float("inf")),
)


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(text)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_json(path, obj):
    _atomic_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=True))


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8-sig", newline="") as tmp:
        tmp_path = Path(tmp.name)
        w = csv.DictWriter(tmp, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _confusion_np(pred, truth, mask):
    codes = NUM_CLASSES * truth[mask] + pred[mask]
    return np.bincount(codes, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)


def _iou_from_cm(cm):
    hit = np.diagonal(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    union = support + pred_cnt - hit
    iou = np.divide(hit, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
    present = support[1:] > 0
    g_miou = float(np.nanmean(iou[1:][present])) if present.any() else float("nan")
    return g_miou, iou


def _semantic_boundary_mask(truth, raw_mask):
    """4-neighbor valid & distinct ground-truth class boundary (excludes holes and ignore)."""
    valid = raw_mask & (truth >= 1) & (truth < NUM_CLASSES)
    boundary = np.zeros_like(valid, dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r0, r1 = max(0, dr), truth.shape[-2] + min(0, dr)
        c0, c1 = max(0, dc), truth.shape[-1] + min(0, dc)
        nr0, nr1 = max(0, -dr), truth.shape[-2] - max(0, dr)
        nc0, nc1 = max(0, -dc), truth.shape[-1] - max(0, dc)
        v_cur = valid[:, r0:r1, c0:c1]
        v_nbr = valid[:, nr0:nr1, nc0:nc1]
        diff = truth[:, r0:r1, c0:c1] != truth[:, nr0:nr1, nc0:nc1]
        boundary[:, r0:r1, c0:c1] |= v_cur & v_nbr & diff
    return boundary


def _dilate_3x3(mask_tensor):
    return F.max_pool2d(mask_tensor.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1).bool()


def _save_diagnostic_panel(out_png, title, r_img, no_sup, r_mask, pred, truth, err):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(6, 1, figsize=(14, 9.5), dpi=150)
    panels = [
        ("Range (m)", r_img, "viridis", (0, float(np.percentile(r_img[r_img > 0], 98)) if (r_img > 0).any() else 50)),
        ("No Sufficient Coarse Support (1=missing)", no_sup.astype(np.float32), "gray", (0, 1)),
        ("Depth-Conflict Region R (J>=0.20)", r_mask.astype(np.float32), "magma", (0, 1)),
        ("SALSA Prediction (class ID)", pred.astype(np.float32), "tab20", (0, 19)),
        ("Ground Truth (1..19, 0=ignore)", truth.astype(np.float32), "tab20", (0, 19)),
        ("Misclassified Valid Pixels (1=error)", err.astype(np.float32), "Reds", (0, 1)),
    ]
    for ax, (label, arr, cmap, (vmin, vmax)) in zip(axes, panels):
        ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_ylabel(label, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return True


def _format_confusion_top(cm_row, k=3):
    pairs = [(int(c), int(cm_row[c])) for c in range(NUM_CLASSES) if cm_row[c] > 0]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return "; ".join(f"{CLASS_NAMES[c]}({c}):{cnt}" for c, cnt in pairs[:k])


@torch.inference_mode()
def run_diagnose(
    root,
    model_name="SALSA-full",
    weather="dense_fog",
    split="val",
    seeds=(42,),
    device="cuda",
    out_dir=None,
    j_thresh=0.20,
    source="auto",
    ckpt_path=None,
):
    """Execute Task A (locked reference check) and Task B (J binning & R/R+ oracle gain)."""
    root = Path(root)
    device = torch.device(device)
    out_root = Path(out_dir) if out_dir is not None else (root / "05_results" / "salsa_guided")
    diag_dir = out_root / "diagnose" / f"{weather}_{split}"
    diag_dir.mkdir(parents=True, exist_ok=True)

    salsa_mod = salsa_module(root)
    split_file = root / "02_processed" / "splits" / f"{weather}_split.json"
    split_sha = file_sha256(split_file) if split_file.is_file() else None
    dataset = FrameDataset(root, weather, split)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    baseline_rows = []
    oracle_rows = []
    all_seed_manifests = {}

    for seed in seeds:
        model, meta = load_model_with_meta(
            root,
            model_name,
            int(seed),
            device,
            train_weather="dense_fog",
            source=source,
            ckpt_path=ckpt_path,
        )
        # Task A schema assertions
        assert getattr(model, "in_ch", 2) == 2 and getattr(model, "width", 20) == 20
        assert getattr(model, "n_classes", NUM_CLASSES) == NUM_CLASSES

        frame_ids = []
        frame_cms = []
        base_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        ideal_r_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        ideal_rp_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        ideal_focus_cms = {c: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for c in FOCUS_CLASSES}

        # B1 bin accumulators: count_valid, count_err, frames_with_bin
        bin_keys = ["no_support"] + [b[0] for b in J_BINS] + ["semantic_boundary"]
        bin_stats = {
            k: {
                "valid_pts": 0,
                "err_pts": 0,
                "frames": 0,
                "by_class_valid": np.zeros(NUM_CLASSES, dtype=np.int64),
                "by_class_err": np.zeros(NUM_CLASSES, dtype=np.int64),
            }
            for k in bin_keys
        }
        coarse_cnt_hist = np.zeros(5, dtype=np.int64)
        fg_mismatch_total = 0
        fg_total = 0
        best_fg_wipe_score = -1
        best_fg_wipe_frame = None
        panel_saved_ids = set()

        # Class x Distance accumulators
        cd_cm = {d[0]: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for d in DIST_BINS}
        class_frame_support = np.zeros(NUM_CLASSES, dtype=np.int64)
        total_valid_pts = 0
        total_err_pts = 0

        for b_idx, batch in enumerate(loader):
            x = batch["x"].to(device)
            raw_mask_t = batch["mask"].to(device)
            logits, _ = model(x, mask=raw_mask_t)
            preds = logits.argmax(1).cpu().numpy()

            info = salsa_mod.compute_conflict_info(x[:, 0], raw_mask_t, j_thresh=j_thresh)
            rp_t = _dilate_3x3(info["region_r"])

            r_np = x[:, 0].cpu().numpy()
            raw_mask = batch["mask"].cpu().numpy().astype(bool, copy=False)
            truth = batch["y"].cpu().numpy().astype(np.int64, copy=False)
            valid = raw_mask & (truth >= 1) & (truth < NUM_CLASSES)
            err = valid & (preds != truth)

            suff = info["sufficient"].cpu().numpy()
            j_arr = info["j_score"].cpu().numpy()
            r_mask = info["region_r"].cpu().numpy()
            rp_mask = rp_t.cpu().numpy()
            no_sup = valid & (~suff)
            sem_bnd = _semantic_boundary_mask(truth, raw_mask)

            # Coarse cell valid counts and foreground-vs-median overwrite count
            blk_cnt = info["block_count"].cpu().numpy()
            coarse_cnt_hist += np.bincount(blk_cnt.reshape(-1), minlength=5)[:5]
            coarse_r_up = np.repeat(np.repeat(info["coarse_r"].cpu().numpy(), 2, axis=1), 2, axis=2)
            for fc in FOCUS_CLASSES:
                fg_m = valid & (truth == fc)
                fg_cnt_i = int(fg_m.sum())
                if fg_cnt_i > 0:
                    fg_total += fg_cnt_i
                    rel = np.abs(r_np[fg_m] - coarse_r_up[fg_m]) / np.maximum(
                        np.maximum(r_np[fg_m], coarse_r_up[fg_m]), 1.0
                    )
                    fg_mismatch_total += int((rel >= 0.20).sum())

            for i, fid in enumerate(batch["id"]):
                frame_ids.append(fid)
                vi = valid[i]
                ti = truth[i]
                pi = preds[i]
                ei = err[i]
                f_cm = _confusion_np(pi, ti, vi)
                frame_cms.append(f_cm)
                base_cm += f_cm

                total_valid_pts += int(vi.sum())
                total_err_pts += int(ei.sum())

                for c in range(1, NUM_CLASSES):
                    if (ti[vi] == c).any():
                        class_frame_support[c] += 1

                # Distance strata confusions
                for d_name, d_lo, d_hi in DIST_BINS:
                    dm = vi & (r_np[i] >= d_lo) & (r_np[i] < d_hi)
                    if dm.any():
                        cd_cm[d_name] += _confusion_np(pi, ti, dm)

                # Bin stats
                bin_masks = {"no_support": no_sup[i], "semantic_boundary": sem_bnd[i]}
                for b_name, b_lo, b_hi in J_BINS:
                    bin_masks[b_name] = valid[i] & suff[i] & (j_arr[i] >= b_lo) & (j_arr[i] < b_hi)
                for b_name, bm in bin_masks.items():
                    cnt_b = int(bm.sum())
                    if cnt_b > 0:
                        bin_stats[b_name]["frames"] += 1
                        bin_stats[b_name]["valid_pts"] += cnt_b
                        bin_stats[b_name]["err_pts"] += int((bm & ei).sum())
                        bin_stats[b_name]["by_class_valid"] += np.bincount(ti[bm], minlength=NUM_CLASSES)
                        err_bm = bm & ei
                        if err_bm.any():
                            bin_stats[b_name]["by_class_err"] += np.bincount(ti[err_bm], minlength=NUM_CLASSES)

                # B2 Oracle confusions
                ideal_r = pi.copy()
                ideal_r[vi & r_mask[i]] = ti[vi & r_mask[i]]
                ideal_r_cm += _confusion_np(ideal_r, ti, vi)

                ideal_rp = pi.copy()
                ideal_rp[vi & rp_mask[i]] = ti[vi & rp_mask[i]]
                ideal_rp_cm += _confusion_np(ideal_rp, ti, vi)

                for fc in FOCUS_CLASSES:
                    ideal_c = pi.copy()
                    mask_c = vi & rp_mask[i] & (ti == fc)
                    ideal_c[mask_c] = fc
                    ideal_focus_cms[fc] += _confusion_np(ideal_c, ti, vi)

                # Track representative thin-foreground wipe & fixed sample visualizations
                global_idx = len(frame_ids) - 1
                if global_idx in (0, len(dataset) // 4, len(dataset) // 2) and seed == seeds[0]:
                    panel_path = diag_dir / "panels" / f"{fid}_s{seed}.png"
                    if _save_diagnostic_panel(
                        panel_path,
                        f"{weather}/{split} {fid} (fixed sample, s{seed})",
                        r_np[i],
                        no_sup[i],
                        r_mask[i],
                        pi,
                        ti,
                        ei,
                    ):
                        panel_saved_ids.add(fid)

                if seed == seeds[0]:
                    fg_err_wipe = 0
                    for fc in FOCUS_CLASSES:
                        m_fc = vi & (ti == fc) & ei
                        if m_fc.any():
                            rel_d = np.abs(r_np[i][m_fc] - coarse_r_up[i][m_fc]) / np.maximum(
                                np.maximum(r_np[i][m_fc], coarse_r_up[i][m_fc]), 1.0
                            )
                            fg_err_wipe += int((rel_d >= 0.25).sum())
                    if fg_err_wipe > best_fg_wipe_score:
                        best_fg_wipe_score = fg_err_wipe
                        best_fg_wipe_frame = (fid, r_np[i].copy(), no_sup[i].copy(), r_mask[i].copy(), pi.copy(), ti.copy(), ei.copy())

        if best_fg_wipe_frame is not None and best_fg_wipe_frame[0] not in panel_saved_ids:
            fid, ri, nsi, rmi, ppi, tti, eei = best_fg_wipe_frame
            _save_diagnostic_panel(
                diag_dir / "panels" / f"fg_median_mismatch_{fid}_s{seed}.png",
                f"{weather}/{split} {fid} (thin-fg median mismatch cnt={best_fg_wipe_score}, s{seed})",
                ri,
                nsi,
                rmi,
                ppi,
                tti,
                eei,
            )

        # Save per-framenpz and CSV deliverables
        base_miou, base_per_class = _iou_from_cm(base_cm)
        oracle_r_miou, _ = _iou_from_cm(ideal_r_cm)
        oracle_rp_miou, _ = _iou_from_cm(ideal_rp_cm)

        npz_path = diag_dir / f"{model_name}_s{seed}_frames.npz"
        np.savez_compressed(
            npz_path,
            ids=np.asarray(frame_ids, dtype=str),
            confusions=np.stack(frame_cms, axis=0),
        )

        baseline_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "weather": weather,
                "split": split,
                "frames": len(frame_ids),
                "global_miou": round(base_miou, 6),
                "total_valid_pts": total_valid_pts,
                "total_err_pts": total_err_pts,
                "overall_err_rate": round(total_err_pts / max(total_valid_pts, 1), 6),
                "coarse_cells_total": int(coarse_cnt_hist.sum()),
                "coarse_empty_pct": round(float(coarse_cnt_hist[0] / max(coarse_cnt_hist.sum(), 1)), 6),
                "fg_mismatch_ge20pct": round(float(fg_mismatch_total / max(fg_total, 1)), 6),
                "weight_sha256": meta["sha256"],
                "split_sha256": split_sha,
            }
        )

        # Oracle rows
        oracle_rows.append(
            {
                "seed": seed,
                "weather": weather,
                "split": split,
                "region": "R (J>=0.20)",
                "base_miou": round(base_miou, 6),
                "ideal_miou": round(oracle_r_miou, 6),
                "gain": round(oracle_r_miou - base_miou, 6),
                "decision_b_ge_0_010": (oracle_r_miou - base_miou) >= 0.010,
            }
        )
        oracle_rows.append(
            {
                "seed": seed,
                "weather": weather,
                "split": split,
                "region": "R+ (3x3 dilated R)",
                "base_miou": round(base_miou, 6),
                "ideal_miou": round(oracle_rp_miou, 6),
                "gain": round(oracle_rp_miou - base_miou, 6),
                "decision_b_ge_0_010": (oracle_rp_miou - base_miou) >= 0.010,
            }
        )
        for fc in FOCUS_CLASSES:
            fc_miou, _ = _iou_from_cm(ideal_focus_cms[fc])
            oracle_rows.append(
                {
                    "seed": seed,
                    "weather": weather,
                    "split": split,
                    "region": f"R+ & {CLASS_NAMES[fc]}({fc})",
                    "base_miou": round(base_miou, 6),
                    "ideal_miou": round(fc_miou, 6),
                    "gain": round(fc_miou - base_miou, 6),
                    "decision_b_ge_0_010": (fc_miou - base_miou) >= 0.010,
                }
            )

        # Write conflict_bins CSV per seed
        bin_rows = []
        for k in bin_keys:
            st = bin_stats[k]
            row = {
                "seed": seed,
                "bin": k,
                "frames_with_bin": st["frames"],
                "total_frames": len(frame_ids),
                "valid_pts": st["valid_pts"],
                "valid_pts_share": round(st["valid_pts"] / max(total_valid_pts, 1), 6),
                "err_pts": st["err_pts"],
                "err_share_of_all": round(st["err_pts"] / max(total_err_pts, 1), 6),
                "cond_err_rate": round(st["err_pts"] / max(st["valid_pts"], 1), 6),
            }
            for fc in FOCUS_CLASSES:
                cname = CLASS_NAMES[fc]
                v_c = int(st["by_class_valid"][fc])
                e_c = int(st["by_class_err"][fc])
                row[f"{cname}_pts"] = v_c
                row[f"{cname}_err_rate"] = round(e_c / max(v_c, 1), 6) if v_c else ""
            bin_rows.append(row)
        _write_csv(
            diag_dir / f"conflict_bins_s{seed}.csv",
            list(bin_rows[0].keys()),
            bin_rows,
        )

        # Class confusions CSV per seed (overall + distance bins)
        cc_rows = []
        for c in range(1, NUM_CLASSES):
            sup_c = int(base_cm[c].sum())
            hit_c = int(base_cm[c, c])
            err_row = base_cm[c].copy()
            err_row[c] = 0
            cc_rows.append(
                {
                    "seed": seed,
                    "scope": "all",
                    "class_id": c,
                    "class_name": CLASS_NAMES[c],
                    "is_focus": c in FOCUS_CLASSES,
                    "frame_support": int(class_frame_support[c]),
                    "pixel_support": sup_c,
                    "predicted": int(base_cm[:, c].sum()),
                    "recall": round(hit_c / sup_c, 6) if sup_c else "",
                    "iou": round(float(base_per_class[c]), 6) if np.isfinite(base_per_class[c]) else "",
                    "top_confusions": _format_confusion_top(err_row, k=3),
                }
            )
            for d_name, _, _ in DIST_BINS:
                dcm = cd_cm[d_name]
                dsup = int(dcm[c].sum())
                dhit = int(dcm[c, c])
                dunion = dsup + int(dcm[:, c].sum()) - dhit
                derr = dcm[c].copy()
                derr[c] = 0
                cc_rows.append(
                    {
                        "seed": seed,
                        "scope": d_name,
                        "class_id": c,
                        "class_name": CLASS_NAMES[c],
                        "is_focus": c in FOCUS_CLASSES,
                        "frame_support": "",
                        "pixel_support": dsup,
                        "predicted": int(dcm[:, c].sum()),
                        "recall": round(dhit / dsup, 6) if dsup else "",
                        "iou": round(dhit / dunion, 6) if dunion > 0 else "",
                        "top_confusions": _format_confusion_top(derr, k=3),
                    }
                )
        _write_csv(diag_dir / f"class_confusions_s{seed}.csv", list(cc_rows[0].keys()), cc_rows)

        all_seed_manifests[str(seed)] = {
            "model_meta": meta,
            "python": sys.version,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": str(device),
            "platform": platform.platform(),
            "precision": "fp32",
            "weather": weather,
            "split": split,
            "split_sha256": split_sha,
            "class_names": list(CLASS_NAMES),
            "frame_ids": frame_ids,
            "global_miou": base_miou,
            "oracle_r_gain": oracle_r_miou - base_miou,
            "oracle_rp_gain": oracle_rp_miou - base_miou,
            "coarse_cell_counts_0_to_4": coarse_cnt_hist.tolist(),
        }

    _atomic_json(diag_dir / "manifest.json", all_seed_manifests)
    _write_csv(diag_dir / "baseline_val.csv" if split == "val" else diag_dir / f"baseline_{split}.csv",
               list(baseline_rows[0].keys()), baseline_rows)
    _write_csv(diag_dir / "oracle_regions.csv", list(oracle_rows[0].keys()), oracle_rows)
    return {
        "diag_dir": str(diag_dir),
        "baseline": baseline_rows,
        "oracle_regions": oracle_rows,
    }


@torch.inference_mode()
def run_intervene(
    root,
    model_name="SALSA-full",
    weather="dense_fog",
    split="val",
    seeds=(42, 123, 2024),
    device="cuda",
    out_dir=None,
    tau=0.20,
    blend_a=0.50,
    source="auto",
):
    """Execute Task C: compare orig U vs guided U+a*(G-U) vs permuted negative control on frozen weights."""
    root = Path(root)
    device = torch.device(device)
    out_root = Path(out_dir) if out_dir is not None else (root / "05_results" / "salsa_guided")
    int_dir = out_root / "intervene" / f"{weather}_{split}"
    int_dir.mkdir(parents=True, exist_ok=True)

    salsa_mod = salsa_module(root)
    dataset = FrameDataset(root, weather, split)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    summary_rows = []
    detailed = {}
    for seed in seeds:
        model, meta = load_model_with_meta(
            root, model_name, int(seed), device, train_weather="dense_fog", source=source
        )
        cm_orig = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        cm_guid = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        cm_perm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

        w2c_r_g = c2w_r_g = w2c_rp_g = c2w_rp_g = 0
        w2c_r_p = c2w_r_p = w2c_rp_p = c2w_rp_p = 0
        outside_rp_changed_g = 0
        outside_rp_changed_p = 0
        perm_changed_positions = 0
        max_a0_diff = 0.0
        max_amp_diff = 0.0

        for b_idx, batch in enumerate(loader):
            x = batch["x"].to(device)
            raw_mask_t = batch["mask"].to(device)
            info = salsa_mod.compute_conflict_info(x[:, 0], raw_mask_t, j_thresh=0.20)
            rp_mask = _dilate_3x3(info["region_r"]).cpu().numpy()
            r_mask = info["region_r"].cpu().numpy()

            logits_u, _, _ = model.forward_with_info(x, mask=raw_mask_t, force_guided=False)
            logits_a0, _, _ = model.forward_with_info(
                x, mask=raw_mask_t, force_guided=True, blend_a=0.0, tau=tau
            )
            max_a0_diff = max(max_a0_diff, float((logits_u - logits_a0).abs().max().item()))

            logits_g, _, _ = model.forward_with_info(
                x, mask=raw_mask_t, force_guided=True, blend_a=blend_a, tau=tau
            )
            logits_p, _, p_info = model.forward_with_info(
                x,
                mask=raw_mask_t,
                force_guided=True,
                blend_a=blend_a,
                tau=tau,
                permute_seed=int(seed) * 10007 + b_idx,
            )
            perm_changed_positions += int(p_info["changed_pixels"])

            if device.type == "cuda":
                with torch.autocast(device_type="cuda"):
                    logits_amp, _, _ = model.forward_with_info(
                        x, mask=raw_mask_t, force_guided=True, blend_a=blend_a, tau=tau
                    )
                max_amp_diff = max(max_amp_diff, float((logits_g - logits_amp.float()).abs().max().item()))

            pu = logits_u.argmax(1).cpu().numpy()
            pg = logits_g.argmax(1).cpu().numpy()
            pp = logits_p.argmax(1).cpu().numpy()

            raw_mask = batch["mask"].cpu().numpy().astype(bool, copy=False)
            truth = batch["y"].cpu().numpy().astype(np.int64, copy=False)
            valid = raw_mask & (truth >= 1) & (truth < NUM_CLASSES)

            cm_orig += _confusion_np(pu, truth, valid)
            cm_guid += _confusion_np(pg, truth, valid)
            cm_perm += _confusion_np(pp, truth, valid)

            outside_rp_changed_g += int((valid & (~rp_mask) & (pg != pu)).sum())
            outside_rp_changed_p += int((valid & (~rp_mask) & (pp != pu)).sum())

            u_ok = pu == truth
            g_ok = pg == truth
            p_ok = pp == truth
            w2c_r_g += int((valid & r_mask & (~u_ok) & g_ok).sum())
            c2w_r_g += int((valid & r_mask & u_ok & (~g_ok)).sum())
            w2c_rp_g += int((valid & rp_mask & (~u_ok) & g_ok).sum())
            c2w_rp_g += int((valid & rp_mask & u_ok & (~g_ok)).sum())

            w2c_r_p += int((valid & r_mask & (~u_ok) & p_ok).sum())
            c2w_r_p += int((valid & r_mask & u_ok & (~p_ok)).sum())
            w2c_rp_p += int((valid & rp_mask & (~u_ok) & p_ok).sum())
            c2w_rp_p += int((valid & rp_mask & u_ok & (~p_ok)).sum())

        miou_u, iou_u = _iou_from_cm(cm_orig)
        miou_g, iou_g = _iou_from_cm(cm_guid)
        miou_p, iou_p = _iou_from_cm(cm_perm)

        summary_rows.append(
            {
                "seed": seed,
                "weather": weather,
                "split": split,
                "tau": tau,
                "blend_a": blend_a,
                "miou_orig": round(miou_u, 6),
                "miou_guided": round(miou_g, 6),
                "miou_permuted": round(miou_p, 6),
                "delta_guided_vs_orig": round(miou_g - miou_u, 6),
                "delta_guided_vs_permuted": round(miou_g - miou_p, 6),
                "R_w2c_guided": w2c_r_g,
                "R_c2w_guided": c2w_r_g,
                "Rp_w2c_guided": w2c_rp_g,
                "Rp_c2w_guided": c2w_rp_g,
                "R_w2c_permuted": w2c_r_p,
                "R_c2w_permuted": c2w_r_p,
                "Rp_w2c_permuted": w2c_rp_p,
                "Rp_c2w_permuted": c2w_rp_p,
                "outside_Rp_changed_guided": outside_rp_changed_g,
                "outside_Rp_changed_permuted": outside_rp_changed_p,
                "permuted_neighbor_positions": perm_changed_positions,
                "max_a0_diff": max_a0_diff,
                "max_amp_diff": max_amp_diff,
            }
        )
        detailed[str(seed)] = {
            "meta": meta,
            "per_class_iou_delta_guided_vs_orig": {
                CLASS_NAMES[c]: (
                    float(iou_g[c] - iou_u[c])
                    if np.isfinite(iou_g[c]) and np.isfinite(iou_u[c])
                    else None
                )
                for c in range(1, NUM_CLASSES)
            },
            "per_class_iou_delta_guided_vs_permuted": {
                CLASS_NAMES[c]: (
                    float(iou_g[c] - iou_p[c])
                    if np.isfinite(iou_g[c]) and np.isfinite(iou_p[c])
                    else None
                )
                for c in range(1, NUM_CLASSES)
            },
        }

    out_csv = int_dir / f"intervene_{weather}_{split}.csv"
    out_json = int_dir / f"intervene_{weather}_{split}.json"
    _write_csv(out_csv, list(summary_rows[0].keys()), summary_rows)
    _atomic_json(out_json, {"summary": summary_rows, "details": detailed})
    return {"csv": str(out_csv), "json": str(out_json), "summary": summary_rows}
