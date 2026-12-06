# -*- coding: utf-8 -*-
"""方向七正式预算确认（对齐 s55 Final-B 协议：三种子 + CosineLR + GradScaler + 帧级配对 Bootstrap）。

主要修复（相对初版 d7_formal_confirm.py）：
  1. 兼容独立 Range-View- 仓库与数据集主机 03_code/（自动解析 EXP_ROOT，兼容 geometry_channels 与 DecidabilityNet 导入回退）；
  2. 补齐 CosineAnnealingLR 与 GradScaler（与 s55_three_seed.py 主线协议完全对齐）；
  3. 修正 occ_only 直接跳过 l_dec（消除 autocast 下先加后减的数值误差）；
  4. DataLoader 传入显式 generator（消除 OccNet 含/不含 occ 层导致的跨组洗牌偏移）；
  5. 补齐全部三颗正式种子 (42, 123, 2024)，保存 best.pth 与逐帧 AP，单次 test 前向输出 MEAN±SD(ddof=1) 与 10,000 次配对 Bootstrap 95% CI。

用法：
  python 03_code/d7_formal_confirm.py --seed 42
  python 03_code/d7_formal_confirm.py --seed 123
  python 03_code/d7_formal_confirm.py --seed 2024
  python 03_code/d7_formal_confirm.py --summarize
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from s07_train_joint import LiteUNet, NUM_CLASSES  # noqa: E402

try:
    from sklearn.metrics import average_precision_score as _sklearn_ap
except ImportError:
    _sklearn_ap = None


def average_precision_score(y_true, y_score) -> float:
    """Compute binary average precision matching sklearn step-function definition."""
    if _sklearn_ap is not None:
        return float(_sklearn_ap(y_true, y_score))
    y_t = np.asarray(y_true, dtype=np.bool_)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_t.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_s, kind="mergesort")
    y_t = y_t[order]
    y_s = y_s[order]
    distinct = np.flatnonzero(np.diff(y_s))
    idx = np.r_[distinct, y_t.size - 1]
    tps = np.cumsum(y_t, dtype=np.float64)[idx]
    fps = (idx + 1).astype(np.float64) - tps
    prec = np.divide(tps, tps + fps, out=np.ones_like(tps), where=(tps + fps) > 0)
    rec = tps / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _load_geometry_channels():
    for mod_name in ("rv_experiment", "pilot_base3", "pilot_base2"):
        try:
            mod = __import__(mod_name)
            if hasattr(mod, "geometry_channels"):
                return mod.geometry_channels
        except ImportError:
            continue
    from rv_features import range_view_features

    def _fallback_geometry_channels(z):
        r = torch.from_numpy(z["range"].astype(np.float32))[None]
        it = torch.from_numpy(z["intensity"].astype(np.float32))[None]
        mk = torch.from_numpy(z["mask"].astype(bool))[None]
        return range_view_features(r, it, mk)[0].numpy()

    return _fallback_geometry_channels


geometry_channels = _load_geometry_channels()

try:
    from s39_decidability_train import DecidabilityNet  # type: ignore
except ImportError:

    class DecidabilityNet(nn.Module):  # type: ignore[no-redef]
        """Equivalent LiteUNet(5-ch) + 1x1 decidability head from s39."""

        def __init__(self, in_ch=5):
            super().__init__()
            self.seg = LiteUNet(in_ch, NUM_CLASSES, 32)
            self.dec = nn.Sequential(
                nn.Conv2d(NUM_CLASSES + 2, 64, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 2, 1),
            )

        def forward(self, x, geo):
            seg, _ = self.seg(x)
            dec = self.dec(torch.cat([seg.float(), geo], 1))
            return seg, dec


if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

SEEDS = (42, 123, 2024)
CFGS = ("baseline", "occ_only", "mtl", "ray_joint")


def resolve_root(explicit_root: Path | None = None) -> Path:
    """Locate EXP_ROOT holding 02_processed/ across repo or host layouts."""
    if explicit_root is not None:
        return Path(explicit_root).resolve()
    for env_key in ("EXP_ROOT", "PROJECT_ROOT"):
        val = os.environ.get(env_key)
        if val:
            return Path(val).resolve()
    candidates = [
        HERE.parent,
        REPO_ROOT.parent,
        Path(".").resolve(),
        Path("..").resolve(),
    ]
    for cand in candidates:
        if (cand / "02_processed").is_dir():
            return cand
    raise SystemExit(
        "Cannot locate 02_processed/. Set EXP_ROOT or pass --root <path_to_dataset_host_root>."
    )


def occ_targets(m, mode: str, seed: int) -> np.ndarray:
    """Compute per-scanline azimuthal gap-vs-return occupancy target (-1 ignore, 0 free, 1 occ)."""
    if mode == "none":
        return np.empty((1,), dtype=np.float32)
    m = np.asarray(m, dtype=bool)
    row_ok = m.sum(axis=1, keepdims=True) >= 2
    prefix = np.maximum.accumulate(m, axis=1)
    suffix = np.maximum.accumulate(m[:, ::-1], axis=1)[:, ::-1]
    between = row_ok & prefix & suffix

    occ = np.full(m.shape, -1.0, dtype=np.float32)
    occ[row_ok & m] = 1.0
    occ[between & (~m)] = 0.0
    if mode == "shuffle":
        rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
        mk = occ >= 0
        occ[mk] = rng.permutation(occ[mk])
    return occ


class OccNet(nn.Module):
    """DecidabilityNet augmented with a 1x1 occupancy prediction branch."""

    def __init__(self, cfg: str):
        super().__init__()
        self.cfg = cfg
        self.base = DecidabilityNet()
        self.occ = nn.Conv2d(22, 1, 1) if cfg != "baseline" else None

    def forward(self, x, geo):
        seg, dec = self.base(x, geo)
        o = self.occ(torch.cat([seg.float(), geo], 1)) if self.occ is not None else None
        return seg, dec, o


class D7Dataset(Dataset):
    """Snow split dataset returning 5-ch geometry, labels, and occupancy targets."""

    def __init__(self, rv_dir: Path, frames: list[str], occ_mode: str, seed: int):
        self.rv_dir = Path(rv_dir)
        self.frames = list(frames)
        self.occ_mode = occ_mode
        self.seed = int(seed)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fid = self.frames[i]
        with np.load(self.rv_dir / f"{fid}.npz", allow_pickle=False) as z:
            x5 = geometry_channels(z)
            m = z["mask"].astype(bool)
            y = z["label"].astype(np.int64)
        valid = m & (y >= 1) & (y <= 19)
        inv = m & (y == 20)
        occ = occ_targets(m, self.occ_mode, self.seed * 100003 + i)
        return (
            torch.from_numpy(np.asarray(x5, dtype=np.float32)),
            torch.from_numpy(np.where(valid, y, 0).astype(np.int64)),
            torch.from_numpy(inv.astype(np.float32)),
            torch.from_numpy(valid.astype(np.float32)),
            torch.from_numpy(occ),
        )


def geo_of(x5: torch.Tensor) -> torch.Tensor:
    r = torch.expm1(x5[:, 0].float() * np.log(81.0)).clamp(min=0.0)
    dens = F.avg_pool2d((x5[:, 3:4] > 0).float(), 3, 1, 1)
    return torch.cat([r.unsqueeze(1), dens], 1)


def _make_scaler(dev: torch.device):
    enabled = dev.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def pooled_ap(model: nn.Module, loader: DataLoader, dev: torch.device) -> float:
    """Compute global pooled AUPRC over valid|invalid pixels matching s55."""
    model.eval()
    scores, labels = [], []
    for x5, _seg_t, inv, valid, _occ in loader:
        x5 = x5.to(dev)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            _, dec, _ = model(x5, geo_of(x5))
        p = torch.softmax(dec.float(), 1)[:, 1]
        y = inv.bool()
        keep = valid.bool() | y
        scores.append(p[keep].cpu().numpy())
        labels.append(y[keep].cpu().numpy())
    s = np.concatenate(scores)
    y = np.concatenate(labels)
    return float(average_precision_score(y, s)) if y.sum() else float("nan")


@torch.no_grad()
def eval_test_once(model: nn.Module, loader: DataLoader, dev: torch.device) -> dict:
    """Single-pass test evaluation yielding pooled AUPRC, recall@5%FPR, and per-frame AP."""
    model.eval()
    scores, labels, frame_aps = [], [], []
    for x5, _seg_t, inv, valid, _occ in loader:
        x5 = x5.to(dev)
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            _, dec, _ = model(x5, geo_of(x5))
        p = torch.softmax(dec.float(), 1)[:, 1].cpu().numpy()
        inv_np = inv.numpy().astype(bool)
        val_np = valid.numpy().astype(bool)
        for b in range(len(p)):
            keep = val_np[b] | inv_np[b]
            if not keep.any():
                frame_aps.append(float("nan"))
                continue
            sb = p[b][keep]
            yb = inv_np[b][keep]
            scores.append(sb)
            labels.append(yb)
            if yb.any() and (~yb).any():
                frame_aps.append(float(average_precision_score(yb, sb)))
            else:
                frame_aps.append(float("nan"))
    s_all = np.concatenate(scores)
    y_all = np.concatenate(labels).astype(bool)
    neg = s_all[~y_all]
    thr = np.percentile(neg, 95.0) if len(neg) else float("nan")
    rec5 = float((s_all[y_all] >= thr).mean()) if y_all.any() and len(neg) else float("nan")
    return dict(
        test_auprc=round(float(average_precision_score(y_all, s_all)), 4) if y_all.any() else float("nan"),
        test_auprc_per_frame_mean=round(float(np.nanmean(frame_aps)), 4) if np.isfinite(frame_aps).any() else float("nan"),
        recall_at_5fpr=round(rec5, 4),
        invalid_ratio=round(float(y_all.mean()), 4),
        frame_aps=[None if np.isnan(v) else round(float(v), 6) for v in frame_aps],
    )


def train_cfg(
    root: Path,
    cfg: str,
    seed: int,
    dev: torch.device,
    epochs: int = 50,
    patience: int = 10,
    batch: int = 4,
    lr: float = 1e-3,
    num_workers: int | None = None,
) -> dict:
    """Train one arm (baseline/occ_only/mtl/ray_joint), save best.pth, and evaluate test once."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    split_file = Path(root) / "02_processed" / "splits" / "snow_split.json"
    rv_dir = Path(root) / "02_processed" / "rangeview" / "snow"
    sp = json.loads(split_file.read_text(encoding="utf-8-sig"))

    occ_mode = "shuffle" if cfg == "mtl" else ("geom" if cfg in ("occ_only", "ray_joint") else "none")
    nw = (4 if dev.type == "cuda" else 0) if num_workers is None else int(num_workers)
    dl_kw = dict(num_workers=nw, pin_memory=(dev.type == "cuda"), persistent_workers=(nw > 0))

    tr_ds = D7Dataset(rv_dir, sp["train"], occ_mode, seed)
    dl_va = DataLoader(D7Dataset(rv_dir, sp["val"], "none", seed), batch_size=batch, shuffle=False, **dl_kw)
    dl_te = DataLoader(D7Dataset(rv_dir, sp["test"], "none", seed), batch_size=batch, shuffle=False, **dl_kw)

    net = OccNet(cfg).to(dev)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = _make_scaler(dev)

    best, bad, bep, bsd = -1.0, 0, -1, None
    for ep in range(epochs):
        gen = torch.Generator().manual_seed(int(seed) + ep * 65537)
        dl_tr = DataLoader(tr_ds, batch_size=batch, shuffle=True, generator=gen, **dl_kw)
        net.train()
        for x5, seg_t, inv, valid, occ in dl_tr:
            x5 = x5.to(dev, non_blocking=True)
            if dev.type == "cuda":
                x5 = x5.contiguous(memory_format=torch.channels_last)
            seg_t = seg_t.to(dev, non_blocking=True)
            inv = inv.to(dev, non_blocking=True)
            valid = valid.to(dev, non_blocking=True)
            occ = occ.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                seg, dec, o = net(x5, geo_of(x5))
                sv = valid.float()
                l_seg = (F.cross_entropy(seg, seg_t, reduction="none") * sv).sum() / sv.sum().clamp(min=1)
                loss = l_seg
                if cfg != "occ_only":
                    mf = (valid + inv).clamp(0, 1)
                    l_dec = (
                        F.binary_cross_entropy_with_logits(dec[:, 1], inv, reduction="none") * mf
                    ).sum() / mf.sum().clamp(min=1)
                    loss = loss + l_dec
                if cfg in ("occ_only", "mtl", "ray_joint"):
                    w = (occ >= 0).float()
                    lo = (
                        F.binary_cross_entropy_with_logits(o[:, 0], (occ > 0.5).float(), reduction="none") * w
                    ).sum() / w.sum().clamp(min=1)
                    loss = loss + lo
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        v = pooled_ap(net, dl_va, dev)
        if v == v and v > best:
            best, bad, bep = v, 0, ep
            bsd = copy.deepcopy(net.state_dict())
        else:
            bad += 1
        print(
            f"[seed{seed}][{cfg}] ep {ep + 1}/{epochs} val_auprc={v:.4f} best={best:.4f}@{bep + 1}",
            flush=True,
        )
        if bad >= patience:
            print(f"[seed{seed}][{cfg}] early stop at ep {ep + 1}", flush=True)
            break

    if bsd is not None:
        net.load_state_dict(bsd)
    ckpt_path = Path(root) / "04_runs" / "d7_formal" / f"{cfg}_s{seed}" / "best.pth"
    _atomic_torch_save(ckpt_path, net.state_dict())

    te_res = eval_test_once(net, dl_te, dev)
    return dict(best_val_auprc=round(best, 4), best_epoch=bep, ckpt=str(ckpt_path), **te_res)


def paired_frame_bootstrap(d: dict, cand: str, ref: str, n: int = 10000, boot_seed: int = 42):
    """Compute paired frame-level mean delta and 95% bootstrap CI averaged across seeds first."""
    seeds = [str(s) for s in SEEDS if str(s) in d and cand in d[str(s)].get("rows", {}) and ref in d[str(s)].get("rows", {})]
    if not seeds:
        return None
    c_mats = np.array([[np.nan if v is None else v for v in d[s]["rows"][cand]["frame_aps"]] for s in seeds], float)
    r_mats = np.array([[np.nan if v is None else v for v in d[s]["rows"][ref]["frame_aps"]] for s in seeds], float)
    delta_by_frame = np.nanmean(c_mats - r_mats, axis=0)
    delta_by_frame = delta_by_frame[np.isfinite(delta_by_frame)]
    nfr = len(delta_by_frame)
    if nfr < 2:
        return None
    rng = np.random.RandomState(boot_seed)
    idx = rng.randint(0, nfr, size=(int(n), nfr))
    boots = delta_by_frame[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(
        comparison=f"{cand}-{ref}",
        mean_frame_delta=round(float(delta_by_frame.mean()), 4),
        ci_95=[round(float(lo), 4), round(float(hi), 4)],
        n_frames=nfr,
        seeds=[int(s) for s in seeds],
        n_boot=int(n),
    )


def summarize_results(out_path: Path, boot_repeats: int = 10000) -> dict:
    """Summarize multi-seed MEAN±SD(ddof=1), GO gates, and paired frame bootstrap CIs."""
    if not out_path.is_file():
        raise FileNotFoundError(out_path)
    d = json.loads(out_path.read_text(encoding="utf-8-sig"))
    summary = {"per_cfg_mean_sd": {}, "per_seed_gates": {}, "paired_bootstrap": []}
    for cfg in CFGS:
        vals = [d[str(s)]["rows"][cfg]["test_auprc"] for s in SEEDS if str(s) in d and cfg in d[str(s)].get("rows", {})]
        recs = [d[str(s)]["rows"][cfg]["recall_at_5fpr"] for s in SEEDS if str(s) in d and cfg in d[str(s)].get("rows", {})]
        if vals:
            arr = np.array(vals, float)
            r_arr = np.array(recs, float)
            summary["per_cfg_mean_sd"][cfg] = dict(
                seeds=len(vals),
                test_auprc_mean=round(float(arr.mean()), 4),
                test_auprc_sd=round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
                recall_at_5fpr_mean=round(float(r_arr.mean()), 4),
            )
    for s in SEEDS:
        key = str(s)
        if key not in d:
            continue
        rows = d[key].get("rows", {})
        if not all(k in rows for k in ("ray_joint", "baseline", "mtl")):
            continue
        summary["per_seed_gates"][key] = dict(
            ray_gt_baseline_val=rows["ray_joint"]["best_val_auprc"] > rows["baseline"]["best_val_auprc"],
            ray_gt_mtl_val=rows["ray_joint"]["best_val_auprc"] > rows["mtl"]["best_val_auprc"],
            ray_gt_baseline_test=rows["ray_joint"]["test_auprc"] > rows["baseline"]["test_auprc"],
        )
    for ref in ("baseline", "mtl"):
        res = paired_frame_bootstrap(d, "ray_joint", ref, n=boot_repeats)
        if res is not None:
            summary["paired_bootstrap"].append(res)
    d["_summary"] = summary
    _atomic_json(out_path, d)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--all", action="store_true", help="run all 3 seeds (42, 123, 2024) and summarize")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cfgs", nargs="+", choices=CFGS, default=list(CFGS), help="subset/order of configs to run")
    ap.add_argument("--force", action="store_true", help="re-run configs already recorded in d7_formal_confirm.json")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--boot-repeats", type=int, default=10000)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = resolve_root(args.root)
    out_path = root / "05_results" / "d7_formal_confirm.json"
    dev = torch.device(args.device)

    if args.summarize and not args.all and args.seed is None:
        summary = summarize_results(out_path, boot_repeats=args.boot_repeats)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    seeds_to_run = SEEDS if args.all else ((args.seed,) if args.seed is not None else ())
    if not seeds_to_run:
        ap.error("Specify --seed 42|123|2024, --all, or --summarize")

    data = json.loads(out_path.read_text(encoding="utf-8-sig")) if out_path.is_file() else {}
    for seed in seeds_to_run:
        entry = data.get(str(seed), {})
        rows = dict(entry.get("rows", {}))
        for cfg in args.cfgs:
            ckpt_file = root / "04_runs" / "d7_formal" / f"{cfg}_s{seed}" / "best.pth"
            if (not args.force) and (cfg in rows) and ckpt_file.is_file():
                r = rows[cfg]
                print(
                    f"[skip][seed{seed}] {cfg:10s} val={r['best_val_auprc']} test={r['test_auprc']} (already saved)",
                    flush=True,
                )
                continue
            rows[cfg] = train_cfg(
                root,
                cfg,
                seed,
                dev,
                epochs=args.epochs,
                patience=args.patience,
                batch=args.batch,
                lr=args.lr,
                num_workers=args.num_workers,
            )
            r = rows[cfg]
            print(
                f"[seed{seed}] {cfg:10s} val={r['best_val_auprc']} test={r['test_auprc']} "
                f"rec@5%={r['recall_at_5fpr']} ep={r['best_epoch']}",
                flush=True,
            )
            data[str(seed)] = dict(
                rows=rows,
                protocol=f"460/78/156 frames,{args.epochs}ep,patience{args.patience},CosineLR+GradScaler,pooled_AUPRC,test_once",
            )
            _atomic_json(out_path, data)

    if args.all or args.summarize:
        summary = summarize_results(out_path, boot_repeats=args.boot_repeats)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("->", out_path)


if __name__ == "__main__":
    main()
