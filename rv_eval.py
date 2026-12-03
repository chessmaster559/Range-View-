"""Fixed-support and historical Range-View scores, with paired frame/drive inference."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from rv_core import CLASS_NAMES, FrameDataset, build_model, features, legacy_module


def load_model(root, name, seed, device, train_weather="dense_fog"):
    """Restore a strict checkpoint on the requested device. Baselines use s07's topology."""
    root = Path(root)
    if name in ("B1", "B2"):
        run = root / "04_runs" / f"{name}_s{seed}"
        cfg = json.loads((run / "config.yaml").read_text(encoding="utf-8-sig"))
        if (cfg["exp_id"], cfg["seed"], cfg["train_weather"]) != (name, seed, train_weather):
            raise ValueError(f"Checkpoint identity mismatch in {run}")
        if bool(cfg["prefilter"]) != (name == "B2"):
            raise ValueError(f"Unexpected prefilter flag in {run}")
        model = legacy_module(root).LiteUNet(2, 20, int(cfg["width"]), cfg["use_denoise_head"],
                                             cfg["use_conf_weight"], cfg.get("use_uncertainty_head", False))
        state = torch.load(run / "best.pth", map_location="cpu", weights_only=True)
    else:
        run = root / "04_runs" / "rv_geometry" / f"{train_weather}_{name}_s{seed}"
        ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if (ckpt["config"], ckpt["seed"]) != (name, seed):
            raise ValueError(f"Checkpoint identity mismatch in {run}")
        model = build_model(root, name)
        state = ckpt["model"]
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _stats_path(root, train_weather, weather, split, name, seed):
    return (Path(root) / "05_results" / "rv_geometry" / train_weather / weather / split
            / f"{name}_s{seed}.npz")


def _confusion(pred, truth, mask):
    codes = 20 * truth[mask] + pred[mask]
    return np.bincount(codes, minlength=400).reshape(20, 20)


def _iou(cm):
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(axis=-1) + cm.sum(axis=-2) - hit
    return np.divide(hit, union, out=np.full(hit.shape, np.nan), where=union > 0)


@torch.inference_mode()
def evaluate(root, weather, split, name, seed, device, train_weather="dense_fog"):
    root = Path(root)
    model = load_model(root, name, seed, device, train_weather)
    data = FrameDataset(root, weather, split)
    loader = DataLoader(data, batch_size=4, shuffle=False, num_workers=0)
    ids, confusions, historical_frame_scores = [], [], []
    retained_labeled = total_labeled = 0
    edge_rows = np.zeros((20, 20), dtype=np.int64)
    for batch in loader:
        x = batch["x"]
        raw_mask = batch["mask"].cpu().numpy().astype(bool, copy=False)
        truth = batch["y"].cpu().numpy().astype(np.int64, copy=False)
        labeled = raw_mask & (truth > 0) & (truth < 20)
        kept = raw_mask.copy()
        if name == "B2":
            stat_filter = legacy_module(root).RangeViewDataset._stat_filter
            for i in range(len(x)):
                r, keep = stat_filter(x[i, 0].numpy(), raw_mask[i])
                x[i, 0] = torch.from_numpy(r)
                kept[i] &= keep
        inputs = x.to(device)
        if name not in ("B1", "B2"):
            inputs = features(inputs, batch["mask"].to(device), name)
        logits, _ = model(inputs)
        predictions = logits.argmax(1).cpu().numpy()
        for pred, y, valid, old_mask in zip(predictions, truth, labeled, kept):
            confusions.append(_confusion(pred, y, valid))
            edge_rows += _confusion(pred[[0, -1]], y[[0, -1]], valid[[0, -1]])
            old_iou = _iou(_confusion(pred, y, old_mask))[1:]
            old_score = np.nanmean(old_iou) if np.isfinite(old_iou).any() else np.nan
            historical_frame_scores.append(old_score)
        ids.extend(batch["id"])
        retained_labeled += np.count_nonzero(kept & labeled)
        total_labeled += np.count_nonzero(labeled)

    if not ids or len(set(ids)) != len(ids) or total_labeled == 0:
        raise ValueError(f"Empty, duplicate or entirely unlabeled frames in {weather}/{split}")
    cms = np.stack(confusions)
    cm = cms.sum(0)
    support = cm.sum(1)
    per_class = _iou(cm)
    present = np.flatnonzero(support)
    out = _stats_path(root, train_weather, weather, split, name, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, ids=np.asarray(ids, dtype=str), confusions=cms,
                            historical_frame_scores=historical_frame_scores)
        os.replace(tmp_path, out)
    finally:
        tmp_path.unlink(missing_ok=True)
    finite_history = np.asarray(historical_frame_scores)
    finite_history = finite_history[np.isfinite(finite_history)]
    return {
        "model": name, "seed": seed, "weather": weather, "split": split,
        "global_miou": float(per_class[present].mean()),
        "legacy_miou": float(finite_history.mean()) if len(finite_history) else None,
        "labeled_coverage": float(retained_labeled / total_labeled),
        "first_last_row_labeled_fraction": float(edge_rows.sum() / total_labeled),
        "first_last_row_accuracy": float(edge_rows.trace() / edge_rows.sum()) if edge_rows.sum() else None,
        "frames": len(ids), "per_frame_file": str(out),
        "per_class": [
            {"id": c, "name": CLASS_NAMES[c], "support": int(support[c]), "predicted": int(cm[:, c].sum()),
             "false_positive": int(cm[:, c].sum() - cm[c, c]),
             "recall": float(cm[c, c] / support[c]) if support[c] else None,
             "iou": float(per_class[c]) if np.isfinite(per_class[c]) else None}
            for c in range(1, 20)
        ],
    }


def compare(root, weather, candidate, seeds, train_weather="dense_fog", split="test"):
    """Paired shared-unit bootstrap on data-wide mIoU; both baselines share each draw."""
    names = (candidate, "B1", "B2")
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or candidate in names[1:]:
        raise ValueError("Specify distinct seeds and a candidate other than B1/B2")
    ids = reference_support = None
    counts = []
    for name in names:
        for seed in seeds:
            path = _stats_path(root, train_weather, weather, split, name, seed)
            with np.load(path, allow_pickle=False) as data:
                frame_ids = data["ids"]
                order = np.argsort(frame_ids)
                ordered = frame_ids[order]
                if len(np.unique(ordered)) != len(ordered):
                    raise ValueError(f"Duplicate frame IDs in {path}")
                cm = data["confusions"][order]
            support = cm.sum(2)
            if ids is None:
                ids, reference_support = ordered, support
            if not np.array_equal(ids, ordered) or not np.array_equal(reference_support, support):
                raise ValueError(f"Frame IDs or scoring support differ in {path}")
            hit = cm.diagonal(axis1=1, axis2=2)
            union = support + cm.sum(1) - hit
            counts.append(np.stack((hit, union), axis=1))

    # Compress matrices to the sufficient statistics before the matrix multiplications.
    classes = np.flatnonzero(reference_support.sum(0))
    if not classes.size or 0 in classes:
        raise ValueError("Invalid scoring support in frame statistics")
    stats = np.stack(counts, axis=1)[..., classes]  # frame, model*seed, hit/union, class
    group_file = Path(root) / "02_processed" / "splits" / f"{weather}_groups.json"
    if group_file.exists():
        mapping = json.loads(group_file.read_text(encoding="utf-8-sig"))
        labels = [mapping[str(frame)] for frame in ids]
        if any(label is None or str(label).strip() == "" for label in labels):
            raise ValueError(f"Empty segment ID in {group_file}")
        groups, inverse = np.unique(labels, return_inverse=True)
        grouped = np.zeros((len(groups), *stats.shape[1:]), dtype=np.int64)
        np.add.at(grouped, inverse, stats)
        stats = grouped
    units = len(stats)
    if units < 2:
        raise ValueError("At least two independent sampling units are needed")
    observed = stats.sum(0)
    scores = (observed[:, 0] / observed[:, 1]).mean(-1).reshape(len(names), len(seeds))
    observed_delta = scores[0] - scores[1:]

    rng = np.random.default_rng(42)
    repeats = 10_000
    differences, zero_imputed = [], []
    missing_union = np.zeros(len(names) * len(seeds), dtype=np.int64)
    undefined = np.zeros(2, dtype=np.int64)
    flat = np.ascontiguousarray(stats.reshape(units, -1), dtype=np.float64)
    for start in range(0, repeats, 128):
        size = min(128, repeats - start)
        weights = rng.multinomial(units, np.full(units, 1.0 / units), size=size)
        totals = (weights @ flat).reshape(size, *stats.shape[1:])
        hit, union = totals[:, :, 0], totals[:, :, 1]
        valid = union > 0
        missing_union += (~valid).any(-1).sum(0)
        ratios = np.divide(hit, union, out=np.zeros_like(hit), where=valid)
        nclasses = valid.sum(-1)
        means = np.divide(ratios.sum(-1), nclasses, out=np.full_like(nclasses, np.nan, dtype=float),
                          where=nclasses > 0)
        means = means.reshape(size, len(names), len(seeds)).mean(-1)
        delta = means[:, 0, None] - means[:, 1:]
        undefined += (~np.isfinite(delta)).sum(0)
        differences.append(delta)
        zero = ratios.mean(-1).reshape(size, len(names), len(seeds)).mean(-1)
        zero_imputed.append(zero[:, 0, None] - zero[:, 1:])
    draws, sensitivity = np.concatenate(differences), np.concatenate(zero_imputed)
    comparisons = {}
    for j, baseline in enumerate(names[1:]):
        finite = draws[:, j][np.isfinite(draws[:, j])]
        comparisons[baseline] = {
            "delta": float(observed_delta[j].mean()),
            "seed_deltas": dict(zip(map(str, seeds), observed_delta[j].tolist())),
            "ci_97_5": np.quantile(finite, [.0125, .9875]).tolist() if finite.size else None,
            "ci_97_5_zero_union_as_zero": np.quantile(sensitivity[:, j], [.0125, .9875]).tolist(),
            "undefined_draws": int(undefined[j]),
        }
    return {
        "candidate": candidate, "weather": weather, "split": split, "seeds": seeds,
        "metric": "data-wide mean IoU over ground-truth-present classes",
        "unit": "segment" if group_file.exists() else "frame", "unit_count": units,
        "bootstrap_draws": repeats, "classes": classes.tolist(),
        "mIoU_by_seed": {name: dict(zip(map(str, seeds), scores[j].tolist()))
                         for j, name in enumerate(names)},
        "draw_fraction_with_zero_union": {
            name: dict(zip(map(str, seeds), row.tolist()))
            for name, row in zip(names, missing_union.reshape(len(names), -1) / repeats)
        },
        "comparisons": comparisons,
    }
