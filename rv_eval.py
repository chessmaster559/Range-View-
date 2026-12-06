"""Fixed-support and historical Range-View scores, with paired frame/drive inference."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from rv_core import (
    CLASS_NAMES,
    FrameDataset,
    build_model,
    build_salsa,
    features,
    file_sha256,
    legacy_module,
    load_structured_config,
)


def _resolve_output_dir(root, out_dir=None):
    if out_dir is not None:
        return Path(out_dir)
    return Path(root) / "05_results" / "rv_geometry"


def load_model_with_meta(
    root, name, seed, device, train_weather="dense_fog", source="auto", ckpt_path=None
):
    """Restore a strict checkpoint on the requested device and return (model, meta)."""
    root = Path(root)
    if ckpt_path is not None:
        ckpt_file = Path(ckpt_path)
        sha = file_sha256(ckpt_file)
        obj = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        if name in ("SALSA", "SALSA-full", "SALSA-guided"):
            if isinstance(obj, dict) and "model" in obj:
                model = build_salsa(
                    root,
                    variant=obj.get("config", name),
                    width=int(obj.get("width", 20)),
                    tau=float(obj.get("tau", 0.20)),
                    init_a=float(obj.get("init_a", 0.05)),
                )
                state = obj["model"]
            else:
                model = build_salsa(root, variant=name)
                state = obj
            model.load_state_dict(state, strict=True)
            return model.to(device).eval(), {
                "model": name,
                "seed": seed,
                "path": str(ckpt_file),
                "sha256": sha,
                "source": "explicit",
                "alpha": model.current_alpha(),
            }
        raise ValueError(f"Explicit ckpt_path not supported for model {name!r}")

    if name in ("B1", "B2", "B2c"):
        disk_name = "B2" if name == "B2c" and not (root / "04_runs" / f"B2c_s{seed}").is_dir() else name
        run = root / "04_runs" / f"{disk_name}_s{seed}"
        cfg = load_structured_config(run / "config.yaml")
        if (cfg["exp_id"], int(cfg["seed"]), cfg["train_weather"]) != (disk_name, seed, train_weather):
            raise ValueError(f"Checkpoint identity mismatch in {run}")
        if bool(cfg.get("prefilter", False)) != (name in ("B2", "B2c")):
            raise ValueError(f"Unexpected prefilter flag in {run}")
        model = legacy_module(root).LiteUNet(
            2,
            20,
            int(cfg["width"]),
            bool(cfg.get("use_denoise_head", False)),
            bool(cfg.get("use_conf_weight", False)),
            bool(cfg.get("use_uncertainty_head", False)),
        )
        pth = run / "best.pth"
        state = torch.load(pth, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)
        return model.to(device).eval(), {
            "model": name,
            "seed": seed,
            "path": str(pth),
            "sha256": file_sha256(pth),
            "source": "legacy_s04",
            "prefilter": bool(cfg.get("prefilter", False)),
        }

    if name in ("SALSA", "SALSA-full", "SALSA-guided"):
        guided_ckpt = root / "04_runs" / "salsa_guided" / f"{train_weather}_{name}_s{seed}" / "best.pt"
        legacy_dir = root / "04_runs" / f"SALSA_s{seed}"
        legacy_pth = legacy_dir / "best.pth"

        use_guided_store = (
            source == "guided" or (source == "auto" and guided_ckpt.is_file())
        )
        if use_guided_store:
            if not guided_ckpt.is_file():
                raise FileNotFoundError(guided_ckpt)
            ckpt = torch.load(guided_ckpt, map_location="cpu", weights_only=True)
            if (ckpt.get("config"), int(ckpt.get("seed"))) != (name, seed):
                raise ValueError(f"Checkpoint identity mismatch in {guided_ckpt}")
            model = build_salsa(
                root,
                variant=name,
                width=int(ckpt.get("width", 20)),
                tau=float(ckpt.get("tau", 0.20)),
                init_a=float(ckpt.get("init_a", 0.05)),
            )
            model.load_state_dict(ckpt["model"], strict=True)
            return model.to(device).eval(), {
                "model": name,
                "seed": seed,
                "path": str(guided_ckpt),
                "sha256": file_sha256(guided_ckpt),
                "source": "salsa_guided",
                "val_miou": float(ckpt["val_miou"]) if "val_miou" in ckpt else None,
                "epoch": int(ckpt["epoch"]) if "epoch" in ckpt else None,
                "alpha": model.current_alpha(),
            }

        if name == "SALSA-guided":
            raise FileNotFoundError(f"SALSA-guided requires checkpoint at {guided_ckpt}")
        if not legacy_pth.is_file():
            raise FileNotFoundError(legacy_pth)
        cfg_file = legacy_dir / "config.yaml"
        cfg = load_structured_config(cfg_file) if cfg_file.is_file() else {}
        if cfg:
            if cfg.get("exp_id") not in (None, "SALSA") or int(cfg.get("seed", seed)) != seed:
                raise ValueError(f"Checkpoint identity mismatch in {legacy_dir}")
            if cfg.get("train_weather", train_weather) != train_weather:
                raise ValueError(f"Train weather mismatch in {legacy_dir}: {cfg.get('train_weather')}")
        width = int(cfg.get("width", 20))
        if width != 20:
            raise ValueError(f"Expected SALSA width=20 in {legacy_dir}, got {width}")
        model = build_salsa(root, variant="SALSA-full", width=width)
        state = torch.load(legacy_pth, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)
        return model.to(device).eval(), {
            "model": name,
            "seed": seed,
            "path": str(legacy_pth),
            "sha256": file_sha256(legacy_pth),
            "source": "legacy_s23",
            "config": cfg,
            "alpha": 0.0,
        }

    run = root / "04_runs" / "rv_geometry" / f"{train_weather}_{name}_s{seed}"
    ckpt_file = run / "best.pt"
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    if (ckpt["config"], int(ckpt["seed"])) != (name, seed):
        raise ValueError(f"Checkpoint identity mismatch in {run}")
    model = build_model(root, name)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), {
        "model": name,
        "seed": seed,
        "path": str(ckpt_file),
        "sha256": file_sha256(ckpt_file),
        "source": "rv_geometry",
    }


def load_model(root, name, seed, device, train_weather="dense_fog", source="auto", ckpt_path=None):
    """Backward-compatible wrapper returning only the restored eval() model."""
    model, _ = load_model_with_meta(
        root, name, seed, device, train_weather=train_weather, source=source, ckpt_path=ckpt_path
    )
    return model


def _stats_path(root, train_weather, weather, split, name, seed, out_dir=None):
    base = _resolve_output_dir(root, out_dir)
    return base / train_weather / weather / split / f"{name}_s{seed}.npz"


def _confusion(pred, truth, mask):
    codes = 20 * truth[mask] + pred[mask]
    return np.bincount(codes, minlength=400).reshape(20, 20)


def _iou(cm):
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(axis=-1) + cm.sum(axis=-2) - hit
    return np.divide(hit, union, out=np.full(hit.shape, np.nan), where=union > 0)


@torch.inference_mode()
def evaluate(
    root,
    weather,
    split,
    name,
    seed,
    device,
    train_weather="dense_fog",
    out_dir=None,
    source="auto",
    ckpt_path=None,
    batch_size=4,
):
    root = Path(root)
    model, meta = load_model_with_meta(
        root, name, seed, device, train_weather=train_weather, source=source, ckpt_path=ckpt_path
    )
    data = FrameDataset(root, weather, split)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=0)
    ids, confusions, historical_frame_scores = [], [], []
    retained_labeled = total_labeled = 0
    edge_rows = np.zeros((20, 20), dtype=np.int64)
    is_salsa = name in ("SALSA", "SALSA-full", "SALSA-guided")

    for batch in loader:
        x = batch["x"]
        raw_mask = batch["mask"].cpu().numpy().astype(bool, copy=False)
        truth = batch["y"].cpu().numpy().astype(np.int64, copy=False)
        labeled = raw_mask & (truth > 0) & (truth < 20)
        kept = raw_mask.copy()
        if name in ("B2", "B2c"):
            stat_filter = legacy_module(root).RangeViewDataset._stat_filter
            for i in range(len(x)):
                r, keep = stat_filter(x[i, 0].numpy(), raw_mask[i])
                x[i, 0] = torch.from_numpy(r)
                kept[i] &= keep

        inputs = x.to(device)
        mask_dev = batch["mask"].to(device)
        if name not in ("B1", "B2", "B2c") and not is_salsa:
            inputs = features(inputs, mask_dev, name)

        if is_salsa:
            logits, _ = model(inputs, mask=mask_dev)
        else:
            logits, _ = model(inputs)

        predictions = logits.argmax(1).cpu().numpy()
        for pred, y, valid, old_mask in zip(predictions, truth, labeled, kept):
            confusions.append(_confusion(pred, y, valid))
            edge_rows += _confusion(pred[[0, -1]], y[[0, -1]], valid[[0, -1]])
            old_iou = _iou(_confusion(pred, y, old_mask & (y > 0) & (y < 20)))[1:]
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
    out = _stats_path(root, train_weather, weather, split, name, seed, out_dir=out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(
            tmp_path,
            ids=np.asarray(ids, dtype=str),
            confusions=cms,
            historical_frame_scores=historical_frame_scores,
        )
        os.replace(tmp_path, out)
    finally:
        tmp_path.unlink(missing_ok=True)

    finite_history = np.asarray(historical_frame_scores)
    finite_history = finite_history[np.isfinite(finite_history)]
    return {
        "model": name,
        "seed": seed,
        "weather": weather,
        "split": split,
        "global_miou": float(per_class[present].mean()),
        "legacy_miou": float(finite_history.mean()) if len(finite_history) else None,
        "labeled_coverage": float(retained_labeled / total_labeled),
        "first_last_row_labeled_fraction": float(edge_rows.sum() / total_labeled),
        "first_last_row_accuracy": float(edge_rows.trace() / edge_rows.sum()) if edge_rows.sum() else None,
        "frames": len(ids),
        "per_frame_file": str(out),
        "model_meta": meta,
        "per_class": [
            {
                "id": c,
                "name": CLASS_NAMES[c],
                "support": int(support[c]),
                "predicted": int(cm[:, c].sum()),
                "false_positive": int(cm[:, c].sum() - cm[c, c]),
                "recall": float(cm[c, c] / support[c]) if support[c] else None,
                "iou": float(per_class[c]) if np.isfinite(per_class[c]) else None,
            }
            for c in range(1, 20)
        ],
    }


def compare_from_npz(
    paths_by_model,
    candidate,
    baselines,
    seeds,
    weather,
    split="test",
    groups_file=None,
    repeats=10_000,
    seed_rng=42,
):
    """Run paired shared-unit multinomial bootstrap given {(model, seed): npz_path}."""
    names = tuple([candidate] + list(baselines))
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or candidate in names[1:]:
        raise ValueError("Specify distinct seeds and a candidate distinct from baselines")

    ids = reference_support = None
    counts = []
    for name in names:
        for seed in seeds:
            path = Path(paths_by_model[(name, seed)])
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

    classes = np.flatnonzero(reference_support.sum(0))
    if not classes.size or 0 in classes:
        raise ValueError("Invalid scoring support in frame statistics")
    stats = np.stack(counts, axis=1)[..., classes]  # (frame, model*seed, hit/union, class)

    used_segments = False
    if groups_file is not None and Path(groups_file).exists():
        mapping = json.loads(Path(groups_file).read_text(encoding="utf-8-sig"))
        labels = [mapping[str(frame)] for frame in ids]
        if any(label is None or str(label).strip() == "" for label in labels):
            raise ValueError(f"Empty segment ID in {groups_file}")
        groups, inverse = np.unique(labels, return_inverse=True)
        grouped = np.zeros((len(groups), *stats.shape[1:]), dtype=np.int64)
        np.add.at(grouped, inverse, stats)
        stats = grouped
        used_segments = True

    units = len(stats)
    if units < 2:
        raise ValueError("At least two independent sampling units are needed")

    observed = stats.sum(0)
    scores = (observed[:, 0] / observed[:, 1]).mean(-1).reshape(len(names), len(seeds))
    observed_delta = scores[0] - scores[1:]

    rng = np.random.default_rng(seed_rng)
    differences, zero_imputed = [], []
    missing_union = np.zeros(len(names) * len(seeds), dtype=np.int64)
    undefined = np.zeros(len(baselines), dtype=np.int64)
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
        means = np.divide(
            ratios.sum(-1),
            nclasses,
            out=np.full_like(nclasses, np.nan, dtype=float),
            where=nclasses > 0,
        )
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
            "ci_95": np.quantile(finite, [0.025, 0.975]).tolist() if finite.size else None,
            "ci_97_5": np.quantile(finite, [0.0125, 0.9875]).tolist() if finite.size else None,
            "ci_95_zero_union_as_zero": np.quantile(sensitivity[:, j], [0.025, 0.975]).tolist(),
            "ci_97_5_zero_union_as_zero": np.quantile(sensitivity[:, j], [0.0125, 0.9875]).tolist(),
            "undefined_draws": int(undefined[j]),
        }
    return {
        "candidate": candidate,
        "baselines": list(baselines),
        "weather": weather,
        "split": split,
        "seeds": seeds,
        "metric": "data-wide mean IoU over fixed ground-truth-present classes",
        "unit": "segment" if used_segments else "frame",
        "unit_count": units,
        "bootstrap_draws": repeats,
        "classes": classes.tolist(),
        "zero_union_handling": "drop undefined class per draw (zero-imputation reported as sensitivity)",
        "mIoU_by_seed": {
            name: dict(zip(map(str, seeds), scores[j].tolist())) for j, name in enumerate(names)
        },
        "draw_fraction_with_zero_union": {
            name: dict(zip(map(str, seeds), row.tolist()))
            for name, row in zip(names, missing_union.reshape(len(names), -1) / repeats)
        },
        "comparisons": comparisons,
    }


def compare(
    root,
    weather,
    candidate,
    seeds,
    train_weather="dense_fog",
    split="test",
    baselines=("B1", "B2"),
    out_dir=None,
    repeats=10_000,
):
    """Paired shared-unit bootstrap on data-wide mIoU loaded from saved per-frame NPZs."""
    names = tuple([candidate] + list(baselines))
    paths = {
        (name, seed): _stats_path(root, train_weather, weather, split, name, seed, out_dir=out_dir)
        for name in names
        for seed in seeds
    }
    group_file = Path(root) / "02_processed" / "splits" / f"{weather}_groups.json"
    return compare_from_npz(
        paths,
        candidate=candidate,
        baselines=baselines,
        seeds=seeds,
        weather=weather,
        split=split,
        groups_file=group_file,
        repeats=repeats,
    )
