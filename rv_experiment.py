"""Run SemanticSTF range-view experiments, SALSA diagnostics, paired training, and benchmarking."""
import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from rv_core import FrameDataset, build_model, features, frame_confusions, mean_iou, runtime_provenance


CONFIGS = ("C0", "C1", "C2", "C3")
WEATHERS = ("dense_fog", "snow", "rain", "light_fog")


def require_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable in this Python. Install a CUDA PyTorch build or pass --device cpu for smoke."
        )
    return torch.device(name)


def report(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        f.write(content)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def check(root, weather):
    from itertools import combinations

    scans = {s: FrameDataset(root, weather, s) for s in ("train", "val", "test")}
    for left, right in combinations(scans, 2):
        overlap = set(scans[left].ids) & set(scans[right].ids)
        if overlap:
            raise ValueError(f"{left}/{right} overlap: {sorted(overlap)[:3]}")
    for split, data in scans.items():
        print(f"{weather}/{split}: {len(data)} frames")
        if split == "test":
            continue
        count = torch.zeros(20, dtype=torch.long)
        sample_intensity = []
        for record in data:
            valid = record["mask"] & (record["y"] > 0)
            count += torch.bincount(record["y"][valid], minlength=20)
            sample_intensity.append(record["x"][1][valid][::256])
        intensities = torch.cat(sample_intensity)
        if not intensities.numel():
            raise ValueError(f"{weather}/{split}: no labeled returns")
        print(
            "  class support:",
            count.tolist(),
            " intensity p5/p50/p95:",
            torch.quantile(intensities, torch.tensor([0.05, 0.5, 0.95])).tolist(),
        )
    for name in ("B1", "B2"):
        missing = [
            seed
            for seed in (42, 123, 2024)
            if not all(
                (root / "04_runs" / f"{name}_s{seed}" / file).is_file()
                for file in ("best.pth", "config.yaml")
            )
        ]
        print(f"{name}: missing config/checkpoint for seeds {missing}")
    salsa_missing = [
        seed
        for seed in (42, 123, 2024)
        if not (root / "04_runs" / f"SALSA_s{seed}" / "best.pth").is_file()
    ]
    print(f"SALSA: missing best.pth for seeds {salsa_missing}")
    default_manifest = Path(__file__).resolve().parent / "manifests" / "data_checksums.sha256"
    if default_manifest.is_file():
        from rv_workflow_tools import verify_data_manifest

        v = verify_data_manifest(root, default_manifest)
        print(f"Manifest verify ({default_manifest.name}): matched={v['matched']}/{v['total']}, ok={v['ok']}")
        if not v["ok"]:
            raise ValueError(f"EXP_ROOT checksum mismatch: missing={v['missing'][:3]}, mismatched={v['mismatched'][:3]}")
    else:
        print(
            f"Manifest info: {default_manifest.name} not found yet "
            "(optional: run `python rv_experiment.py manifest --root <EXP_ROOT> --manifest-mode generate` once on data host)"
        )


def smoke(root, device):
    torch.manual_seed(42)
    model = build_model(root, "C1").to(device)
    x = torch.zeros(1, 2, 64, 2048, device=device)
    m = torch.zeros_like(x[:, 0], dtype=torch.bool)
    assert features(x, m, "C1").count_nonzero() == 0
    m[0, 30, [0, -1]] = True
    x[0, 0, 30, [0, -1]] = torch.tensor([2.0, 4.0], device=device)
    inputs = features(x, m, "C1")
    torch.testing.assert_close(inputs[0, 4, 30, 0], torch.tensor(0.5, device=device))
    assert torch.isfinite(inputs).all()
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits, _ = model(inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.movedim(1, -1)[m], torch.ones(2, device=device, dtype=torch.long)
        )
    loss.backward()
    assert torch.isfinite(loss) and all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    y = torch.tensor([[[1, 1, 0]], [[1, 2, 2]]])
    valid = y > 0
    pred = torch.tensor([[[1, 1, 1]], [[2, 2, 2]]])
    cm = frame_confusions(pred, y, valid)
    pred[0, 0, 2] = 19
    np.testing.assert_array_equal(cm, frame_confusions(pred, y, valid))
    np.testing.assert_allclose(mean_iou(cm.sum(0)), 2 / 3)
    print(
        f"OK {device}, input={tuple(inputs.shape)}, logits={tuple(logits.shape)}, "
        f"trainable parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )


def screen(root, args, device, out):
    from rv_eval import evaluate
    from rv_train import train

    scores = {}
    details = {}
    selection_path = out / f"selection_{args.weather}.json"
    if selection_path.is_file():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if (previous["seed"], previous["epochs"], previous["batch"]) != (
            args.seed,
            args.epochs,
            args.batch,
        ):
            raise ValueError(
                f"Frozen screen settings differ in {selection_path}; archive this experiment before starting a new one."
            )
    for name in CONFIGS:
        best = train(
            root, name, args.seed, device, epochs=args.epochs, batch=args.batch, weather=args.weather
        )
        scores[name] = float(torch.load(best, map_location="cpu", weights_only=True)["val_miou"])
        details[name] = evaluate(
            root, args.weather, "val", name, args.seed, device, train_weather=args.weather
        )
    candidate = max(CONFIGS, key=scores.get)
    selection = dict(
        weather=args.weather,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        candidate=candidate,
        scores=scores,
        validation=details,
    )
    report(selection_path, selection)
    print("Validation mIoU:", scores, "selected:", candidate)


def confirm(root, args, device, out):
    from rv_eval import compare, evaluate
    from rv_train import train

    if args.models and any(m.startswith("SALSA") for m in args.models):
        # Task D confirmation: evaluate specified SALSA pair (no overwriting legacy results)
        models = tuple(dict.fromkeys(args.models))
        baseline = args.baseline or "SALSA-full"
        candidates = [m for m in models if m != baseline]
        if not candidates:
            raise ValueError(f"confirm requires at least one candidate different from baseline {baseline!r}")
        for weather in args.weathers:
            rows = []
            for seed in args.seeds:
                for name in models:
                    result = evaluate(
                        root,
                        weather,
                        args.split,
                        name,
                        seed,
                        device,
                        train_weather=args.weather,
                        out_dir=out,
                        source=args.source,
                    )
                    rows.append(result)
                    print(weather, name, seed, "global", result["global_miou"], "legacy", result["legacy_miou"])
            comp = compare(
                root,
                weather,
                candidates[0],
                args.seeds,
                train_weather=args.weather,
                split=args.split,
                baselines=tuple(b for b in models if b != candidates[0]),
                out_dir=out,
            )
            comp["per_run"] = rows
            comp["provenance"] = runtime_provenance(device=device)
            report(out / f"comparison_{args.weather}_{weather}.json", comp)
        return

    selection = json.loads((out / f"selection_{args.weather}.json").read_text(encoding="utf-8"))
    candidate = selection["candidate"]
    for seed in args.seeds:
        for old in ("B1", "B2"):
            for filename in ("config.yaml", "best.pth"):
                checkpoint = root / "04_runs" / f"{old}_s{seed}" / filename
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
        for name in dict.fromkeys(("C0", candidate)):
            train(
                root, name, seed, device, epochs=selection["epochs"], batch=selection["batch"], weather=args.weather
            )
    for weather in args.weathers:
        rows = []
        for seed in args.seeds:
            for name in dict.fromkeys(("B1", "B2", "C0", candidate)):
                result = evaluate(
                    root, weather, "test", name, seed, device, train_weather=args.weather, out_dir=out
                )
                rows.append(result)
                print(weather, name, seed, "global", result["global_miou"], "legacy", result["legacy_miou"])
        comparison = compare(
            root, weather, candidate, args.seeds, train_weather=args.weather, baselines=("B1", "B2"), out_dir=out
        )
        comparison["per_run"] = rows
        legacy = [r["legacy_miou"] for r in rows if r["model"] == candidate]
        if args.weather == weather == "dense_fog" and all(v is not None for v in legacy):
            comparison["historical_candidate_mean"] = float(np.mean(legacy))
            comparison["historical_anchors"] = {"B1": 0.2190, "B2": 0.2170}
        report(out / f"comparison_{args.weather}_{weather}.json", comparison)


def bench(root, args, device, out):
    from rv_core import legacy_module
    from rv_eval import load_model_with_meta

    if args.models:
        target_models = list(dict.fromkeys(args.models))
    else:
        sel_file = out / f"selection_{args.weather}.json"
        if not sel_file.is_file():
            raise ValueError(f"Pass --models explicitly or provide {sel_file}")
        selection = json.loads(sel_file.read_text(encoding="utf-8"))
        target_models = list(dict.fromkeys(("B1", "B2", selection["candidate"])))

    data = FrameDataset(root, args.weather, "val")
    original = legacy_module(root) if any(m in ("B2", "B2c") for m in target_models) else None
    samples = [data[i] for i in range(min(len(data), 32))]
    clouds = []
    if args.raw_dir:
        from rv_projection import project

        for sample in samples:
            file = args.raw_dir / (sample["id"] + ".bin")
            if not file.is_file():
                continue
            raw = np.fromfile(file, dtype=np.float32)
            if not raw.size or raw.size % 5 or not np.isfinite(raw).all():
                raise ValueError(f"Invalid 5-float SemanticSTF point record: {file}")
            clouds.append(torch.from_numpy(raw.reshape(-1, 5)))
        if not clouds:
            raise ValueError("No matching validation frame .bin files in --raw-dir")

    metrics = {}
    for name in target_models:
        model, meta = load_model_with_meta(
            root, name, args.seed, device, train_weather=args.weather, source=args.source
        )
        model.eval()
        is_salsa = name in ("SALSA", "SALSA-full", "SALSA-guided")

        def prepare(sample):
            x, mask = sample["x"], sample["mask"]
            if name in ("B2", "B2c"):
                filtered, _ = original.RangeViewDataset._stat_filter(x[0].cpu().numpy(), mask.cpu().numpy())
                x = x.clone()
                x[0] = torch.from_numpy(filtered).to(x.device)
            x_dev = x[None].to(device)
            m_dev = mask[None].to(device)
            if name in ("B1", "B2", "B2c") or is_salsa:
                return x_dev, m_dev
            return features(x_dev, m_dev, name), m_dev

        def run_forward(inputs, mask_dev):
            if is_salsa:
                return model(inputs, mask=mask_dev)
            return model(inputs)

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            warm_x, warm_m = prepare(samples[0])
            for _ in range(50):
                run_forward(warm_x, warm_m)
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            forward, pipeline = [], []
            for i in range(args.repeats):
                start = time.perf_counter()
                inputs, mask_dev = prepare(samples[i % len(samples)])
                sync()
                mid = time.perf_counter()
                logits, _ = run_forward(inputs, mask_dev)
                sync()
                end = time.perf_counter()
                logits.argmax(1).cpu()
                sync()
                pipeline.append((time.perf_counter() - start) * 1000)
                forward.append((end - mid) * 1000)
            raw_times = []
            if clouds:
                for i in range(50 + args.repeats):
                    sync()
                    start = time.perf_counter()
                    image, occupied, index = project(clouds[i % len(clouds)].to(device))
                    inp_raw, mask_raw = prepare({"x": image, "mask": occupied})
                    logits, _ = run_forward(inp_raw, mask_raw)
                    logits.argmax(1).reshape(-1)[index].cpu()
                    sync()
                    if i >= 50:
                        raw_times.append((time.perf_counter() - start) * 1000)

        metrics[name] = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            alpha=model.current_alpha() if hasattr(model, "current_alpha") else None,
            weight_sha256=meta.get("sha256"),
            forward_ms_p50_p95=np.percentile(forward, [50, 95]).tolist(),
            decoded_rv_to_cpu_labels_ms_p50_p95=np.percentile(pipeline, [50, 95]).tolist(),
            raw_host_points_to_host_labels_ms_p50_p95=np.percentile(raw_times, [50, 95]).tolist()
            if raw_times
            else None,
            raw_point_counts=[len(c) for c in clouds] if clouds else None,
            gpu_peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None,
        )

    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    result = dict(
        device=hardware,
        torch_version=str(torch.__version__),
        amp=device.type == "cuda",
        repeats=args.repeats,
        seed=args.seed,
        provenance=runtime_provenance(device=device),
        metrics=metrics,
    )
    report(out / f"latency_{args.weather}.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "check",
            "smoke",
            "screen",
            "confirm",
            "bench",
            "baseline",
            "diagnose",
            "intervene",
            "fit",
            "manifest",
            "pack-reports",
        ),
    )
    p.add_argument("--root", type=Path, default=None, help="experiment root holding 02_processed/ and 04_runs/")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--weather", choices=WEATHERS, default="dense_fog", help="training weather")
    p.add_argument("--weathers", nargs="+", choices=WEATHERS, default=list(WEATHERS))
    p.add_argument("--split", choices=("train", "val", "test"), default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--model", type=str, default="SALSA-full")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--baseline", type=str, default="SALSA-full")
    p.add_argument("--source", choices=("auto", "legacy", "guided"), default="auto")
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--tau", type=float, default=0.20)
    p.add_argument("--blend-a", type=float, default=0.50)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--manifest-mode", choices=("verify", "generate"), default="verify")
    p.add_argument(
        "--manifest-file",
        type=Path,
        default=Path(__file__).resolve().parent / "manifests" / "data_checksums.sha256",
    )
    p.add_argument("--include-frames", action="store_true")
    p.add_argument("--tag", type=str, default=None, help="report directory tag under reports/")
    p.add_argument(
        "--raw-dir",
        type=Path,
        help="optional flat directory of SemanticSTF validation .bin files for raw point timing",
    )
    args = p.parse_args()

    if args.batch is None:
        args.batch = 8 if args.action == "fit" else 4
    if args.split is None:
        args.split = "val" if args.action in ("diagnose", "intervene") else "test"

    if min(args.epochs, args.batch, args.repeats) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("epochs, batch and repeats must be positive; seeds must be distinct")

    if args.root is not None:
        root = args.root.resolve()
    elif os.environ.get("EXP_ROOT"):
        root = Path(os.environ["EXP_ROOT"]).resolve()
    elif args.action == "smoke":
        root = Path(".").resolve()
    else:
        marker = "05_results" if args.action == "pack-reports" else "02_processed"
        cwd = Path(".").resolve()
        parent = cwd.parent
        if (cwd / marker).is_dir():
            root = cwd
        elif (parent / marker).is_dir():
            root = parent
            print(f"[EXP_ROOT] auto-detected parent directory: {root}")
        else:
            raise SystemExit(
                f"Cannot find {marker}/ under '{cwd}' or '{parent}'. "
                "Set EXP_ROOT or pass --root <path_to_dataset_host_root>."
            )
    use_salsa_out = (
        args.action in ("diagnose", "intervene", "fit")
        or (args.models is not None and any(m.startswith("SALSA") for m in args.models))
    )
    out = args.out_dir.resolve() if args.out_dir else (
        root / "05_results" / ("salsa_guided" if use_salsa_out else "rv_geometry")
    )

    if args.action == "check":
        check(root, args.weather)
        return
    if args.action == "manifest":
        from rv_workflow_tools import generate_data_manifest, verify_data_manifest

        repo_dir = Path(__file__).resolve().parent
        if args.manifest_mode == "generate":
            res = generate_data_manifest(
                root, args.manifest_file, include_frames=args.include_frames, repo_dir=repo_dir
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return
        res = verify_data_manifest(root, args.manifest_file)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["ok"]:
            raise SystemExit(1)
        return
    if args.action == "pack-reports":
        from rv_workflow_tools import pack_reports

        repo_dir = Path(__file__).resolve().parent
        src = args.out_dir.resolve() if args.out_dir else None
        res = pack_reports(root, repo_dir=repo_dir, tag=args.tag, source_dir=src)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    device = require_device(args.device)
    if args.action == "smoke":
        smoke(root, device)
    elif args.action == "screen":
        screen(root, args, device, out)
    elif args.action == "diagnose":
        if args.split == "test":
            p.error("Task A/B primary diagnostics must use --split val or train, not test")
        from rv_salsa_diag import run_diagnose

        res = run_diagnose(
            root=root,
            model_name=args.model,
            weather=args.weather,
            split=args.split,
            seeds=args.seeds,
            device=device,
            out_dir=out,
            source="legacy" if args.source == "auto" else args.source,
        )
        print("Diagnose output:", res["diag_dir"])
        for row in res["oracle_regions"]:
            print(row)
    elif args.action == "intervene":
        if args.split == "test":
            p.error("Task C frozen intervention must use --split val or train, not test")
        from rv_salsa_diag import run_intervene

        res = run_intervene(
            root=root,
            model_name=args.model,
            weather=args.weather,
            split=args.split,
            seeds=args.seeds,
            device=device,
            out_dir=out,
            tau=args.tau,
            blend_a=args.blend_a,
            source="legacy" if args.source == "auto" else args.source,
        )
        print("Intervene output:", res["csv"])
        for row in res["summary"]:
            print(row)
    elif args.action == "fit":
        from rv_train import train_salsa_pair

        models = tuple(args.models) if args.models else ("SALSA-full", "SALSA-guided")
        for seed in args.seeds:
            out_paths = train_salsa_pair(
                root=root,
                models=models,
                seed=seed,
                device=device,
                epochs=args.epochs,
                batch=args.batch,
                lr=args.lr,
                weather=args.weather,
                tau=args.tau,
                init_ckpt=args.init_ckpt,
            )
            print(f"Fit seed {seed} complete:", {k: str(v) for k, v in out_paths.items()})
    elif args.action == "confirm":
        confirm(root, args, device, out)
    elif args.action == "baseline":
        from rv_eval import evaluate

        for seed in args.seeds:
            for name in ("B1", "B2"):
                row = evaluate(
                    root, args.weather, "val", name, seed, device, train_weather=args.weather, out_dir=out
                )
                report(out / "baseline_validation" / f"{args.weather}_{name}_s{seed}.json", row)
                print(name, seed, "val global", row["global_miou"], "legacy", row["legacy_miou"])
    else:
        bench(root, args, device, out)


if __name__ == "__main__":
    main()
