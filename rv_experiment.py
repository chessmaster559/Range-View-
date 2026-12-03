"""Run the lightweight SemanticSTF experiments from Windows PowerShell."""
import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from rv_core import FrameDataset, build_model, features, frame_confusions, mean_iou


CONFIGS = ("C0", "C1", "C2", "C3")
WEATHERS = ("dense_fog", "snow", "rain", "light_fog")


def require_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this Python. Install a CUDA PyTorch build or pass --device cpu for smoke.")
    return torch.device(name)


def report(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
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
            continue  # Check manifest only before candidate selection.
        count = torch.zeros(20, dtype=torch.long)
        sample_intensity = []
        for record in data:
            valid = record["mask"] & (record["y"] > 0)
            count += torch.bincount(record["y"][valid], minlength=20)
            sample_intensity.append(record["x"][1][valid][::256])
        intensities = torch.cat(sample_intensity)
        if not intensities.numel():
            raise ValueError(f"{weather}/{split}: no labeled returns")
        print("  class support:", count.tolist(), " intensity p5/p50/p95:",
              torch.quantile(intensities, torch.tensor([0.05, 0.5, 0.95])).tolist())
    for name in ("B1", "B2"):
        missing = [seed for seed in (42, 123, 2024)
                   if not all((root / "04_runs" / f"{name}_s{seed}" / file).is_file()
                              for file in ("best.pth", "config.yaml"))]
        print(f"{name}: missing config/checkpoint for seeds {missing}")


def smoke(root, device):
    torch.manual_seed(42)
    model = build_model(root, "C1").to(device)
    x = torch.zeros(1, 2, 64, 2048, device=device)
    m = torch.zeros_like(x[:, 0], dtype=torch.bool)
    assert features(x, m, "C1").count_nonzero() == 0
    m[0, 30, [0, -1]] = True
    x[0, 0, 30, [0, -1]] = torch.tensor([2., 4.], device=device)
    inputs = features(x, m, "C1")
    torch.testing.assert_close(inputs[0, 4, 30, 0], torch.tensor(0.5, device=device))
    assert torch.isfinite(inputs).all()
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits, _ = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits.movedim(1, -1)[m],
                                                  torch.ones(2, device=device, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters()
                                        if p.grad is not None)
    y = torch.tensor([[[1, 1, 0]], [[1, 2, 2]]])
    valid = y > 0
    pred = torch.tensor([[[1, 1, 1]], [[2, 2, 2]]])
    cm = frame_confusions(pred, y, valid)
    pred[0, 0, 2] = 19
    np.testing.assert_array_equal(cm, frame_confusions(pred, y, valid))
    np.testing.assert_allclose(mean_iou(cm.sum(0)), 2 / 3)
    print(f"OK {device}, input={tuple(inputs.shape)}, logits={tuple(logits.shape)}, "
          f"trainable parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


def screen(root, args, device, out):
    from rv_train import train
    from rv_eval import evaluate

    scores = {}
    details = {}
    selection_path = out / f"selection_{args.weather}.json"
    if selection_path.is_file():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if (previous["seed"], previous["epochs"], previous["batch"]) != (args.seed, args.epochs, args.batch):
            raise ValueError(f"Frozen screen settings differ in {selection_path}; archive this experiment before starting a new one.")
    for name in CONFIGS:
        best = train(root, name, args.seed, device, epochs=args.epochs,
                     batch=args.batch, weather=args.weather)
        scores[name] = float(torch.load(best, map_location="cpu", weights_only=True)["val_miou"])
        details[name] = evaluate(root, args.weather, "val", name, args.seed, device, train_weather=args.weather)
    # An unchanged control is itself a possible winner. No test feedback used.
    candidate = max(CONFIGS, key=scores.get)
    selection = dict(weather=args.weather, seed=args.seed, epochs=args.epochs,
                     batch=args.batch, candidate=candidate, scores=scores, validation=details)
    report(selection_path, selection)
    print("Validation mIoU:", scores, "selected:", candidate)


def confirm(root, args, device, out):
    from rv_train import train
    from rv_eval import evaluate, compare

    selection = json.loads((out / f"selection_{args.weather}.json").read_text(encoding="utf-8"))
    candidate = selection["candidate"]
    for seed in args.seeds:
        for old in ("B1", "B2"):
            for filename in ("config.yaml", "best.pth"):
                checkpoint = root / "04_runs" / f"{old}_s{seed}" / filename
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
        for name in dict.fromkeys(("C0", candidate)):
            train(root, name, seed, device, epochs=selection["epochs"],
                  batch=selection["batch"], weather=args.weather)
    for weather in args.weathers:
        rows = []
        for seed in args.seeds:
            for name in dict.fromkeys(("B1", "B2", "C0", candidate)):
                result = evaluate(root, weather, "test", name, seed, device, train_weather=args.weather)
                rows.append(result)
                print(weather, name, seed, "global", result["global_miou"], "legacy", result["legacy_miou"])
        comparison = compare(root, weather, candidate, args.seeds, train_weather=args.weather)
        comparison["per_run"] = rows
        legacy = [r["legacy_miou"] for r in rows if r["model"] == candidate]
        if args.weather == weather == "dense_fog" and all(v is not None for v in legacy):
            comparison["historical_candidate_mean"] = float(np.mean(legacy))
            comparison["historical_anchors"] = {"B1": 0.2190, "B2": 0.2170}
        report(out / f"comparison_{args.weather}_{weather}.json", comparison)


def bench(root, args, device, out):
    from rv_core import legacy_module
    from rv_eval import load_model

    selection = json.loads((out / f"selection_{args.weather}.json").read_text(encoding="utf-8"))
    data = FrameDataset(root, args.weather, "val")
    original = legacy_module(root)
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
    for name in dict.fromkeys(("B1", "B2", selection["candidate"])):
        model = load_model(root, name, args.seed, device, train_weather=args.weather)
        model.eval()
        def prepare(sample):
            x, mask = sample["x"], sample["mask"]
            if name == "B2":
                filtered, _ = original.RangeViewDataset._stat_filter(x[0].cpu().numpy(), mask.cpu().numpy())
                x = x.clone()
                x[0] = torch.from_numpy(filtered).to(x.device)
            x = x[None].to(device)
            return x if name in ("B1", "B2") else features(x, mask[None].to(device), name)

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            warm_input = prepare(samples[0])
            for _ in range(50):
                model(warm_input)
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            forward, pipeline = [], []
            for i in range(args.repeats):
                # Decoded CPU range image in RAM -> host label image. Excludes NPZ I/O.
                start = time.perf_counter()
                inputs = prepare(samples[i % len(samples)])
                sync()
                mid = time.perf_counter()
                logits, _ = model(inputs)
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
                    logits, _ = model(prepare({"x": image, "mask": occupied}))
                    logits.argmax(1).reshape(-1)[index].cpu()
                    sync()
                    if i >= 50:
                        raw_times.append((time.perf_counter() - start) * 1000)
        metrics[name] = dict(parameters=sum(p.numel() for p in model.parameters()),
                             forward_ms_p50_p95=np.percentile(forward, [50, 95]).tolist(),
                             decoded_rv_to_cpu_labels_ms_p50_p95=np.percentile(pipeline, [50, 95]).tolist(),
                             gpu_peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20
                             if device.type == "cuda" else None)
        if raw_times:
            metrics[name]["raw_host_points_to_host_labels_ms_p50_p95"] = np.percentile(raw_times, [50, 95]).tolist()
            metrics[name]["raw_point_counts"] = [len(c) for c in clouds]
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    result = dict(device=hardware, torch_version=str(torch.__version__), amp=device.type == "cuda",
                  repeats=args.repeats, seed=args.seed, metrics=metrics)
    report(out / f"latency_{args.weather}.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "smoke", "screen", "confirm", "bench", "baseline"))
    p.add_argument("--root", type=Path, default=Path(os.environ.get("EXP_ROOT", ".")))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--weather", choices=WEATHERS, default="dense_fog", help="training weather")
    p.add_argument("--weathers", nargs="+", choices=WEATHERS, default=list(WEATHERS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--raw-dir", type=Path, help="optional flat directory of SemanticSTF validation .bin files for raw point timing")
    args = p.parse_args()
    if min(args.epochs, args.batch, args.repeats) < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("epochs, batch and repeats must be positive; seeds must be distinct")
    root = args.root.resolve()
    out = root / "05_results" / "rv_geometry"
    if not (root / "03_code" / "s07_train_joint.py").is_file():
        p.error("point --root or EXP_ROOT at the experiment containing 03_code/s07_train_joint.py")
    if args.action == "check":
        check(root, args.weather)
        return
    device = require_device(args.device)
    if args.action == "smoke":
        smoke(root, device)
    elif args.action == "screen":
        screen(root, args, device, out)
    elif args.action == "confirm":
        confirm(root, args, device, out)
    elif args.action == "baseline":
        from rv_eval import evaluate
        for seed in args.seeds:
            for name in ("B1", "B2"):
                row = evaluate(root, args.weather, "val", name, seed, device, train_weather=args.weather)
                report(out / "baseline_validation" / f"{args.weather}_{name}_s{seed}.json", row)
                print(name, seed, "val global", row["global_miou"], "legacy", row["legacy_miou"])
    else:
        bench(root, args, device, out)


if __name__ == "__main__":
    main()
