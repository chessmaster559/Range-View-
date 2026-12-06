"""Train the Range-View controls and select checkpoints on validation mIoU."""
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rv_core import FrameDataset, build_model, build_salsa, features, file_sha256, frame_confusions, mean_iou


def _atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        writer(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _json(path, obj):
    _atomic_write(path, lambda tmp: tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"))


@contextmanager
def _exclusive_run(folder):
    """OS releases the per-run lock on exit, including a killed process."""
    with (folder / "writer.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another training process holds {folder}") from exc
        yield


def _class_weights(ds):
    counts = torch.zeros(20, dtype=torch.long)
    for i in range(len(ds)):
        frame = ds[i]
        y = frame["y"]
        valid = frame["mask"] & (y > 0) & (y < 20)
        counts += torch.bincount(y[valid], minlength=20)
    present = counts > 0
    if not present.any():
        raise ValueError("No labelled returns in the training split")
    weights = torch.zeros(20)
    freq = counts[present].double()
    weights[present] = (torch.quantile(freq, 0.5) / freq).sqrt().clamp(0.5, 3).float()
    return weights, counts


def _train_epoch(loader, model, optimizer, scaler, device, config, weights, accumulation, rng):
    model.train()
    weights_dev = weights.to(device)
    batches = iter(loader)
    loss_sum, total_weight, skipped, updates = 0.0, 0.0, 0, 0
    while group := list(islice(batches, accumulation)):
        parts = []
        mass = 0.0
        for rows in group:
            x, y, m = rows["x"], rows["y"], rows["mask"]
            target = torch.where(m & (y > 0) & (y < 20), y, 0)
            weight_sum = torch.bincount(target.reshape(-1), minlength=20).double() @ weights.double()
            if weight_sum.item() == 0:
                skipped += 1
                continue
            if config in ("C2", "C3"):
                shifts = torch.randint(x.shape[-1], (len(x),), generator=rng).tolist()
                x, m, target = [torch.stack([v.roll(s, -1) for v, s in zip(t, shifts)])
                                for t in (x, m, target)]
            parts.append((x, m, target))
            mass += weight_sum.item()
        if not parts:
            continue
        optimizer.zero_grad(set_to_none=True)
        for x, m, target in parts:
            inputs = features(x.to(device), m.to(device), config)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, _ = model(inputs)
                loss = F.cross_entropy(logits.float(), target.to(device), weight=weights_dev,
                                       ignore_index=0, reduction="sum") / mass
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            loss_sum += loss.item() * mass
        scaler.step(optimizer)
        scaler.update()
        total_weight += mass
        updates += 1
    if not updates:
        raise ValueError("No supervised updates in this epoch; check masks, labels and class counts")
    return loss_sum / total_weight, skipped, updates


@torch.no_grad()
def _validate(loader, model, config, device):
    model.eval()
    matrix = torch.zeros(20, 20, dtype=torch.int64)
    for rows in loader:
        x, mask = rows["x"].to(device), rows["mask"].to(device)
        inputs = features(x, mask, config)
        logits, _ = model(inputs)
        y = rows["y"]
        valid = rows["mask"] & (y > 0) & (y < 20)
        counts = frame_confusions(logits.argmax(1).cpu(), y, valid)
        matrix += torch.as_tensor(counts).cpu().sum(0)
    if not matrix.sum():
        raise ValueError("Validation split has no labelled returns")
    score = float(mean_iou(matrix.numpy()))
    if not math.isfinite(score):
        raise ValueError("Validation mIoU is not finite")
    return score


def train(root: Path, config: str, seed: int, device: torch.device, epochs=50,
          batch=4, weather="dense_fog") -> Path:
    """Resume a matching run, or return the previously completed best checkpoint."""
    root, device = Path(root), torch.device(device)
    if config not in ("C0", "C1", "C2", "C3") or epochs < 1 or batch not in (1, 2, 4):
        raise ValueError("Use config C0/C1/C2/C3, positive epochs and batch 4, 2 or 1")
    run = root / "04_runs" / "rv_geometry" / f"{weather}_{config}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    split_file = root / "02_processed" / "splits" / f"{weather}_split.json"
    splits = json.loads(split_file.read_text(encoding="utf-8-sig"))
    used_frames = {key: sorted(splits[key]) for key in ("train", "val")}
    split_hash = hashlib.sha256(json.dumps(used_frames, sort_keys=True).encode()).hexdigest()
    spec = dict(version=1, config=config, seed=seed, epochs=epochs, batch=batch,
                accumulation=4 // batch, weather=weather, split_sha256=split_hash,
                optimizer="AdamW", lr=0.001, weight_decay=0.0001, patience=10)
    with _exclusive_run(run):
        manifest = run / "manifest.json"
        if manifest.exists():
            recorded = json.loads(manifest.read_text(encoding="utf-8"))
            if recorded["spec"] != spec:
                raise ValueError(f"Existing training configuration differs at {manifest}")
        else:
            if any((run / name).exists() for name in ("last.pt", "best.pt")):
                raise ValueError(f"Unidentified checkpoints in {run}")
            _json(manifest, dict(spec=spec, frames=used_frames, python=sys.version,
                                 torch=str(torch.__version__), cuda=torch.version.cuda,
                                 device=str(device), gpu=torch.cuda.get_device_name(device)
                                 if device.type == "cuda" else None))
        return _run(root, run, spec, device)


def _run(root, run, spec, device):
    config, seed, weather = spec["config"], spec["seed"], spec["weather"]
    epochs, batch = spec["epochs"], spec["batch"]
    best_path, last_path = run / "best.pt", run / "last.pt"
    state = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    if state is not None:
        if state["spec"] != spec:
            raise ValueError(f"Checkpoint configuration differs at {last_path}")
        # last.pt is authoritative even if execution stopped between the two atomic saves.
        _atomic_write(best_path, lambda p: torch.save(state["best"], p))
        _json(run / "history.json", state["history"])
        if state["complete"]:
            return best_path

    torch.manual_seed(seed)
    train_ds = FrameDataset(root, weather, "train")
    val_ds = FrameDataset(root, weather, "val")
    if not len(train_ds) or not len(val_ds):
        raise ValueError("Training and validation splits must both contain frames")
    model = build_model(root, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    weights = torch.ones(20)
    weights[0] = 0
    best, history, stale = None, [], 0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        weights, best, history, stale = state["weights"], state["best"], state["history"], state["stale"]
        del state
    elif config == "C3":
        weights, counts = _class_weights(train_ds)
        _json(run / "class_weights.json", dict(counts=counts.tolist(), weights=weights.tolist()))

    validation = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(history) + 1, epochs + 1):
        epoch_seed = seed + epoch * 65537
        torch.manual_seed(epoch_seed)
        order = torch.Generator().manual_seed(epoch_seed)
        aug_rng = torch.Generator().manual_seed(epoch_seed + 1)
        training = DataLoader(train_ds, batch_size=batch, shuffle=True, generator=order, num_workers=0)
        loss, skipped, updates = _train_epoch(training, model, optimizer, scaler, device, config,
                                               weights, spec["accumulation"], aug_rng)
        score = _validate(validation, model, config, device)
        history.append(dict(epoch=epoch, loss=loss, val_miou=score, skipped_batches=skipped,
                            update_groups=updates, lr=optimizer.param_groups[0]["lr"],
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                            if device.type == "cuda" else None))
        scheduler.step()
        improved = best is None or score > best["val_miou"]
        if improved:
            best = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        config=config, seed=seed, val_miou=score, epoch=epoch, weather=weather)
            stale = 0
        else:
            stale += 1
        complete = epoch == epochs or stale >= spec["patience"]
        last = dict(spec=spec, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), weights=weights,
                    best=best, history=history, stale=stale, complete=complete)
        _atomic_write(last_path, lambda p: torch.save(last, p))
        if improved:
            _atomic_write(best_path, lambda p: torch.save(best, p))
        _json(run / "history.json", history)
        print(f"{config} seed {seed} epoch {epoch}/{epochs} loss {loss:.5f} "
              f"val mIoU {score:.4f} best {best['val_miou']:.4f}", flush=True)
        if complete:
            break
    return best_path


def _salsa_probe_physical_batch(root, device, target_batch=8, width=20):
    """Test whether batch_size fits in GPU VRAM on 64x2048 for SALSA-guided; fallback to 4 if OOM."""
    if device.type != "cuda":
        return min(int(target_batch), 4)
    model = build_salsa(root, variant="SALSA-guided", width=width).to(device)
    model.train()
    try:
        x = torch.randn(int(target_batch), 2, 64, 2048, device=device)
        x[:, 0] = x[:, 0].abs() + 1.0
        m = torch.ones(int(target_batch), 64, 2048, device=device, dtype=torch.bool)
        y = torch.ones(int(target_batch), 64, 2048, device=device, dtype=torch.long)
        with torch.autocast(device_type="cuda"):
            logits, _ = model(x, mask=m)
            loss = F.cross_entropy(logits.float(), y)
        loss.backward()
        torch.cuda.synchronize(device)
        return int(target_batch)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return 4
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _train_salsa_epoch(loader, model, optimizer, scaler, device, accumulation):
    model.train()
    batches = iter(loader)
    loss_sum, total_valid, skipped, updates = 0.0, 0, 0, 0
    while group := list(islice(batches, accumulation)):
        parts = []
        mass = 0
        for rows in group:
            x, y, m = rows["x"], rows["y"], rows["mask"]
            target = torch.where(m & (y > 0) & (y < 20), y, 0)
            n_sup = int((target > 0).sum().item())
            if n_sup == 0:
                skipped += 1
                continue
            parts.append((x, m, target))
            mass += n_sup
        if not parts:
            continue
        optimizer.zero_grad(set_to_none=True)
        for x, m, target in parts:
            x_dev, m_dev = x.to(device), m.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, _ = model(x_dev, mask=m_dev)
                loss = F.cross_entropy(logits.float(), target.to(device), ignore_index=0, reduction="sum") / mass
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SALSA training loss")
            scaler.scale(loss).backward()
            loss_sum += loss.item() * mass
        scaler.step(optimizer)
        scaler.update()
        total_valid += mass
        updates += 1
    if not updates:
        raise ValueError("No supervised updates in this epoch")
    return loss_sum / total_valid, skipped, updates


@torch.no_grad()
def _validate_salsa(loader, model, device):
    model.eval()
    matrix = torch.zeros(20, 20, dtype=torch.int64)
    for rows in loader:
        x, mask = rows["x"].to(device), rows["mask"].to(device)
        logits, _ = model(x, mask=mask)
        y = rows["y"]
        valid = rows["mask"] & (y > 0) & (y < 20)
        counts = frame_confusions(logits.argmax(1).cpu(), y, valid)
        matrix += torch.as_tensor(counts).cpu().sum(0)
    if not matrix.sum():
        raise ValueError("Validation split has no labelled returns")
    score = float(mean_iou(matrix.numpy()))
    if not math.isfinite(score):
        raise ValueError("Validation mIoU is not finite")
    return score


def train_salsa_arm(
    root: Path,
    variant: str,
    seed: int,
    device: torch.device,
    epochs=50,
    batch=8,
    physical_batch=None,
    lr=1e-4,
    weather="dense_fog",
    width=20,
    tau=0.20,
    init_a=0.05,
    init_state=None,
    protocol="scratch_paired",
    shared_init_sha256=None,
) -> Path:
    """Train SALSA-full or SALSA-guided under 04_runs/salsa_guided with isolated resume/lock."""
    root, device = Path(root), torch.device(device)
    if variant not in ("SALSA-full", "SALSA-guided"):
        raise ValueError(f"Unsupported SALSA variant: {variant!r}")
    if physical_batch is None:
        physical_batch = _salsa_probe_physical_batch(root, device, target_batch=batch, width=width)
    accumulation = max(1, (int(batch) + int(physical_batch) - 1) // int(physical_batch))
    eff_batch = int(physical_batch) * accumulation

    run = root / "04_runs" / "salsa_guided" / f"{weather}_{variant}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    split_file = root / "02_processed" / "splits" / f"{weather}_split.json"
    splits = json.loads(split_file.read_text(encoding="utf-8-sig"))
    used_frames = {key: sorted(splits[key]) for key in ("train", "val")}
    split_hash = hashlib.sha256(json.dumps(used_frames, sort_keys=True).encode()).hexdigest()

    spec = dict(
        version=1,
        config=variant,
        seed=int(seed),
        epochs=int(epochs),
        requested_batch=int(batch),
        physical_batch=int(physical_batch),
        accumulation=int(accumulation),
        effective_batch=int(eff_batch),
        weather=weather,
        split_sha256=split_hash,
        optimizer="AdamW",
        lr=float(lr),
        weight_decay=0.0001,
        patience=10,
        width=int(width),
        tau=float(tau),
        init_a=float(init_a),
        protocol=protocol,
        shared_init_sha256=shared_init_sha256,
    )

    with _exclusive_run(run):
        manifest = run / "manifest.json"
        if manifest.exists():
            recorded = json.loads(manifest.read_text(encoding="utf-8"))
            if recorded["spec"] != spec:
                raise ValueError(f"Existing SALSA training spec differs at {manifest}")
        else:
            if any((run / name).exists() for name in ("last.pt", "best.pt")):
                raise ValueError(f"Unidentified checkpoints in {run}")
            _json(
                manifest,
                dict(
                    spec=spec,
                    frames=used_frames,
                    python=sys.version,
                    torch=str(torch.__version__),
                    cuda=torch.version.cuda,
                    device=str(device),
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                ),
            )

        best_path, last_path = run / "best.pt", run / "last.pt"
        state = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
        if state is not None:
            if state["spec"] != spec:
                raise ValueError(f"Checkpoint spec differs at {last_path}")
            _atomic_write(best_path, lambda p: torch.save(state["best"], p))
            _json(run / "history.json", state["history"])
            if state["complete"]:
                return best_path

        torch.manual_seed(seed)
        train_ds = FrameDataset(root, weather, "train")
        val_ds = FrameDataset(root, weather, "val")
        model = build_salsa(root, variant=variant, width=width, tau=tau, init_a=init_a)
        if init_state is not None:
            model.load_state_dict(init_state, strict=(variant == "SALSA-full"))
        model = model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

        best, history, stale = None, [], 0
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            best, history, stale = state["best"], state["history"], state["stale"]
            del state

        validation = DataLoader(val_ds, batch_size=max(1, physical_batch), shuffle=False, num_workers=0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(len(history) + 1, epochs + 1):
            epoch_seed = seed + epoch * 65537
            torch.manual_seed(epoch_seed)
            order = torch.Generator().manual_seed(epoch_seed)
            training = DataLoader(
                train_ds, batch_size=physical_batch, shuffle=True, generator=order, num_workers=0
            )
            loss, skipped, updates = _train_salsa_epoch(
                training, model, optimizer, scaler, device, accumulation
            )
            score = _validate_salsa(validation, model, device)
            history.append(
                dict(
                    epoch=epoch,
                    loss=loss,
                    val_miou=score,
                    alpha=model.current_alpha(),
                    skipped_batches=skipped,
                    update_groups=updates,
                    lr=optimizer.param_groups[0]["lr"],
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None,
                )
            )
            scheduler.step()
            improved = best is None or score > best["val_miou"]
            if improved:
                best = dict(
                    model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    config=variant,
                    seed=int(seed),
                    width=int(width),
                    tau=float(tau),
                    init_a=float(init_a),
                    alpha=model.current_alpha(),
                    val_miou=score,
                    epoch=epoch,
                    weather=weather,
                )
                stale = 0
            else:
                stale += 1
            complete = epoch == epochs or stale >= spec["patience"]
            last = dict(
                spec=spec,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                best=best,
                history=history,
                stale=stale,
                complete=complete,
            )
            _atomic_write(last_path, lambda p: torch.save(last, p))
            if improved:
                _atomic_write(best_path, lambda p: torch.save(best, p))
            _json(run / "history.json", history)
            print(
                f"{variant} seed {seed} epoch {epoch}/{epochs} loss {loss:.5f} "
                f"val mIoU {score:.4f} best {best['val_miou']:.4f} a={model.current_alpha():.4f}",
                flush=True,
            )
            if complete:
                break
    return best_path


def train_salsa_pair(
    root: Path,
    models=("SALSA-full", "SALSA-guided"),
    seed=42,
    device="cuda",
    epochs=50,
    batch=8,
    lr=1e-4,
    weather="dense_fog",
    width=20,
    tau=0.20,
    init_a=0.05,
    init_ckpt=None,
):
    """Train requested SALSA pair with aligned shared initialization and physical batch."""
    root, device = Path(root), torch.device(device)
    physical_batch = _salsa_probe_physical_batch(root, device, target_batch=batch, width=width)

    if init_ckpt is not None:
        ckpt_path = Path(init_ckpt)
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        init_state = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        protocol = f"finetune_from_{ckpt_path.name}"
        init_sha = file_sha256(ckpt_path)
    else:
        torch.manual_seed(int(seed))
        ref = build_salsa(root, variant="SALSA-full", width=width)
        init_state = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
        protocol = "scratch_paired"
        init_sha = None

    results = {}
    for variant in models:
        results[variant] = train_salsa_arm(
            root=root,
            variant=variant,
            seed=seed,
            device=device,
            epochs=epochs,
            batch=batch,
            physical_batch=physical_batch,
            lr=lr,
            weather=weather,
            width=width,
            tau=tau,
            init_a=init_a,
            init_state=init_state,
            protocol=protocol,
            shared_init_sha256=init_sha,
        )
    return results
