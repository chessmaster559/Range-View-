"""SemanticSTF range-view frames, LiteUNet construction and shared scoring."""

import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import Dataset


SHAPE = (64, 2048)
CLASS_NAMES = (
    "ignore", "car", "bicycle", "motorcycle", "truck", "other-vehicle",
    "person", "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
)
NUM_CLASSES = len(CLASS_NAMES)
CONFIG_CHANNELS = {
    "C0": 2, "C1": 5, "C2": 5, "C3": 5,
    "SALSA-full": 2, "SALSA-guided": 2, "SALSA": 2,
}


class FrameDataset(Dataset):
    """Read the original s02 NPZ layout using exactly the given s03 split."""

    def __init__(self, root, weather, split):
        if weather not in ("dense_fog", "light_fog", "rain", "snow"):
            raise ValueError(f"Unknown SemanticSTF weather: {weather!r}")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split!r}")
        processed = Path(root) / "02_processed"
        manifest = processed / "splits" / f"{weather}_split.json"
        with manifest.open(encoding="utf-8-sig") as handle:
            splits = json.load(handle)
        seen = {}
        for name in ("train", "val", "test"):
            if not isinstance(splits.get(name), list):
                raise ValueError(f"{manifest}: missing list for {name}")
            for frame_id in splits[name]:
                if not isinstance(frame_id, str) or not frame_id or (
                    PureWindowsPath(frame_id).name != frame_id or ":" in frame_id
                    or frame_id in (".", "..")
                ):
                    raise ValueError(f"{manifest}: invalid frame ID {frame_id!r}")
                key = frame_id.casefold()
                if key in seen:
                    raise ValueError(f"{manifest}: frame {frame_id} repeated in {seen[key]} and {name}")
                seen[key] = name
        self.ids = sorted(splits[split])
        self.directory = processed / "rangeview" / weather
        self.weather = weather
        self.split = split
        if not self.ids:
            raise ValueError(f"{manifest}: empty {split} split")
        for frame_id in self.ids:
            path = self.directory / f"{frame_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        frame_id = self.ids[index]
        path = self.directory / f"{frame_id}.npz"
        try:
            with np.load(path, allow_pickle=False) as frame:
                distance, intensity, label, mask = (
                    frame[key] for key in ("range", "intensity", "label", "mask")
                )
            if any(a.shape != SHAPE for a in (distance, intensity, label, mask)):
                raise ValueError(f"expected four arrays of shape {SHAPE}")
            if mask.dtype != np.bool_ and (
                mask.dtype.kind not in "ui" or np.any((mask != 0) & (mask != 1))
            ):
                raise ValueError("mask must contain boolean or integer 0/1")
            if label.dtype.kind not in "ui" or label.min() < 0 or label.max() > 20:
                raise ValueError("expected integer SemanticSTF labels in [0,20]")
            if distance.dtype.kind not in "uif" or intensity.dtype.kind not in "uif":
                raise ValueError("range and intensity must be real-valued arrays")
            mask = mask.astype(bool, copy=False)
            x = np.stack((distance, intensity)).astype(np.float32, copy=False)
            if not np.isfinite(x).all() or np.any(x[0] < 0):
                raise ValueError("range/intensity must be finite and range nonnegative")
            x[:, ~mask] = 0.0
            label = label.astype(np.int64, copy=False)
            label[label == 20] = 0
        except (OSError, ValueError, EOFError, KeyError, BadZipFile) as error:
            raise ValueError(f"{path}: {error}") from error
        return {"id": frame_id, "x": torch.from_numpy(x), "y": torch.from_numpy(label),
                "mask": torch.from_numpy(mask)}


@lru_cache(maxsize=4)
def legacy_module(root):
    """Load the original s07 model from EXP_ROOT if present, else fall back to this repo."""
    candidates = [
        Path(root).resolve() / "03_code" / "s07_train_joint.py",
        Path(__file__).resolve().parent / "03_code" / "s07_train_joint.py",
    ]
    for source in candidates:
        if source.is_file():
            spec = importlib.util.spec_from_file_location("rv_legacy_s07", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"Could not locate 03_code/s07_train_joint.py in {candidates}")


@lru_cache(maxsize=4)
def salsa_module(source_root=None):
    """Load pure SalsaNextLite definitions without importing s23's training config."""
    candidates = [Path(__file__).resolve().parent / "03_code" / "salsa_model.py"]
    if source_root is not None:
        candidates.append(Path(source_root).resolve() / "03_code" / "salsa_model.py")
    for source in candidates:
        if source.is_file():
            spec = importlib.util.spec_from_file_location("rv_salsa_model", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"Could not locate 03_code/salsa_model.py in {candidates}")


def build_salsa(source_root=None, variant="SALSA-full", width=20, tau=0.20, init_a=0.05):
    """Instantiate SALSA-full or SALSA-guided with explicit variant checks."""
    mod = salsa_module(source_root)
    if variant in ("SALSA", "SALSA-full"):
        upsample = "bilinear"
    elif variant == "SALSA-guided":
        upsample = "range_guided"
    else:
        raise ValueError(f"Unknown SALSA variant: {variant!r}")
    return mod.SalsaNextLite(
        in_ch=2, n_classes=NUM_CLASSES, width=int(width), upsample=upsample, tau=tau, init_a=init_a
    )


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_structured_config(path):
    """Read JSON- or YAML-formatted config.yaml robustly across legacy scripts."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(f"{path}: failed to parse JSON and PyYAML is not installed") from exc
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected mapping in config file")
    return data


def runtime_provenance(repo_dir=None, device=None):
    """Return best-effort git/python/torch/cuda metadata without failing offline."""
    repo = Path(repo_dir).resolve() if repo_dir is not None else Path(__file__).resolve().parent
    git_commit = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            git_commit = proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        git_commit = None

    cuda_avail = torch.cuda.is_available()
    dev_name = None
    if device is not None and torch.device(device).type == "cuda" and cuda_avail:
        dev_name = torch.cuda.get_device_name(torch.device(device))
    elif cuda_avail:
        dev_name = torch.cuda.get_device_name(0)
    else:
        dev_name = platform.processor() or platform.machine()

    return {
        "git_commit": git_commit,
        "hostname": platform.node() or None,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(cuda_avail),
        "device_name": dev_name,
    }


def build_model(root, config):
    if config in ("SALSA", "SALSA-full", "SALSA-guided"):
        return build_salsa(root, variant=config)
    return legacy_module(root).LiteUNet(
        in_ch=CONFIG_CHANNELS[config], n_classes=NUM_CLASSES, width=32,
        use_denoise_head=False, use_conf_weight=False, use_uncertainty_head=False,
    )


def features(x, mask, config):
    if CONFIG_CHANNELS[config] == 2:
        return x.float()
    from rv_features import range_view_features
    return range_view_features(x[:, 0].float(), x[:, 1].float(), mask)


def frame_confusions(pred, y, valid):
    """Each physical frame has its own [truth,prediction] histogram, including pred 0."""
    if pred.shape != y.shape or valid.shape != y.shape or y.ndim != 3:
        raise ValueError("expected matching (batch,height,width) tensors")
    valid = valid.bool() & (y > 0) & (y < NUM_CLASSES)
    offsets = torch.arange(y.shape[0], device=y.device)[:, None, None] * NUM_CLASSES**2
    encoded = (offsets + y.long() * NUM_CLASSES + pred.long())[valid]
    counts = np.bincount(encoded.detach().cpu().numpy(), minlength=y.shape[0] * NUM_CLASSES**2)
    return counts.reshape(-1, NUM_CLASSES, NUM_CLASSES).astype(np.int64, copy=False)


def mean_iou(cm, classes=None):
    """Default macro average is over classes with support in this split's ground truth."""
    cm = np.asarray(cm)
    if cm.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"expected a {NUM_CLASSES}x{NUM_CLASSES} confusion matrix")
    ground_truth = cm.sum(axis=1)
    if classes is None:
        classes = np.flatnonzero(ground_truth[1:]) + 1
    indices = np.asarray(classes, dtype=np.int64)
    if indices.ndim != 1 or np.any((indices < 1) | (indices >= NUM_CLASSES)):
        raise ValueError("classes must be a 1-D sequence of IDs in [1,19]")
    correct = cm.diagonal()[indices]
    union = ground_truth[indices] + cm.sum(axis=0)[indices] - correct
    present = union > 0
    return float(np.mean(correct[present] / union[present])) if present.any() else float("nan")
