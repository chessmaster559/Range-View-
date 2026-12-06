"""Cross-machine reproducibility helpers: data/weight SHA256 manifests & lightweight report packing."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from rv_core import file_sha256, runtime_provenance

_LIGHTWEIGHT_SUFFIXES = {".json", ".csv", ".png", ".md", ".txt", ".yaml", ".yml"}
_HEAVY_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin", ".npy", ".npz", ".zip", ".tar", ".gz"}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", newline="\n") as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _collect_manifest_targets(root: Path, include_frames: bool = False) -> list[Path]:
    targets: list[Path] = []
    splits_dir = root / "02_processed" / "splits"
    if splits_dir.is_dir():
        targets.extend(sorted(p for p in splits_dir.glob("*.json") if p.is_file()))

    runs_dir = root / "04_runs"
    if runs_dir.is_dir():
        for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            if run.name == "salsa_guided":
                continue
            for name in ("config.yaml", "best.pth", "best.pt"):
                f = run / name
                if f.is_file():
                    targets.append(f)

    if include_frames:
        rv_dir = root / "02_processed" / "rangeview"
        if rv_dir.is_dir():
            targets.extend(sorted(p for p in rv_dir.rglob("*.npz") if p.is_file()))
    return targets


def _summarize_rangeview_counts(root: Path) -> list[str]:
    rv_dir = root / "02_processed" / "rangeview"
    if not rv_dir.is_dir():
        return []
    lines = []
    for weather_dir in sorted(p for p in rv_dir.iterdir() if p.is_dir()):
        files = [p for p in weather_dir.glob("*.npz") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in files)
        lines.append(f"# rangeview/{weather_dir.name}: count={len(files)} bytes={total_bytes}")
    return lines


def generate_data_manifest(
    root: Path, manifest_path: Path, include_frames: bool = False, repo_dir: Path | None = None
) -> dict:
    """Write a standard sha256sum-compatible checksum manifest for splits and baseline runs."""
    root = Path(root).resolve()
    manifest_path = Path(manifest_path).resolve()
    targets = _collect_manifest_targets(root, include_frames=include_frames)
    if not targets:
        raise ValueError(f"No splits or baseline run files found under {root}")

    prov = runtime_provenance(repo_dir=repo_dir)
    lines = [
        "# Range-View EXP_ROOT checksum manifest (verify via: python rv_experiment.py manifest --root <EXP_ROOT> --manifest-mode verify)",
        f"# generated_at={datetime.now().isoformat(timespec='seconds')} include_frames={bool(include_frames)} git_commit={prov['git_commit']}",
        *_summarize_rangeview_counts(root),
    ]
    entries = []
    for path in targets:
        rel = path.relative_to(root).as_posix()
        digest = file_sha256(path)
        lines.append(f"{digest}  {rel}")
        entries.append({"path": rel, "sha256": digest})

    _atomic_write_text(manifest_path, "\n".join(lines) + "\n")
    return {
        "manifest": str(manifest_path),
        "count": len(entries),
        "include_frames": bool(include_frames),
        "entries": entries,
    }


def verify_data_manifest(root: Path, manifest_path: Path) -> dict:
    """Verify files in root against a sha256sum manifest and report missing/mismatched paths."""
    root = Path(root).resolve()
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    expected: list[tuple[str, str]] = []
    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{manifest_path}:{lineno}: invalid sha256 entry {raw!r}")
        digest, rel = parts[0].lower(), parts[1].strip().lstrip("./")
        expected.append((digest, rel))

    if not expected:
        raise ValueError(f"{manifest_path}: manifest contains no checksum entries")

    missing = []
    mismatched = []
    matched = 0
    for digest, rel in expected:
        target = root / rel
        if not target.is_file():
            missing.append(rel)
            continue
        actual = file_sha256(target)
        if actual.lower() != digest:
            mismatched.append({"path": rel, "expected": digest, "actual": actual})
        else:
            matched += 1

    ok = not missing and not mismatched
    return {
        "manifest": str(manifest_path),
        "ok": ok,
        "total": len(expected),
        "matched": matched,
        "missing": missing,
        "mismatched": mismatched,
    }


def _sanitize_tag(tag: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag.strip()).strip("._")
    if not clean:
        raise ValueError(f"Invalid empty report tag from {tag!r}")
    return clean


def pack_reports(
    root: Path,
    repo_dir: Path,
    tag: str | None = None,
    source_dir: Path | None = None,
) -> dict:
    """Copy lightweight evaluation CSV/JSON/PNG outputs (excluding checkpoints) into repo/reports/<tag>."""
    root = Path(root).resolve()
    repo_dir = Path(repo_dir).resolve()
    prov = runtime_provenance(repo_dir=repo_dir)
    if not tag:
        host = _sanitize_tag(prov.get("hostname") or "host")
        tag = f"{host}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        tag = _sanitize_tag(tag)

    dest_dir = repo_dir / "reports" / tag
    dest_dir.mkdir(parents=True, exist_ok=True)

    results_src = Path(source_dir).resolve() if source_dir is not None else (root / "05_results" / "salsa_guided")
    if not results_src.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_src}")

    copied = []
    for item in sorted(results_src.rglob("*")):
        if not item.is_file():
            continue
        suf = item.suffix.lower()
        if suf in _HEAVY_SUFFIXES or suf not in _LIGHTWEIGHT_SUFFIXES:
            continue
        rel = Path("salsa_guided") / item.relative_to(results_src)
        out_path = dest_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, out_path)
        copied.append(rel.as_posix())

    runs_src = root / "04_runs" / "salsa_guided"
    if runs_src.is_dir():
        for run in sorted(p for p in runs_src.iterdir() if p.is_dir()):
            for name in ("manifest.json", "history.json", "config.yaml", "log.csv"):
                src_file = run / name
                if src_file.is_file():
                    rel = Path("runs_metadata") / run.name / name
                    out_path = dest_dir / rel
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, out_path)
                    copied.append(rel.as_posix())

    if not copied:
        raise ValueError(f"No lightweight report files found in {results_src}")

    env_meta = {
        "tag": tag,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_results_dir": str(results_src),
        "provenance": prov,
        "files": copied,
    }
    _atomic_write_text(dest_dir / "ENVIRONMENT.json", json.dumps(env_meta, ensure_ascii=False, indent=2) + "\n")
    return {"report_dir": str(dest_dir), "tag": tag, "file_count": len(copied), "files": copied}
