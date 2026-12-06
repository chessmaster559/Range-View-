"""CPU verification tests for 03_code/d7_formal_confirm.py (Direction 7 formal confirmation)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "03_code"))
sys.path.insert(0, str(REPO_ROOT))

import d7_formal_confirm as d7  # noqa: E402


def _make_synthetic_snow_dataset(root: Path, n_frames: int = 3, h: int = 64, w: int = 2048):
    rng = np.random.default_rng(77)
    rv_dir = root / "02_processed" / "rangeview" / "snow"
    split_dir = root / "02_processed" / "splits"
    rv_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        for idx in range(n_frames):
            fid = f"2024_snow_{split}_{idx:04d}"
            manifest[split].append(fid)

            range_img = rng.uniform(2.0, 35.0, size=(h, w)).astype(np.float32)
            # Carve azimuth gaps along every row so occ_targets produces both 0 (free) and 1 (occ)
            range_img[:, 100:260] = 0.0
            range_img[:, 600:720] = 0.0
            mask = (range_img > 0.1).astype(np.uint8)
            refl = rng.uniform(0.05, 0.95, size=(h, w)).astype(np.float32)

            label = np.full((h, w), 1, dtype=np.uint8)  # valid semantic class 1
            label[:, 300:360] = 20  # SemanticSTF snow invalid returns
            label[mask == 0] = 0  # ignore where no return

            np.savez_compressed(
                rv_dir / f"{fid}.npz",
                range=range_img,
                intensity=refl,
                label=label,
                mask=mask,
            )

    (split_dir / "snow_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class D7FormalConfirmTests(unittest.TestCase):
    def test_average_precision_ranking_and_ties(self):
        y = np.array([1, 0, 1, 0], dtype=bool)
        s = np.array([0.9, 0.4, 0.8, 0.1])
        self.assertAlmostEqual(d7.average_precision_score(y, s), 1.0, places=6)

        y2 = np.array([1, 0, 1, 0], dtype=bool)
        s2 = np.array([0.5, 0.5, 0.2, 0.1])
        # First tied bucket [0.5, 0.5]: tp=1, fp=1 -> prec=0.5, rec=0.5; next 0.2: tp=2, fp=1 -> prec=2/3, rec=1.0
        # AP = 0.5 * 0.5 + 0.5 * (2/3) = 7/12
        self.assertAlmostEqual(d7.average_precision_score(y2, s2), 7.0 / 12.0, places=5)

    def test_occ_targets_geometry_and_shuffle_reproducibility(self):
        m = np.array([[0, 1, 0, 0, 1, 1, 0]], dtype=bool)
        occ = d7.occ_targets(m, "geom", seed=42)
        np.testing.assert_allclose(occ[0], np.array([-1.0, 1.0, 0.0, 0.0, 1.0, 1.0, -1.0], dtype=np.float32))

        # Bit-for-bit parity against original per-row loop across 0, 1, 2+ returns
        rng = np.random.default_rng(9)
        m_rand = rng.random((16, 64)) < 0.25
        m_rand[0, :] = False
        m_rand[1, :] = False
        m_rand[1, 17] = True
        ref = np.full(m_rand.shape, -1.0, np.float32)
        for i in range(m_rand.shape[0]):
            idx = np.where(m_rand[i])[0]
            if len(idx) < 2:
                continue
            ref[i, idx] = 1.0
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a > 1:
                    ref[i, a + 1 : b] = 0.0
        np.testing.assert_array_equal(d7.occ_targets(m_rand, "geom", seed=0), ref)

        sh1 = d7.occ_targets(m, "shuffle", seed=123)
        sh2 = d7.occ_targets(m, "shuffle", seed=123)
        np.testing.assert_array_equal(sh1, sh2)
        self.assertEqual(int((sh1 >= 0).sum()), 5)
        self.assertEqual(int((sh1 == 1.0).sum()), 3)
        self.assertEqual(int((sh1 == 0.0).sum()), 2)

    def test_end_to_end_cpu_d7_confirm_and_summarize(self):
        with tempfile.TemporaryDirectory() as td:
            exp_root = Path(td)
            _make_synthetic_snow_dataset(exp_root, n_frames=2, h=64, w=2048)

            cmd_run = [
                sys.executable,
                str(REPO_ROOT / "03_code" / "d7_formal_confirm.py"),
                "--root",
                str(exp_root),
                "--seed",
                "42",
                "--epochs",
                "1",
                "--batch",
                "2",
                "--num-workers",
                "0",
                "--boot-repeats",
                "50",
                "--device",
                "cpu",
                "--summarize",
            ]
            proc = subprocess.run(cmd_run, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"d7_formal_confirm failed:\n{proc.stdout}\n{proc.stderr}")

            out_json = exp_root / "05_results" / "d7_formal_confirm.json"
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("42", data)
            self.assertIn("_summary", data)
            for cfg in d7.CFGS:
                self.assertTrue((exp_root / "04_runs" / "d7_formal" / f"{cfg}_s42" / "best.pth").is_file())
                row = data["42"]["rows"][cfg]
                self.assertEqual(len(row["frame_aps"]), 2)
                self.assertIn("recall_at_5fpr", row)

            pairs = {b["comparison"]: b for b in data["_summary"]["paired_bootstrap"]}
            self.assertIn("ray_joint-baseline", pairs)
            self.assertIn("ray_joint-mtl", pairs)

            # Verify auto-skip without overwriting completed configs
            ckpt_mtime = (exp_root / "04_runs" / "d7_formal" / "ray_joint_s42" / "best.pth").stat().st_mtime
            proc_skip = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "03_code" / "d7_formal_confirm.py"),
                    "--root",
                    str(exp_root),
                    "--seed",
                    "42",
                    "--cfgs",
                    "ray_joint",
                    "--device",
                    "cpu",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_skip.returncode, 0, msg=proc_skip.stderr)
            self.assertIn("[skip][seed42] ray_joint", proc_skip.stdout)
            self.assertEqual(
                (exp_root / "04_runs" / "d7_formal" / "ray_joint_s42" / "best.pth").stat().st_mtime,
                ckpt_mtime,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
