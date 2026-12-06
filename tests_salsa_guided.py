"""CPU verification suite for SALSA-full / SALSA-guided diagnostics, intervention, training, and eval."""

from __future__ import annotations

import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "03_code"))
sys.path.insert(0, str(REPO_ROOT))

import salsa_model  # noqa: E402
from rv_core import build_salsa, frame_confusions, legacy_module, load_structured_config  # noqa: E402
from rv_eval import compare_from_npz  # noqa: E402
from rv_salsa_diag import run_diagnose, run_intervene  # noqa: E402
from rv_train import train_salsa_pair  # noqa: E402
from rv_workflow_tools import generate_data_manifest, pack_reports, verify_data_manifest  # noqa: E402


def _make_synthetic_dataset(root: Path, n_frames: int = 2, h: int = 64, w: int = 2048):
    """Create minimal synthetic NPZ frames and split manifest matching FrameDataset."""
    rng = np.random.default_rng(1234)
    rv_dir = root / "02_processed" / "rangeview" / "dense_fog"
    split_dir = root / "02_processed" / "splits"
    rv_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        for idx in range(n_frames):
            frame_id = f"2024_01_01_drive_0001_{split}_{idx:04d}"
            manifest[split].append(frame_id)

            range_img = np.full((h, w), 25.0, dtype=np.float32)
            # Strong depth jump blocks (foreground 4m + background 30m in same 2x2 cells)
            range_img[:, 100:220] = 4.0
            range_img[16:32, 100:220:2] = 30.0
            range_img[32:48, 300:360] = 0.0  # empty holes
            mask = (range_img > 0.1).astype(np.uint8)
            refl = np.clip(rng.uniform(0.1, 0.9, size=(h, w)), 0.0, 1.0).astype(np.float32)

            label = np.full((h, w), 1, dtype=np.uint8)  # class 1 = car
            label[:, 100:220] = 6  # person
            label[:, 220:260] = 18  # pole
            label[mask == 0] = 0  # ignore
            if idx == 0:
                label[0:8, 0:32] = 0  # extra ignore region

            np.savez_compressed(
                rv_dir / f"{frame_id}.npz",
                range=range_img,
                intensity=refl,
                label=label,
                mask=mask,
            )

    (split_dir / "dense_fog_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _make_legacy_salsa_run(root: Path, seed: int = 42):
    run_dir = root / "04_runs" / f"SALSA_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "exp_id": "SALSA",
        "seed": seed,
        "train_weather": "dense_fog",
        "width": 20,
    }
    (run_dir / "config.yaml").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    torch.manual_seed(seed)
    model = build_salsa(root, variant="SALSA-full", width=20)
    torch.save(model.state_dict(), run_dir / "best.pth")
    return run_dir / "best.pth"


class SalsaGuidedUnitTests(unittest.TestCase):
    def test_bilinear_neighbors_matches_pytorch_interpolate(self):
        torch.manual_seed(0)
        d2 = torch.randn(2, 4, 32, 1024, dtype=torch.float32)
        expected = F.interpolate(d2, size=(64, 2048), mode="bilinear", align_corners=False)

        flat_idx, merged_b, _ = salsa_model.bilinear_neighbors(64, 2048, 32, 1024, d2.device)
        d2_flat = d2.reshape(2, 4, 32 * 1024)
        recon = torch.zeros_like(expected)
        for k in range(4):
            idx_k = flat_idx[k].reshape(-1)
            feat_k = d2_flat[:, :, idx_k].view(2, 4, 64, 2048)
            recon += merged_b[k][None, None] * feat_k

        max_diff = float((expected - recon).abs().max().item())
        self.assertLess(max_diff, 1e-6)

    def test_coarse_grid_median_even_odd_and_invalid(self):
        r = torch.tensor(
            [
                [
                    [2.0, 6.0, 1.0, 5.0],
                    [0.0, 0.0, 10.0, 0.0],
                    [0.0, 0.0, 3.0, 3.0],
                    [0.0, 0.0, 3.0, 9.0],
                ]
            ],
            dtype=torch.float32,
        )
        m = r > 0
        med, valid, count, span = salsa_model.compute_coarse_grid(r, m)
        self.assertEqual(tuple(med.shape), (1, 2, 2))
        self.assertTrue(bool(valid[0, 0, 0].item()))
        self.assertAlmostEqual(float(med[0, 0, 0].item()), 4.0, places=5)
        self.assertAlmostEqual(float(span[0, 0, 0].item()), 4.0, places=5)
        self.assertEqual(int(count[0, 0, 0].item()), 2)

        self.assertTrue(bool(valid[0, 0, 1].item()))
        self.assertAlmostEqual(float(med[0, 0, 1].item()), 5.0, places=5)
        self.assertEqual(int(count[0, 0, 1].item()), 3)

        # Empty cell must be flagged invalid (coarse_valid=False, count=0) without introducing NaN
        self.assertFalse(bool(valid[0, 1, 0].item()))
        self.assertEqual(int(count[0, 1, 0].item()), 0)
        self.assertTrue(torch.isfinite(med[0, 1, 0]))

        self.assertTrue(bool(valid[0, 1, 1].item()))
        self.assertAlmostEqual(float(med[0, 1, 1].item()), 3.0, places=5)
        self.assertEqual(int(count[0, 1, 1].item()), 4)

    def test_zero_blend_equivalence_and_outside_rp_invariance(self):
        torch.manual_seed(7)
        x = torch.rand(1, 2, 64, 2048)
        x[:, 0] = 20.0
        # Uniform 3m foreground block inside a 20m background creates J=(20-3)/20=0.85 along edges
        x[:, 0, 20:30, 500:520] = 3.0
        mask = torch.ones(1, 64, 2048, dtype=torch.bool)
        mask[:, 0:4, 0:40] = False
        x[:, 0][~mask] = 0.0

        base = salsa_model.SalsaNextLite(upsample="bilinear").eval()
        guided = salsa_model.SalsaNextLite(upsample="range_guided", init_a=0.5).eval()
        missing, unexpected = guided.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(missing, ["alpha_logit"])
        self.assertEqual(unexpected, [])

        conflict = salsa_model.compute_conflict_info(x[:, 0], mask, hc=32, wc=1024, j_thresh=0.20)
        region_r = conflict["region_r"]
        self.assertGreater(int(region_r.sum().item()), 0)

        with torch.no_grad():
            logits_base, _ = base(x)
            logits_zero, _, info_zero = guided.forward_with_info(x, mask=mask, blend_a=0.0)
            self.assertEqual(info_zero["changed_pixels"], 0)
            self.assertLess(float((logits_base - logits_zero).abs().max().item()), 1e-6)

            guided_tiny = salsa_model.SalsaNextLite(upsample="range_guided", init_a=0.5).eval()
            guided_tiny.load_state_dict(base.state_dict(), strict=False)
            guided_tiny.alpha_logit.fill_(-25.0)
            logits_tiny, _ = guided_tiny(x, mask=mask)
            self.assertLess(float((logits_base - logits_tiny).abs().max().item()), 1e-5)

            # Outside R+, predictions must remain unchanged except receptive field of 3x3 d1 conv?
            # Wait: upsampled feature differs only on R+, wait d1 is 3x3 conv -> 1px halo!
            # Wait: check exact d1=3x3 receptive field: pixels at distance >= 2 from R+ are identical,
            # OR in Task C outside-R+ argmax diff check let's test argmax outside R+ vs up_d2 outside R+.
            logits_g, _, info_g = guided.forward_with_info(x, mask=mask, blend_a=1.0)
            self.assertGreater(info_g["active_pixels"], 0)
            # Check far outside (margin >= 2px from R+) is strictly identical
            dilated_r = F.max_pool2d(region_r.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0
            far_outside = ~dilated_r
            far_diff = float((logits_g.permute(0, 2, 3, 1)[far_outside] - logits_base.permute(0, 2, 3, 1)[far_outside]).abs().max().item())
            self.assertLess(far_diff, 1e-6)

    def test_permutation_negative_control_and_backward_grad(self):
        torch.manual_seed(11)
        x = torch.rand(1, 2, 64, 2048)
        x[:, 0] = 25.0
        x[:, 0, 10:24, 100:140:2] = 4.0
        mask = torch.ones(1, 64, 2048, dtype=torch.bool)

        conflict = salsa_model.compute_conflict_info(x[:, 0], mask, hc=32, wc=1024, j_thresh=0.20)
        region_r = conflict["region_r"]

        model = salsa_model.SalsaNextLite(upsample="range_guided", init_a=0.2).eval()
        with torch.no_grad():
            logits_g, _, info_g = model.forward_with_info(x, mask=mask, blend_a=0.5)
            logits_p, _, info_p = model.forward_with_info(x, mask=mask, blend_a=0.5, permute_seed=0)
            self.assertEqual(info_g["region_r_pixels"], info_p["region_r_pixels"])
            self.assertGreater(info_p["changed_pixels"], 0)
            in_diff = float(
                (logits_g.permute(0, 2, 3, 1)[region_r] - logits_p.permute(0, 2, 3, 1)[region_r]).abs().max().item()
            )
            self.assertGreater(in_diff, 1e-4)

        model.train()
        model.zero_grad(set_to_none=True)
        logits, _ = model(x, mask=mask)
        y = torch.ones(1, 64, 2048, dtype=torch.long)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self.assertIsNotNone(model.alpha_logit.grad)
        self.assertTrue(torch.isfinite(model.alpha_logit.grad).all())

    def test_ignore_invariance_and_compare_from_npz(self):
        cm_a = frame_confusions(
            torch.tensor([[[1, 6, 18]]]),
            torch.tensor([[[1, 0, 18]]]),
            torch.tensor([[[True, False, True]]]),
        )
        cm_b = frame_confusions(
            torch.tensor([[[1, 19, 18]]]),
            torch.tensor([[[1, 0, 18]]]),
            torch.tensor([[[True, False, True]]]),
        )
        np.testing.assert_array_equal(cm_a, cm_b)

        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "base.npz"
            p_cand = Path(td) / "cand.npz"
            cm0 = np.zeros((3, 20, 20), dtype=np.int64)
            cm0[:, 1, 1] = 100
            cm0[:, 6, 6] = 50
            cm0[:, 6, 1] = 10
            cm1 = cm0.copy()
            cm1[:, 6, 1] = 0
            cm1[:, 6, 6] = 60
            np.savez_compressed(p_base, confusions=cm0, ids=np.array(["f0", "f1", "f2"]))
            np.savez_compressed(p_cand, confusions=cm1, ids=np.array(["f0", "f1", "f2"]))
            res = compare_from_npz(
                paths_by_model={("SALSA-full", 42): p_base, ("SALSA-guided", 42): p_cand},
                candidate="SALSA-guided",
                baselines=("SALSA-full",),
                seeds=[42],
                weather="dense_fog",
                repeats=200,
            )
            self.assertGreater(res["comparisons"]["SALSA-full"]["delta"], 0.0)
            self.assertIn("ci_95", res["comparisons"]["SALSA-full"])
            self.assertIn("ci_97_5", res["comparisons"]["SALSA-full"])

    def test_end_to_end_synthetic_cpu_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            exp_root = Path(td)
            _make_synthetic_dataset(exp_root, n_frames=2, h=64, w=2048)
            _make_legacy_salsa_run(exp_root, seed=42)

            diag_res = run_diagnose(
                root=exp_root,
                model_name="SALSA-full",
                weather="dense_fog",
                split="val",
                seeds=[42],
                device=torch.device("cpu"),
                source="legacy",
            )
            diag_dir = Path(diag_res["diag_dir"])
            self.assertTrue((diag_dir / "manifest.json").is_file())
            self.assertTrue((diag_dir / "oracle_regions.csv").is_file())
            self.assertTrue((diag_dir / "conflict_bins_s42.csv").is_file())

            int_res = run_intervene(
                root=exp_root,
                model_name="SALSA-full",
                weather="dense_fog",
                split="val",
                seeds=[42],
                device=torch.device("cpu"),
                tau=0.20,
                blend_a=0.50,
                source="legacy",
            )
            self.assertTrue(Path(int_res["csv"]).is_file())
            row0 = int_res["summary"][0]
            self.assertEqual(row0["outside_Rp_changed_guided"], 0)
            self.assertEqual(row0["outside_Rp_changed_permuted"], 0)
            self.assertGreater(row0["permuted_neighbor_positions"], 0)
            self.assertLess(row0["max_a0_diff"], 1e-6)

            pair_out = train_salsa_pair(
                root=exp_root,
                models=("SALSA-full", "SALSA-guided"),
                seed=42,
                device=torch.device("cpu"),
                epochs=1,
                batch=2,
                lr=1e-4,
                weather="dense_fog",
            )
            self.assertTrue(pair_out["SALSA-full"].is_file())
            self.assertTrue(pair_out["SALSA-guided"].is_file())

            for action_args in (
                [
                    "confirm",
                    "--models",
                    "SALSA-full",
                    "SALSA-guided",
                    "--seeds",
                    "42",
                    "--weathers",
                    "dense_fog",
                    "--split",
                    "test",
                    "--repeats",
                    "50",
                    "--batch",
                    "2",
                    "--device",
                    "cpu",
                    "--source",
                    "guided",
                ],
                [
                    "bench",
                    "--models",
                    "SALSA-full",
                    "SALSA-guided",
                    "--seed",
                    "42",
                    "--repeats",
                    "5",
                    "--device",
                    "cpu",
                    "--source",
                    "guided",
                ],
            ):
                proc = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "rv_experiment.py"), "--root", str(exp_root), *action_args],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=f"CLI failed:\n{proc.stdout}\n{proc.stderr}")

            self.assertTrue((exp_root / "05_results" / "salsa_guided" / "latency_dense_fog.json").is_file())
            self.assertTrue((exp_root / "05_results" / "salsa_guided" / "comparison_dense_fog_dense_fog.json").is_file())

            # 5) Verify code/data root separation: legacy_module + check work when EXP_ROOT has no 03_code/
            mod = legacy_module(exp_root)
            self.assertTrue(hasattr(mod, "LiteUNet"))
            check_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "rv_experiment.py"), "check", "--root", str(exp_root), "--weather", "dense_fog"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(check_proc.returncode, 0, msg=f"check failed:\n{check_proc.stdout}\n{check_proc.stderr}")
            self.assertIn("SALSA: missing best.pth for seeds [123, 2024]", check_proc.stdout)

            # 6) Verify data manifest generate/verify + corruption detection + lightweight pack_reports
            manifest_path = Path(td) / "data_checksums.sha256"
            gen = generate_data_manifest(exp_root, manifest_path, include_frames=True, repo_dir=REPO_ROOT)
            self.assertGreaterEqual(gen["count"], 8)
            ver = verify_data_manifest(exp_root, manifest_path)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["matched"], gen["count"])

            split_json = exp_root / "02_processed" / "splits" / "dense_fog_split.json"
            split_json.write_text(split_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
            ver_bad = verify_data_manifest(exp_root, manifest_path)
            self.assertFalse(ver_bad["ok"])
            self.assertEqual(len(ver_bad["mismatched"]), 1)

            fake_repo = Path(td) / "fake_repo"
            fake_repo.mkdir()
            packed = pack_reports(exp_root, repo_dir=fake_repo, tag="unit_test_host")
            report_dir = Path(packed["report_dir"])
            self.assertTrue((report_dir / "ENVIRONMENT.json").is_file())
            self.assertTrue((report_dir / "runs_metadata" / "dense_fog_SALSA-guided_s42" / "manifest.json").is_file())
            self.assertTrue((report_dir / "runs_metadata" / "dense_fog_SALSA-guided_s42" / "history.json").is_file())
            self.assertGreater(packed["file_count"], 0)
            packed_suffixes = {p.suffix.lower() for p in report_dir.rglob("*") if p.is_file()}
            self.assertFalse(packed_suffixes & {".pt", ".pth", ".npz"})

            # 7) Verify YAML config fallback + parent EXP_ROOT auto-detection when cloned inside dataset folder
            yaml_cfg = Path(td) / "yaml_style_config.yaml"
            yaml_cfg.write_text("exp_id: SALSA\nseed: 42\ntrain_weather: dense_fog\nwidth: 20\n", encoding="utf-8")
            parsed_cfg = load_structured_config(yaml_cfg)
            self.assertEqual(parsed_cfg["exp_id"], "SALSA")
            self.assertEqual(int(parsed_cfg["width"]), 20)

            sub_clone = exp_root / "cloned_repo"
            sub_clone.mkdir()
            env_no_root = {k: v for k, v in os.environ.items() if k != "EXP_ROOT"}
            auto_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "rv_experiment.py"), "check", "--weather", "dense_fog"],
                cwd=str(sub_clone),
                env=env_no_root,
                capture_output=True,
                text=True,
            )
            self.assertEqual(auto_proc.returncode, 0, msg=f"auto check failed:\n{auto_proc.stdout}\n{auto_proc.stderr}")
            self.assertIn("[EXP_ROOT] auto-detected parent directory:", auto_proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
