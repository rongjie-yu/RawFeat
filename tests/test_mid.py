"""Unit tests for rawfeat.eval_mid (MID full-resolution evaluation reusing Contract V1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rawfeat.eval_mid import (
    CANON_14BIT_LUM_FLOOR,
    HdrSlamNormParams,
    compute_hdr_slam_gain,
    load_mid_raw_planes,
    mutual_cosine_matches,
    pack_planes_with_gain,
    parse_mid_intrinsics,
    rotation_error_deg,
    summarize_mid_results,
    translation_error_deg,
)


def test_parse_mid_intrinsics(tmp_path: Path) -> None:
    path = tmp_path / "Intrinsic"
    path.write_text(
        "The original image size is (6744,4502)\n"
        "focallength_x = 4.504986436499113e+03\n"
        "focallength_y = 4.513311442889859e+03\n"
        "x0 = 3.363322177533149e+03\n"
        "y0 = 2.291824660547715e+03\n"
        "distCoeffs = (-0.117918271740560, 0.075246403574314, 0, 0)\n",
        encoding="utf-8",
    )
    intr = parse_mid_intrinsics(path)
    assert (intr.width, intr.height) == (6744, 4502)
    assert math.isclose(intr.fx, 4504.986436499113)
    assert math.isclose(intr.cy, 2291.824660547715)
    assert intr.K.shape == (3, 3) and intr.dist.shape == (4,)


def test_mutual_cosine_matches_bidirectional_ratio() -> None:
    rng = np.random.default_rng(0)
    d1 = rng.standard_normal((10, 128)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    d2 = d1 + 0.05 * rng.standard_normal(d1.shape).astype(np.float32)
    d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
    d1[2] = d1[1] + 0.01 * rng.standard_normal(128).astype(np.float32)
    d1[2] /= np.linalg.norm(d1[2])

    strict = mutual_cosine_matches(d1, d2, min_cosine=0.0, ratio=0.9)
    matched = {int(i): int(j) for i, j in strict}
    assert matched[0] == 0 and 1 not in matched
    no_ratio = mutual_cosine_matches(d1, d2, min_cosine=0.0, ratio=1.0)
    assert len(no_ratio) >= len(strict)


def test_pose_errors_and_summary() -> None:
    theta = math.radians(10.0)
    R_z = np.array([[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    assert math.isclose(rotation_error_deg(np.eye(3), R_z), 10.0, abs_tol=1e-6)
    assert math.isclose(translation_error_deg(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])), 90.0, abs_tol=1e-6)

    fake_scenes = [
        {
            "name": "Indoor/pair1",
            "split": "Indoor",
            "ref_pair": {"pose_err_deg": 1.0},
            "pairs": [
                {"iso": 100, "shutter": 0.1, "kpts1": 1000, "kpts2": 1000, "num_matches": 100, "num_inliers": 50, "pose_err_deg": 2.0},
                {"iso": 200, "shutter": 0.1, "kpts1": 1000, "kpts2": 1000, "num_matches": 100, "num_inliers": 10, "pose_err_deg": 12.0},
            ],
        }
    ]
    summary = summarize_mid_results(fake_scenes)
    assert math.isclose(summary["splits"]["Indoor"]["n_tau"]["5"], 0.5)
    assert math.isclose(summary["splits"]["Indoor"]["n_tau"]["20"], 1.0)
    assert summary["splits"]["Outdoor"]["num_scenes"] == 0


def test_hdr_slam_gain_soft_knee_and_default_lum_floor() -> None:
    assert math.isclose(HdrSlamNormParams().lum_floor, CANON_14BIT_LUM_FLOOR, rel_tol=1e-12)
    rng = np.random.default_rng(42)
    params = HdrSlamNormParams(target_log_avg=0.08, sigma_max=0.012, soft_knee=0.35, lum_floor=2.5e-4)
    clean_planes = np.full((4, 64, 64), 0.01, dtype=np.float32)
    g_clean = compute_hdr_slam_gain(clean_planes, white_balance=(1.0, 1.0, 1.0, 1.0), params=params)
    assert math.isclose(g_clean, 8.0, rel_tol=1e-4)

    noisy_planes = (0.002 + rng.normal(0.0, 0.004, size=(4, 128, 128))).astype(np.float32)
    g_noisy = compute_hdr_slam_gain(noisy_planes, white_balance=(1.0, 1.0, 1.0, 1.0), params=params)
    assert 1.5 < g_noisy < 6.0

    test_planes = np.zeros((4, 1, 3), dtype=np.float32)
    test_planes[:, 0, 0] = -0.05
    test_planes[:, 0, 1] = 0.20
    test_planes[:, 0, 2] = 2.00
    packed = pack_planes_with_gain(test_planes, gain=1.0, white_balance=(1.0, 1.0, 1.0, 1.0), soft_knee=0.35)[0].numpy()
    assert math.isclose(float(packed[0, 0, 0]), -0.05, abs_tol=1e-6)
    assert math.isclose(float(packed[0, 0, 1]), 0.20, abs_tol=1e-6)
    expected_hi = 0.35 + 0.65 * 1.65 / (1.65 + 0.65)
    assert math.isclose(float(packed[0, 0, 2]), expected_hi, abs_tol=1e-5)

    # physical_ratio mode (soft_knee=1.0) must be strictly linear without clamping highlights
    linear = pack_planes_with_gain(test_planes, gain=1.0, white_balance=(1.0, 1.0, 1.0, 1.0), soft_knee=1.0)[0].numpy()
    assert math.isclose(float(linear[0, 0, 2]), 2.00, abs_tol=1e-6)


def test_load_mid_raw_planes_reads_metadata_black_level(monkeypatch) -> None:
    import rawpy

    class _FakeRaw:
        def __init__(self) -> None:
            self.raw_image_visible = np.full((16, 16), 611, dtype=np.uint16)
            self.black_level_per_channel = [511, 511, 511, 511]
            self.white_level = 16383
            self.raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.int64)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(rawpy, "imread", lambda _path: _FakeRaw())
    planes = load_mid_raw_planes("dummy_iso100.cr2")
    assert planes.shape == (4, 8, 8)
    assert np.allclose(planes, 100.0 / (16383.0 - 511.0), atol=1e-6)


def test_eval_mid_loads_deployed_gray_free_model(tmp_path: Path, monkeypatch) -> None:
    import inspect
    import rawfeat.eval_mid as eval_mid
    from rawfeat.export import deployment_structure
    from rawfeat.model import RawFeatureExtractor

    # Verify run_mid_eval passes deploy=True to load_model so 30 MP CR2 avoids training-head OOM
    assert "load_model(checkpoint, target_device, deploy=True)" in inspect.getsource(eval_mid.run_mid_eval)

    # Also verify load_model(..., deploy=True) fuses an unfused training checkpoint cleanly
    src = RawFeatureExtractor(auxiliary=True, deploy=False, s2_skip_mode="dual").eval()
    ckpt_path = tmp_path / "train_ckpt.pt"
    import torch

    torch.save({"student": src.state_dict(), "config": {"s2_skip_mode": "dual"}}, ckpt_path)
    loaded = eval_mid.load_model(ckpt_path, "cpu", deploy=True)
    struct = deployment_structure(loaded)
    assert struct["is_deployed"] is True
    assert struct["gray_modules"] == []
    assert struct["residual_bn_count"] == 0
