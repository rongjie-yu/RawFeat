"""Tests for Canon 5D4 sensor Unprocessing, ELD noise, V4 PairGenerator, and correspondences."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from rawfeat.correspondences import sample_correspondences
from rawfeat.data import HEIGHT, WIDTH, PairGenerator, PairRequest, geometry_matrix_with_masks_cpu
from rawfeat.noise import CanonELD
from rawfeat.sensor import (
    BLACK_LEVEL,
    CANON_BLUE_GAIN,
    CANON_RED_GAIN,
    WHITE_BALANCE,
    WHITE_LEVEL,
    anchored_white_balance,
    clean_gray,
    pack_student,
    sample_bayer,
    unprocess_to_sensor_rgb,
)


ELD_CAL = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def test_sensor_unprocess_bayer_and_wb() -> None:
    wb = anchored_white_balance(CANON_RED_GAIN, CANON_BLUE_GAIN)
    assert np.allclose(wb, WHITE_BALANCE, atol=1e-7)

    srgb = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=1.0)
    assert sensor.shape == (2, 3, 64, 64)
    assert float(sensor.min()) >= BLACK_LEVEL - 1e-4
    assert float(sensor.max()) <= WHITE_LEVEL + 1e-4

    bayer = sample_bayer(sensor)
    assert bayer.shape == (2, 64, 64)
    packed = pack_student(bayer)
    assert packed.shape == (2, 4, 32, 32)
    gray = clean_gray(sensor)
    assert gray.shape == (2, 1, 64, 64)
    assert float(gray.min()) >= 0.0 and float(gray.max()) <= 1.0 + 1e-5


@pytest.mark.skipif(not ELD_CAL.is_file(), reason="ELD calibration file missing")
def test_eld_determinism_and_rescale_modes() -> None:
    eld = CanonELD(ELD_CAL)
    clean = torch.full((64, 64), BLACK_LEVEL + 1000.0, dtype=torch.float32)
    a1 = eld.apply(clean, ratio=16.0, seed=123, black_level=BLACK_LEVEL, rescale=True)
    a2 = eld.apply(clean, ratio=16.0, seed=123, black_level=BLACK_LEVEL, rescale=True)
    torch.testing.assert_close(a1, a2, atol=0, rtol=0)
    # Rescaled mean should remain centered near clean signal (~BLACK_LEVEL + 1000)
    assert abs(float(a1.mean()) - (BLACK_LEVEL + 1000.0)) < 200.0

    dark = eld.apply(clean, ratio=16.0, seed=123, black_level=BLACK_LEVEL, rescale=False)
    # Un-rescaled dark-raw mean should be centered near BLACK_LEVEL + 1000/16
    assert abs(float(dark.mean()) - (BLACK_LEVEL + 1000.0 / 16.0)) < 30.0

    # Batched ELD determinism & distribution parity
    clean_b = clean.unsqueeze(0).repeat(4, 1, 1)
    b1 = eld.apply_batch(clean_b, [1.0, 4.0, 16.0, 64.0], [101, 102, 103, 104], black_level=BLACK_LEVEL, rescale=True)
    b2 = eld.apply_batch(clean_b, [1.0, 4.0, 16.0, 64.0], [101, 102, 103, 104], black_level=BLACK_LEVEL, rescale=True)
    torch.testing.assert_close(b1, b2, atol=0, rtol=0)
    assert abs(float(b1[2].mean()) - (BLACK_LEVEL + 1000.0)) < 200.0


def test_geometry_matrix_with_masks_cpu() -> None:
    from rawfeat.data import _geometry_matrix_with_masks

    for seed in (19, 42):
        h, vp, vc = geometry_matrix_with_masks_cpu(seed)
        h_ref, vp_ref, vc_ref = _geometry_matrix_with_masks(seed, torch.device("cpu"))
        assert h.shape == (3, 3) and h.dtype == np.float32
        assert vp.shape == (2, 1, HEIGHT, WIDTH) and vp.dtype == bool
        assert vc.shape == (2, HEIGHT // 8, WIDTH // 8) and vc.dtype == bool
        assert float(vp[1].mean()) >= 0.35
        assert np.array_equal(h, h_ref.numpy())
        assert int((vp != vp_ref.numpy()).sum()) == 0
        assert int((vc != vc_ref.numpy()).sum()) == 0


def test_sample_correspondences_spacing_and_mix() -> None:
    rng = np.random.default_rng(0)
    valid = np.ones((128, 128), dtype=bool)
    valid[:8, :] = valid[-8:, :] = valid[:, :8] = valid[:, -8:] = False
    teacher_a = np.column_stack((rng.uniform(16, 112, 200), rng.uniform(16, 112, 200))).astype(np.float32)
    teacher_b = np.column_stack((rng.uniform(16, 112, 200), rng.uniform(16, 112, 200))).astype(np.float32)
    pts_a, pts_b, counts = sample_correspondences(
        teacher_a, teacher_b, np.eye(3, dtype=np.float64), valid, valid, rng, max_points=64, min_spacing=8.0
    )
    assert len(pts_a) == len(pts_b) > 0
    assert counts["uniform"] > 0
    if len(pts_a) > 1:
        dists = np.linalg.norm(pts_a[:, None, :] - pts_a[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        assert float(dists.min()) >= 8.0 - 1e-4


@pytest.mark.skipif(not (torch.cuda.is_available() and ELD_CAL.is_file()), reason="CUDA + ELD required")
def test_pair_generator_v4_batch_cuda(tmp_path: Path) -> None:
    img_path = tmp_path / "dummy.jpg"
    rng = np.random.default_rng(42)
    cv2.imwrite(str(img_path), rng.integers(20, 230, size=(HEIGHT, WIDTH, 3), dtype=np.uint8))

    device = torch.device("cuda:0")
    gen = PairGenerator(
        CanonELD(ELD_CAL),
        device,
        appearance_noop_prob=0.40,
        hdr_prob=1.0,
        hdr_glare_cap=2.5,
        student_soft_knee=0.35,
        wb_random_prob=1.0,
    )
    reqs = [
        PairRequest(str(img_path), 10 + i, 20 + i, 30 + i, 40 + i, 50 + i, 60 + i, 16.0, 16.0, rgb_gain=1.2, rgb_gain_b=1.4)
        for i in range(2)
    ]
    batch = gen.generate_batch(reqs)
    assert batch["packed"].shape == (4, 4, HEIGHT // 2, WIDTH // 2)
    assert batch["clean_gray"].shape == (4, 1, HEIGHT, WIDTH)
    assert batch["valid_cells"].shape == (4, HEIGHT // 8, WIDTH // 8)
    assert batch["valid_pixels"].shape == (4, 1, HEIGHT, WIDTH)
    assert "valid_pixels_corr" in batch and "valid_pixels_gray" in batch
    assert float(batch["packed"].max()) <= 1.0 + 1e-5
    assert torch.isfinite(batch["packed"]).all()
