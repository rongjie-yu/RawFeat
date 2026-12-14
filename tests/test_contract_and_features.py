"""Tests for Contract V1, feature extraction/NMS/subpixel, and homography/bootstrap metrics."""

from __future__ import annotations

import math

import numpy as np
import torch

from rawfeat.contract import (
    CANON_WB_G_NORM,
    apply_contract,
    apply_soft_knee,
    contract_from_bayer,
    contract_v1_json_spec,
    estimate_gain,
)
from rawfeat.features import extract_features, sample_descriptors, score_map
from rawfeat.metrics import mutual_nearest, pair_metrics, paired_bootstrap
from rawfeat.sensor import BLACK_LEVEL, WHITE_LEVEL


def test_contract_v1_gain_soft_knee_and_spec() -> None:
    spec = contract_v1_json_spec()
    assert spec["name"] == "rawfeat.contract.v1"
    assert spec["constants"]["knee"] == 0.35

    # Uniform clean planes at 0.01 with unit WB -> g_sig = 0.08 / 0.01 = 8.0
    clean = torch.full((4, 64, 64), 0.01, dtype=torch.float32)
    info = estimate_gain(clean, (1.0, 1.0, 1.0, 1.0))
    assert math.isclose(float(info["g0"].item()), 8.0, rel_tol=1e-4)

    # Soft-knee: negatives preserved, below knee strictly linear, above knee compressed < 1.0
    u = torch.zeros((1, 4, 1, 3), dtype=torch.float32)
    u[:, :, 0, 0] = -0.05
    u[:, :, 0, 1] = 0.20
    u[:, :, 0, 2] = 2.00
    out, mask = apply_soft_knee(u, knee=0.35)
    assert math.isclose(float(out[0, 0, 0, 0]), -0.05, abs_tol=1e-6)
    assert math.isclose(float(out[0, 0, 0, 1]), 0.20, abs_tol=1e-6)
    expected_hi = 0.35 + 0.65 * 1.65 / (1.65 + 0.65)
    assert math.isclose(float(out[0, 0, 0, 2]), expected_hi, abs_tol=1e-5)
    assert bool(mask[0, 0, 2]) and not bool(mask[0, 0, 1])

    # Bayer end-to-end with ref locking
    bayer = torch.full((2, 64, 64), BLACK_LEVEL + 500.0, dtype=torch.float32)
    packed, ginfo = contract_from_bayer(bayer, ref_bayer_dn=bayer[0:1], white_balance=CANON_WB_G_NORM)
    assert packed.shape == (2, 4, 32, 32)
    assert float(ginfo["g0"].item()) >= 0.25


def test_features_nms_plateau_and_subpixel() -> None:
    logits = torch.full((1, 65, 8, 8), -10.0)
    logits[:, 64] = 0.0
    # Create a tie plateau inside a valid cell
    logits[0, 0, 3, 3] = 5.0
    logits[0, 1, 3, 3] = 5.0
    desc = torch.nn.functional.normalize(torch.randn(1, 128, 8, 8), dim=1)

    sm = score_map(logits)
    assert sm.shape == (1, 64, 64)
    feats = extract_features(logits, desc, threshold=0.01, nms_radius=4, border=8)
    assert len(feats[0]["points"]) == 1  # adjacent plateau pixel suppressed by NMS
    assert feats[0]["descriptors"].shape == (1, 128)

    # Subpixel refinement produces finite coordinates within 0.5 px of integer peak
    feats_sub = extract_features(logits, desc, threshold=0.01, nms_radius=4, border=8, subpixel="quadratic_prob")
    assert torch.isfinite(feats_sub[0]["points"]).all()
    assert float((feats_sub[0]["points"] - feats[0]["points"]).abs().max()) <= 0.5 + 1e-5

    # Empty descriptor sampling
    empty = sample_descriptors(desc[0], torch.empty((0, 2)), 64, 64)
    assert empty.shape == (0, 128)


def test_mutual_nearest_pair_metrics_and_bootstrap() -> None:
    rng = np.random.default_rng(1)
    pts_a = rng.uniform(20, 400, size=(40, 2)).astype(np.float32)
    h_gt = np.array([[1.0, 0.02, 5.0], [-0.01, 1.0, -3.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_b = (pts_a @ h_gt[:2, :2].T + h_gt[:2, 2]).astype(np.float32)
    desc = rng.standard_normal((40, 128)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)

    ia, ib = mutual_nearest(desc, desc, lowe_ratio=0.9)
    assert len(ia) == 40 and np.array_equal(ia, ib)

    valid = np.ones((480, 640), dtype=bool)
    m = pair_metrics({"points": pts_a, "descriptors": desc}, {"points": pts_b, "descriptors": desc}, h_gt, valid, valid, lowe_ratio=0.9)
    assert m["h_auc_5"] > 0.99 and m["repeatability"] > 0.99 and m["match_precision"] == 1.0

    boot = paired_bootstrap(np.array([0.8, 0.9, 0.85, 0.88]), np.array([0.7, 0.8, 0.75, 0.78]), repeats=500, seed=42)
    assert math.isclose(boot["delta"], 0.1, abs_tol=1e-6)
    assert boot["ci95"][0] > 0.0


def test_ckdtree_repeatability_matches_bruteforce() -> None:
    from rawfeat.metrics import _visible, warp_points

    rng = np.random.default_rng(9)
    pts_a = rng.uniform(16, 460, size=(300, 2)).astype(np.float32)
    h_gt = np.array([[0.95, 0.05, 12.0], [-0.04, 0.97, 8.0], [1e-4, -5e-5, 1.0]], dtype=np.float64)
    pts_b = warp_points(pts_a, h_gt) + rng.normal(0.0, 1.5, size=(300, 2)).astype(np.float32)
    desc = rng.standard_normal((300, 128)).astype(np.float32)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True)
    valid = np.ones((480, 640), dtype=bool)
    valid[:8, :] = valid[-8:, :] = valid[:, :8] = valid[:, -8:] = False

    m = pair_metrics({"points": pts_a, "descriptors": desc}, {"points": pts_b, "descriptors": desc}, h_gt, valid, valid)

    a_warp = warp_points(pts_a, h_gt)
    b_warp = warp_points(pts_b, np.linalg.inv(h_gt))
    vis_a = _visible(a_warp, valid) & _visible(pts_a, valid)
    vis_b = _visible(b_warp, valid) & _visible(pts_b, valid)
    na = np.linalg.norm(a_warp[vis_a, None] - pts_b[None], axis=2).min(axis=1)
    nb = np.linalg.norm(b_warp[vis_b, None] - pts_a[None], axis=2).min(axis=1)
    rep_ref = 0.5 * (float((na <= 3.0).mean()) + float((nb <= 3.0).mean()))
    loc_ref = float(np.concatenate((na[na <= 3.0], nb[nb <= 3.0])).mean())
    assert abs(m["repeatability"] - rep_ref) <= 1e-5
    assert abs(m["localization_error"] - loc_ref) <= 1e-5

    # Exact FP32 threshold boundary parity: (16, 16) vs (19, 16.0005) has FP32 norm == 3.0 (FP64 > 3.0)
    bnd_a = np.array([[16.0, 16.0]], dtype=np.float32)
    bnd_b = np.array([[19.0, 16.0005]], dtype=np.float32)
    bnd_desc = np.ones((1, 128), dtype=np.float32) / math.sqrt(128.0)
    m_bnd = pair_metrics(
        {"points": bnd_a, "descriptors": bnd_desc},
        {"points": bnd_b, "descriptors": bnd_desc},
        np.eye(3, dtype=np.float64),
        valid,
        valid,
        reprojection_threshold=3.0,
    )
    assert float(np.linalg.norm(bnd_a - bnd_b, axis=1)[0]) <= 3.0
    assert m_bnd["repeatability"] == 1.0

    # FP32 vs FP64 near-tie ordering parity (nearest in FP64 differs from FP32)
    tie_a = np.array([[16.0, 16.0]], dtype=np.float32)
    tie_b = np.array([[13.005122, 16.175234], [18.911034, 15.274821]], dtype=np.float32)
    tie_da = np.ones((1, 128), dtype=np.float32) / math.sqrt(128.0)
    tie_db = np.ones((2, 128), dtype=np.float32) / math.sqrt(128.0)
    m_tie = pair_metrics(
        {"points": tie_a, "descriptors": tie_da},
        {"points": tie_b, "descriptors": tie_db},
        np.eye(3, dtype=np.float64),
        valid,
        valid,
        reprojection_threshold=3.0,
    )
    assert m_tie["repeatability"] == 0.75
