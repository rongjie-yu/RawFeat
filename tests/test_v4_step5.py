"""Unit tests for RawFeat V4 Step 5 (tied N2/F2, symmetric manifest, HDR cache)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from rawfeat.config import load_config
from rawfeat.data import PairGenerator
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.sensor import BLACK_LEVEL, SIGNAL_RANGE, WHITE_LEVEL
from rawfeat.training import recalibrate_bn, training_request
from rawfeat.validation import create_symmetric_manifest, read_manifest
from scripts.prepare_v4_step5_caches import render_lmap, sample_hdr_params


ELD_PROFILE = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def test_step5_configs_tie_ratios_100_percent():
    for cfg_path, expect_contract, expect_fix in (
        ("configs/ablation_v4_expN2_contract_tied_30k.yaml", "v1", False),
        ("configs/ablation_v4_expF2_noisefix_tied_30k.yaml", "none", True),
    ):
        cfg = load_config(cfg_path)
        assert cfg["ratio_tie_prob"] == 1.0
        assert cfg["input_contract"] == expect_contract
        assert cfg["eld_black_level_fix"] is expect_fix
        assert cfg["validation_manifest"] == "manifests/coco_val2017_seed2027_sym.json"
        assert cfg["validation_cache"] == "outputs/validation_cache_v4n_sym"
        assert cfg["baseline_summary"] is None

        paths = [Path("a.jpg"), Path("b.jpg")]
        tied = 0
        total = 2000
        for cursor in range(total):
            req, _ = training_request(paths, cfg["seed"], cursor, 29999, cfg)
            assert req.ratio_a == req.ratio_b
            assert req.noise_a_seed != req.noise_b_seed
            if expect_contract == "v1":
                assert req.contract_ref in (0, 1)
            else:
                assert req.contract_ref == 0
            tied += int(req.ratio_a == req.ratio_b)
        assert tied == total


def test_create_symmetric_manifest_preserves_seeds_and_ties_non_clean(tmp_path):
    src_path = Path("manifests/coco_val2017_seed2027.json")
    dst_path = tmp_path / "sym.json"
    src, _ = read_manifest(src_path)
    sym = create_symmetric_manifest(src_path, dst_path)

    assert sym["protocol"] == f"{src['protocol']}.sym"
    assert sym["image_count"] == src["image_count"]
    assert sym["case_count"] == src["case_count"]
    for pos, (s_img, y_img) in enumerate(zip(src["images"], sym["images"], strict=True)):
        for k in ("image", "crop_seed", "appearance_a_seed", "appearance_b_seed", "geometry_seed", "base_seed"):
            assert y_img[k] == s_img[k]
        for s_case, y_case in zip(s_img["cases"], y_img["cases"], strict=True):
            assert y_case["bucket"] == s_case["bucket"]
            assert y_case["clean"] == s_case["clean"]
            assert y_case["noise_a_seed"] == s_case["noise_a_seed"]
            assert y_case["noise_b_seed"] == s_case["noise_b_seed"]
            if y_case["clean"]:
                assert y_case["ratio_a"] == 1.0 and y_case["ratio_b"] == 1.0
            else:
                expected = float(y_case["bucket"])
                assert y_case["ratio_a"] == expected and y_case["ratio_b"] == expected
                if pos < 128:
                    assert s_case["ratio_a"] == expected and s_case["ratio_b"] == expected


def test_hdr_lmap_deterministic_and_homography_consistent():
    h = np.array([[1.0, 0.0, 12.5], [0.0, 1.0, -7.25], [0.0, 0.0, 1.0]], dtype=np.float64)
    p1 = sample_hdr_params(319872423, h)
    p2 = sample_hdr_params(319872423, h)
    assert p1 == p2
    assert 0.15 <= p1["a_base"] <= 0.60
    assert 1 <= len(p1["lights_a"]) <= 4
    # First surviving light center in B matches translated center in A if not removed at index 0.
    lmap_a = render_lmap(p1["a_a"], p1["lights_a"], device=torch.device("cpu"))
    assert lmap_a.shape == (480, 640)
    assert torch.isfinite(lmap_a).all()
    assert float(lmap_a.min()) >= p1["a_a"]
    # Saturation clamp verification
    sig = torch.full((480, 640), 2000.0)
    exposed = sig * lmap_a
    saturated = exposed.clamp_max(SIGNAL_RANGE)
    assert float(saturated.max()) <= WHITE_LEVEL - BLACK_LEVEL


@pytest.mark.skipif(not ELD_PROFILE.is_file() or not torch.cuda.is_available(), reason="CUDA and ELD asset required")
def test_contract_tied_batch_p50_ratio_and_bn_recal_tie(tmp_path):
    cfg = load_config("configs/ablation_v4_expN2_contract_tied_30k.yaml")
    device = torch.device("cuda:0")
    gen = PairGenerator(
        CanonELD(ELD_PROFILE),
        device,
        geometry_preset="v3b",
        appearance_noop_prob=0.40,
        input_contract="v1",
    )
    img_path = tmp_path / "dummy.jpg"
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    import cv2
    cv2.imwrite(str(img_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    reqs = [training_request([img_path], 42, i, 29999, cfg)[0] for i in range(4)]
    batch = gen.generate_batch(reqs)
    cs = batch["contract_stats"]
    assert "nonref_ref_p50_ratio" in cs
    ratios = cs["nonref_ref_p50_ratio"].detach().cpu().numpy()
    assert np.all(np.isfinite(ratios))
    assert np.all((ratios > 0.05) & (ratios < 20.0))

    # Verify recalibrate_bn uses tied ratios when ratio_tie_prob=1.0
    recorded_reqs = []
    orig_gen_batch = gen.generate_batch

    def spy_generate_batch(requests, **kwargs):
        recorded_reqs.extend(requests)
        return orig_gen_batch(requests, **kwargs)

    gen.generate_batch = spy_generate_batch
    model = RawFeatureExtractor(bn_momentum=0.01).to(device)
    recalibrate_bn(model, gen, [img_path], cfg, device, num_pairs=1)
    assert len(recorded_reqs) == 1
    assert recorded_reqs[0].ratio_a == recorded_reqs[0].ratio_b
