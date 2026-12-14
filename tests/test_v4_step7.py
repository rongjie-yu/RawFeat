"""Unit and backward-compatibility tests for RawFeat V4 Step 7 (Lowe's ratio, hdr_glare_cap, V4-RC & formal_v4)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from rawfeat.checkpoint import (
    build_checkpoint,
    core_training_contract,
    load_checkpoint,
    save_checkpoint,
)
from rawfeat.config import load_config
from rawfeat.contract import contract_v1_json_spec
from rawfeat.data import PairGenerator, PairRequest
from rawfeat.metrics import mutual_nearest, pair_metrics
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.sensor import BLACK_LEVEL
from rawfeat.training import formal_preflight, make_optimizer, training_request
from rawfeat.validation import evaluate


ELD_PROFILE = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def _write_dummy_image(path: Path, seed: int = 19) -> Path:
    rng = np.random.default_rng(seed)
    base = rng.integers(140, 230, size=(60, 80, 3), dtype=np.uint8)
    arr = cv2.resize(base, (640, 480), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return path


def _unit_vec(v: list[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_mutual_nearest_and_pair_metrics_lowe_ratio():
    # 1. Backward compatibility when lowe_ratio=None
    rng = np.random.default_rng(2027)
    da = rng.standard_normal((32, 16)).astype(np.float32)
    da /= np.linalg.norm(da, axis=1, keepdims=True)
    db = rng.standard_normal((28, 16)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)

    ia_default, ib_default = mutual_nearest(da, db)
    ia_none, ib_none = mutual_nearest(da, db, lowe_ratio=None)
    assert np.array_equal(ia_default, ia_none)
    assert np.array_equal(ib_default, ib_none)

    # Reference pure MNN check
    sim = da @ db.T
    ref_a2b = sim.argmax(axis=1)
    ref_b2a = sim.argmax(axis=0)
    ref_idx = np.arange(len(da))
    ref_keep = ref_b2a[ref_a2b] == ref_idx
    assert np.array_equal(ia_none, ref_idx[ref_keep])
    assert np.array_equal(ib_none, ref_a2b[ref_keep])

    # 2. Boundary cases: empty or len(descriptor_b) < 2
    empty_a, empty_b = mutual_nearest(np.empty((0, 4), np.float32), db, lowe_ratio=0.9)
    assert len(empty_a) == 0 and len(empty_b) == 0
    one_a, one_b = mutual_nearest(da[:3], db[:1], lowe_ratio=0.9)
    assert len(one_a) == 0 and len(one_b) == 0
    # Whereas with lowe_ratio=None, len(b) == 1 still finds 1 MNN match
    one_a_none, one_b_none = mutual_nearest(da[:3], db[:1], lowe_ratio=None)
    assert len(one_a_none) == 1 and len(one_b_none) == 1

    # Invalid lowe_ratio values
    for bad in (0.0, -0.5, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="lowe_ratio"):
            mutual_nearest(da, db, lowe_ratio=bad)

    # 3. Exact filtering behavior with clear match, ambiguous match, and exact duplicate
    # Use 6D orthogonal subspaces so cross-terms are zero
    # Pair 0 (clear): a0 = e0, b0 = cos(0.1)e0 + sin(0.1)e1 (d1 ≈ 0.1), second nearest is orthogonal (d2 = sqrt(2))
    # Pair 1 (ambiguous): a1 = e2, b1 = cos(0.60)e2 + sin(0.60)e3 (d1 ≈ 0.591), b2 = cos(0.63)e2 - sin(0.63)e3 (d2 ≈ 0.620)
    #   d1/d2 ≈ 0.953 > 0.9 -> rejected at 0.9, kept at None
    # Pair 2 (exact duplicate): a2 = e4, b3 = e4, b4 = e4 -> d1 = d2 = 0 -> 0 < r^2 * 0 is False -> rejected!
    a0 = _unit_vec([1, 0, 0, 0, 0, 0])
    a1 = _unit_vec([0, 0, 1, 0, 0, 0])
    a2 = _unit_vec([0, 0, 0, 0, 1, 0])
    b0 = _unit_vec([np.cos(0.1), np.sin(0.1), 0, 0, 0, 0])
    b1 = _unit_vec([0, 0, np.cos(0.60), np.sin(0.60), 0, 0])
    b2 = _unit_vec([0, 0, np.cos(0.63), -np.sin(0.63), 0, 0])
    b3 = _unit_vec([0, 0, 0, 0, 1, 0])
    b4 = _unit_vec([0, 0, 0, 0, 1, 0])
    desc_a = np.stack([a0, a1, a2])
    desc_b = np.stack([b0, b1, b2, b3, b4])

    ia_mnn, ib_mnn = mutual_nearest(desc_a, desc_b, lowe_ratio=None)
    assert list(zip(ia_mnn.tolist(), ib_mnn.tolist())) == [(0, 0), (1, 1), (2, 3)]

    ia_r9, ib_r9 = mutual_nearest(desc_a, desc_b, lowe_ratio=0.9)
    assert list(zip(ia_r9.tolist(), ib_r9.tolist())) == [(0, 0)]

    # 4. pair_metrics passthrough
    pts_a = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=np.float32)
    pts_b = np.array([[10.0, 10.0], [50.0, 50.0], [60.0, 60.0], [30.0, 30.0], [35.0, 35.0]], dtype=np.float32)
    feat_a = {"points": pts_a, "descriptors": desc_a}
    feat_b = {"points": pts_b, "descriptors": desc_b}
    valid = np.ones((80, 80), dtype=bool)
    m_none = pair_metrics(feat_a, feat_b, np.eye(3), valid, valid)
    m_ratio = pair_metrics(feat_a, feat_b, np.eye(3), valid, valid, lowe_ratio=0.9)
    assert m_none["matches"] == 3
    assert m_ratio["matches"] == 1
    assert m_ratio["correct_matches"] == 1
    assert m_ratio["match_precision"] == 1.0


def test_validation_evaluate_lowe_ratio_passthrough_and_summary(tmp_path):
    manifest = {
        "protocol": "rawfeat.coco.unprocessing.v1.sym",
        "seed": 2027,
        "image_count": 1,
        "case_count": 6,
        "images": [{
            "image": "dummy.jpg",
            "crop_seed": 1,
            "appearance_a_seed": 2,
            "appearance_b_seed": 3,
            "geometry_seed": 4,
            "base_seed": 5,
            "cases": [
                {
                    "bucket": b,
                    "ratio_a": 1.0 if b == "clean" else float(b),
                    "ratio_b": 1.0 if b == "clean" else float(b),
                    "noise_a_seed": 10 + i,
                    "noise_b_seed": 20 + i,
                    "clean": b == "clean",
                }
                for i, b in enumerate(("clean", "1", "4", "16", "64", "100"))
            ],
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    noisy_bayer = torch.full((2, 480, 640), BLACK_LEVEL + 500.0, dtype=torch.float32)
    valid_pixels = torch.ones((2, 1, 480, 640), dtype=torch.bool)
    homography = torch.eye(3, dtype=torch.float32)
    srgb_gray = torch.zeros((2, 1, 480, 640), dtype=torch.float32)
    for b in ("clean", "1", "4", "16", "64", "100"):
        torch.save({
            "noisy_bayer_dn": noisy_bayer,
            "valid_pixels": valid_pixels,
            "homography": homography,
            "srgb_gray": srgb_gray,
        }, cache_dir / f"000_{b}.pt")

    class ConstantFeatureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, packed):
            n, _, h, w = packed.shape
            logits = torch.full((n, 65, h // 4, w // 4), -10.0, dtype=packed.dtype, device=packed.device)
            logits[:, 64] = 0.0
            # Place 3 keypoints with score ~0.002 (between 0.0005 and 0.005)
            # softmax(logit_c) / (exp(logit_c) + 1) ~ 0.002 => logit_c = log(0.002/0.998) ~ -6.21
            for cy, cx in ((5, 5), (15, 15), (25, 25)):
                logits[:, 0, cy, cx] = -6.0  # score ~0.00247
            # Give identical descriptors at (15,15) and (25,25) so Lowe's ratio drops them, unique at (5,5)
            desc = torch.zeros((n, 128, h // 4, w // 4), dtype=packed.dtype, device=packed.device)
            desc[:, 0, :, :] = 1.0
            desc[:, 0, 5, 5] = 0.0
            desc[:, 1, 5, 5] = 1.0
            return {"logits": logits, "descriptors": desc}

    model = ConstantFeatureModel().eval()
    # Default threshold=0.005 detects 0 points
    sum_default = evaluate(
        manifest_path, cache_dir, tmp_path / "out_default",
        model=model, input_contract="v1", save_predictions=False, metric_workers=1,
    )
    assert "lowe_ratio" not in sum_default
    assert "threshold" not in sum_default
    assert sum_default["buckets"]["clean"]["detected_a"] == 0.0

    # Deploy threshold=0.0005 + lowe_ratio=0.9 detects 3 points, keeps only the unique match at (5,5)
    sum_deploy = evaluate(
        manifest_path, cache_dir, tmp_path / "out_deploy",
        model=model, input_contract="v1", threshold=0.0005, lowe_ratio=0.9,
        save_predictions=True, metric_workers=1,
    )
    assert sum_deploy["lowe_ratio"] == 0.9
    assert sum_deploy["threshold"] == 0.0005
    assert sum_deploy["buckets"]["clean"]["detected_a"] == 3.0
    assert sum_deploy["buckets"]["clean"]["matches"] == 1.0
    pred = np.load(tmp_path / "out_deploy" / "predictions" / "000_clean.npz")
    assert len(pred["match_indices_a"]) == 1 and len(pred["match_indices_b"]) == 1


@pytest.mark.skipif(not ELD_PROFILE.is_file() or not torch.cuda.is_available(), reason="CUDA and ELD asset required")
def test_hdr_glare_cap_bitwise_and_masking(tmp_path):
    device = torch.device("cuda:0")
    eld = CanonELD(ELD_PROFILE)
    img_path = _write_dummy_image(tmp_path / "dummy.jpg")
    # Invalid combinations rejected
    with pytest.raises(ValueError, match="hdr_glare_cap"):
        PairGenerator(eld, device, eld_black_level_fix=True, hdr_prob=0.5, student_soft_knee=0.35, hdr_glare_cap=-1.0)
    with pytest.raises(ValueError, match="hdr_glare_cap"):
        PairGenerator(eld, device, eld_black_level_fix=True, hdr_prob=0.0, student_soft_knee=0.35, hdr_glare_cap=2.5)
    with pytest.raises(ValueError, match="hdr_glare_cap"):
        PairGenerator(eld, device, eld_black_level_fix=True, hdr_prob=0.5, student_soft_knee=1.0, hdr_glare_cap=2.5)

    # Create high-ratio requests where ADC hard saturation is rare/absent, isolating glare-cap masking
    reqs = [
        PairRequest(
            image=str(img_path),
            crop_seed=100 + i,
            appearance_a_seed=200 + i,
            appearance_b_seed=300 + i,
            geometry_seed=400 + i,
            noise_a_seed=500 + i,
            noise_b_seed=600 + i,
            ratio_a=64.0,
            ratio_b=64.0,
            clean=False,
            rgb_gain=1.25,
            rgb_gain_b=1.25,
        )
        for i in range(4)
    ]

    # 1. hdr_glare_cap=0.0 is bitwise identical to Step 6 Exp H (default)
    gen_h_default = PairGenerator(
        eld, device, geometry_preset="v3b", appearance_noop_prob=0.40,
        eld_black_level_fix=True, hdr_prob=1.0, student_soft_knee=0.35,
    )
    gen_h_zero = PairGenerator(
        eld, device, geometry_preset="v3b", appearance_noop_prob=0.40,
        eld_black_level_fix=True, hdr_prob=1.0, hdr_glare_cap=0.0, student_soft_knee=0.35,
    )
    b_def = gen_h_default.generate_batch(reqs)
    b_zero = gen_h_zero.generate_batch(reqs)
    for k in ("packed", "clean_gray", "valid_cells", "valid_pixels", "valid_pixels_corr", "valid_pixels_gray", "srgb_gray"):
        assert torch.equal(b_def[k], b_zero[k])
    assert int(b_def["hdr_stats"]["hdr_sat_pixels"]) == int(b_zero["hdr_stats"]["hdr_sat_pixels"])

    # 2. hdr_glare_cap=2.5 masks bright Moffat glare cores into dead_cells while preserving dark ambient regions
    for wb_prob in (0.0, 1.0):
        gen_cap0 = PairGenerator(
            eld, device, geometry_preset="v3b", appearance_noop_prob=0.40,
            eld_black_level_fix=True, hdr_prob=1.0, hdr_glare_cap=0.0, student_soft_knee=0.35,
            wb_random_prob=wb_prob, wb_red_range=(1.10, 2.60), wb_blue_range=(1.10, 4.00),
        )
        gen_cap25 = PairGenerator(
            eld, device, geometry_preset="v3b", appearance_noop_prob=0.40,
            eld_black_level_fix=True, hdr_prob=1.0, hdr_glare_cap=2.5, student_soft_knee=0.35,
            wb_random_prob=wb_prob, wb_red_range=(1.10, 2.60), wb_blue_range=(1.10, 4.00),
        )
        b0 = gen_cap0.generate_batch(reqs)
        b25 = gen_cap25.generate_batch(reqs)
        sat0 = int(b0["hdr_stats"]["hdr_sat_pixels"])
        sat25 = int(b25["hdr_stats"]["hdr_sat_pixels"])
        valid_tot = int(b25["hdr_stats"]["hdr_valid_pixels"])
        assert sat25 > sat0, f"expected hdr_glare_cap=2.5 to mask glare cores (wb_prob={wb_prob}): {sat25} <= {sat0}"
        assert sat25 / valid_tot < 0.5, f"glare cap should not mask entire scene (wb_prob={wb_prob})"
        # valid_cells with cap=2.5 is a strict subset of valid_cells with cap=0.0 and retains ambient majority
        assert (b25["valid_cells"] <= b0["valid_cells"]).all()
        assert int(b25["valid_cells"].sum()) < int(b0["valid_cells"].sum())
        assert float(b25["valid_cells"].float().mean()) > 0.3
        # Packed input itself is unchanged by glare masking (only loss masks change)
        assert torch.equal(b0["packed"], b25["packed"])


def test_step7_checkpoint_contract_and_resume(tmp_path):
    f2_cfg = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    exph_cfg = load_config("configs/ablation_v4_expH_hdr_knee_30k.yaml")
    rc_cfg = load_config("configs/ablation_v4_rc_30k.yaml")

    # 1. Backward compatibility: legacy Exp H / F2 configs without Step 7 keys match exact contract
    legacy_f2 = copy.deepcopy(f2_cfg)
    legacy_exph = copy.deepcopy(exph_cfg)
    for k in ("hdr_glare_cap", "validation_input_contract", "validation_threshold", "validation_lowe_ratio"):
        del legacy_f2[k]
        del legacy_exph[k]
    assert core_training_contract(legacy_f2) == core_training_contract(f2_cfg)
    assert core_training_contract(legacy_exph) == core_training_contract(exph_cfg)
    assert "hdr_glare_cap" not in core_training_contract(exph_cfg)

    # 2. V4-RC contract includes hdr_glare_cap=2.5 and build_checkpoint records Contract V1 spec
    rc_contract = core_training_contract(rc_cfg)
    assert rc_contract["hdr_glare_cap"] == 2.5
    assert rc_contract != core_training_contract(exph_cfg)

    # Resume round-trip across phases A/B1/B2/C for V4-RC
    det_u = rc_cfg["schedule"]["detection_updates"]
    desc_w = rc_cfg["schedule"]["descriptor_warmup"]
    for completed_step in (5000, 11000, 13000, 20000):
        m = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")
        opt = make_optimizer(m, rc_cfg)
        for name, param in m.named_parameters():
            if name.startswith("descriptor.") or name.startswith("descriptor_skip."):
                expected = max(0, completed_step - det_u)
            else:
                frozen = max(0, min(completed_step, det_u + desc_w) - det_u)
                expected = completed_step - frozen
            if expected > 0:
                opt.state[param] = {
                    "step": torch.tensor(float(expected)),
                    "exp_avg": torch.zeros_like(param),
                    "exp_avg_sq": torch.zeros_like(param),
                }
        payload = build_checkpoint(m, opt, rc_cfg, completed_step, {"det": None, "geometry": None}, 0)
        assert payload.get("contract") == contract_v1_json_spec()
        ckpt_path = tmp_path / f"v4rc_{completed_step}.pt"
        save_checkpoint(ckpt_path, payload)

        restored = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")
        restored_opt = make_optimizer(restored, rc_cfg)
        loaded = load_checkpoint(ckpt_path, restored, restored_opt, rc_cfg, device="cpu")
        assert loaded["step"] == completed_step

        # Mismatched hdr_glare_cap must fail resume check
        bad_cfg = copy.deepcopy(rc_cfg)
        bad_cfg["hdr_glare_cap"] = 3.0
        with pytest.raises(RuntimeError, match="hdr_glare_cap"):
            load_checkpoint(ckpt_path, restored, restored_opt, bad_cfg, device="cpu")

    # Old Exp H checkpoint (without hdr_glare_cap in saved config) loads cleanly with current Exp H config
    m_old = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="none")
    opt_old = make_optimizer(m_old, exph_cfg)
    for param in m_old.parameters():
        opt_old.state[param] = {
            "step": torch.tensor(100.0),
            "exp_avg": torch.zeros_like(param),
            "exp_avg_sq": torch.zeros_like(param),
        }
    # Step 100 is in Phase A, so descriptor has step 0
    for name, param in m_old.named_parameters():
        if name.startswith("descriptor."):
            del opt_old.state[param]
    old_payload = build_checkpoint(m_old, opt_old, legacy_exph, 100, {"det": None, "geometry": None}, 0)
    assert "contract" not in old_payload
    old_ckpt = tmp_path / "legacy_exph.pt"
    save_checkpoint(old_ckpt, old_payload)
    m_reload = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="none")
    opt_reload = make_optimizer(m_reload, exph_cfg)
    assert load_checkpoint(old_ckpt, m_reload, opt_reload, exph_cfg, device="cpu")["step"] == 100


def test_step7_configs_validation_and_preflight(tmp_path):
    f2 = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    v3 = load_config("configs/formal_v3.yaml")
    rc = load_config("configs/ablation_v4_rc_30k.yaml")
    v4 = load_config("configs/formal_v4.yaml")

    assert rc["output"] == "outputs/ablation_v4_rc_30k"
    assert rc["eld_black_level_fix"] is True
    assert rc["ratio_tie_prob"] == 1.0
    assert rc["s2_skip_mode"] == "dual"
    assert rc["hdr_prob"] == 0.30
    assert rc["hdr_glare_cap"] == 2.5
    assert rc["student_soft_knee"] == 0.35
    assert rc["wb_random_prob"] == 0.35
    assert rc["wb_red_range"] == [1.10, 2.60]
    assert rc["wb_blue_range"] == [1.10, 4.00]
    assert rc["validation_manifest"] == "manifests/coco_val2017_seed2027_sym.json"
    assert rc["validation_cache"] == "outputs/validation_cache_v4n_sym"
    assert rc["validation_input_contract"] == "v1"
    assert rc["validation_threshold"] == 0.0005
    assert rc["validation_lowe_ratio"] == 0.9
    assert rc["schedule"] == f2["schedule"]
    assert rc["recalibrate_bn_pairs"] == 256

    assert v4["output"] == "outputs/formal_v4_100k"
    assert v4["recalibrate_bn_pairs"] == 512
    assert v4["checkpoint_interval"] == 2500
    assert v4["schedule"] == v3["schedule"]
    for key in (
        "eld_black_level_fix", "ratio_tie_prob", "s2_skip_mode",
        "hdr_prob", "hdr_glare_cap", "student_soft_knee",
        "wb_random_prob", "wb_red_range", "wb_blue_range",
        "validation_manifest", "validation_cache",
        "validation_input_contract", "validation_threshold", "validation_lowe_ratio",
    ):
        assert v4[key] == rc[key], f"formal_v4 diverged from v4_rc on {key}"

    # Invalid Step 7 config fields rejected
    base = Path("configs/ablation_v4_rc_30k.yaml").read_text()
    for replacement, match in (
        (("hdr_glare_cap: 2.5", "hdr_glare_cap: -0.5"), "hdr_glare_cap"),
        (("hdr_prob: 0.30", "hdr_prob: 0.0"), "hdr_glare_cap"),
        (("student_soft_knee: 0.35", "student_soft_knee: 1.0"), "hdr_glare_cap"),
        (("validation_input_contract: v1", "validation_input_contract: v2"), "validation_input_contract"),
        (("validation_threshold: 0.0005", "validation_threshold: .nan"), "validation_threshold"),
        (("validation_lowe_ratio: 0.9", "validation_lowe_ratio: 0.0"), "validation_lowe_ratio"),
        (("validation_lowe_ratio: 0.9", "validation_lowe_ratio: 1.2"), "validation_lowe_ratio"),
    ):
        bad_path = tmp_path / "bad_step7.yaml"
        bad_path.write_text(base.replace(replacement[0], replacement[1]))
        with pytest.raises(ValueError, match=match):
            load_config(bad_path)

    # Check formal_preflight for both configs if CUDA & datasets exist
    if (
        torch.cuda.is_available()
        and Path(rc["coco_root"]).is_dir()
        and Path(rc["eld_calibration"]).is_file()
        and (Path(rc["superpoint_repo"]) / "superpoint_v1.pth").is_file()
    ):
        pf_rc = formal_preflight(rc)
        pf_v4 = formal_preflight(v4)
        assert pf_rc["ready"] is True and pf_rc["validation_ready"] is True
        assert pf_v4["ready"] is True and pf_v4["validation_ready"] is True
