"""Unit and backward-compatibility tests for RawFeat V4 Step 6 (HighWB, Exp H, Exp W, Exp M)."""

from __future__ import annotations

import copy
import importlib.util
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
from rawfeat.contract import CONTRACT_V1, apply_contract, contract_from_bayer
from rawfeat.data import (
    PairGenerator,
    PairRequest,
    apply_student_soft_knee,
    render_moffat_lmap,
    sample_online_hdr_params,
    sample_online_wb,
)
from rawfeat.diagnostics import gradient_probe
from rawfeat.export import DEPLOYMENT_FORMAT, assert_deployment_structure, deployment_structure, load_export
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.onnx_export import export_onnx
from rawfeat.sensor import (
    BLACK_LEVEL,
    CANON_BLUE_GAIN,
    CANON_RED_GAIN,
    SIGNAL_RANGE,
    WB_ANCHOR,
    WHITE_BALANCE,
    WHITE_LEVEL,
    anchored_white_balance,
    pack_student,
    unprocess_to_sensor_rgb,
)
from rawfeat.training import make_optimizer, recalibrate_bn, set_training_mode, training_request
from rawfeat.validation import evaluate
from scripts.prepare_v4_step6_caches import sample_highwb


ELD_PROFILE = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def _write_dummy_image(path: Path, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return path


def test_step6_configs_match_f2_except_single_variable():
    f2 = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    exp_h = load_config("configs/ablation_v4_expH_hdr_knee_30k.yaml")
    exp_w = load_config("configs/ablation_v4_expW_wb_30k.yaml")
    exp_m = load_config("configs/ablation_v4_expM_s2skip_30k.yaml")

    assert f2["hdr_prob"] == 0.0
    assert f2["student_soft_knee"] == 1.0
    assert f2["wb_random_prob"] == 0.0
    assert f2["s2_skip_mode"] == "none"

    for key in f2:
        if key in ("output", "hdr_prob", "student_soft_knee"):
            continue
        assert exp_h[key] == f2[key], f"Exp H diverged from F2 on {key}"
    assert exp_h["hdr_prob"] == 0.50
    assert exp_h["student_soft_knee"] == 0.35

    for key in f2:
        if key in ("output", "wb_random_prob", "wb_red_range", "wb_blue_range"):
            continue
        assert exp_w[key] == f2[key], f"Exp W diverged from F2 on {key}"
    assert exp_w["wb_random_prob"] == 0.50
    assert exp_w["wb_red_range"] == [1.10, 2.60]
    assert exp_w["wb_blue_range"] == [1.10, 4.00]

    for key in f2:
        if key in ("output", "s2_skip_mode"):
            continue
        assert exp_m[key] == f2[key], f"Exp M diverged from F2 on {key}"
    assert exp_m["s2_skip_mode"] == "dual"


def test_config_validation_rejects_invalid_step6_fields(tmp_path):
    base = Path("configs/ablation_v4_expF2_noisefix_tied_30k.yaml").read_text()
    for extra, match in (
        ("student_soft_knee: 0.0\n", "student_soft_knee"),
        ("student_soft_knee: 1.5\n", "student_soft_knee"),
        ("hdr_prob: 1.2\n", "hdr_prob"),
        ("wb_random_prob: -0.1\n", "wb_random_prob"),
        ("wb_blue_range: [4.0, 1.1]\n", "wb_blue_range"),
        ("s2_skip_mode: single\n", "s2_skip_mode"),
    ):
        cfg_path = tmp_path / "bad.yaml"
        cfg_path.write_text(base + extra)
        with pytest.raises(ValueError, match=match):
            load_config(cfg_path)


def test_core_training_contract_backward_compatible_with_step4_step5():
    f2 = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    legacy = copy.deepcopy(f2)
    for k in ("hdr_prob", "student_soft_knee", "wb_random_prob", "wb_red_range", "wb_blue_range", "s2_skip_mode"):
        del legacy[k]
    assert core_training_contract(legacy) == core_training_contract(f2)

    exp_m = load_config("configs/ablation_v4_expM_s2skip_30k.yaml")
    assert core_training_contract(exp_m) != core_training_contract(f2)


def test_default_model_and_rng_stream_bitwise_identical_to_f2():
    f2 = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    paths = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    # Model forward and parameter list with default s2_skip_mode="none"
    torch.manual_seed(42)
    m_default = RawFeatureExtractor(bn_momentum=0.01).eval()
    torch.manual_seed(42)
    m_explicit = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="none").eval()
    assert list(m_default.state_dict().keys()) == list(m_explicit.state_dict().keys())
    assert not hasattr(m_default, "detector_skip")
    assert not hasattr(m_default, "descriptor_skip")
    x = torch.randn(2, 4, 32, 40)
    with torch.no_grad():
        o1 = m_default(x)
        o2 = m_explicit(x)
    for k in ("logits", "descriptors", "gray"):
        assert torch.equal(o1[k], o2[k])

    # Training requests match identically with Step 6 keys present at defaults
    for step in (0, 5000, 15000, 29999):
        for cursor in range(8):
            r1 = training_request(paths, 42, cursor, step, f2)
            legacy_cfg = copy.deepcopy(f2)
            for k in ("hdr_prob", "student_soft_knee", "wb_random_prob", "wb_red_range", "wb_blue_range", "s2_skip_mode"):
                del legacy_cfg[k]
            r2 = training_request(paths, 42, cursor, step, legacy_cfg)
            assert r1 == r2


def test_highwb_sampling_and_validation_wiring(tmp_path):
    wb_r, wb_b = sample_highwb(123456)
    assert (wb_r, wb_b) == sample_highwb(123456)
    assert 1.15 <= wb_r <= 2.30
    assert 2.50 <= wb_b <= 4.00

    # Verify validation.evaluate passes white_balance_g_norm to both Contract V1 and Oracle rescale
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
                {"bucket": b, "ratio_a": 1.0 if b == "clean" else float(b), "ratio_b": 1.0 if b == "clean" else float(b),
                 "noise_a_seed": 10 + i, "noise_b_seed": 20 + i, "clean": b == "clean"}
                for i, b in enumerate(("clean", "1", "4", "16", "64", "100"))
            ],
        }],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    wb_g = (1.5, 1.0, 1.0, 3.6)
    noisy_bayer = torch.full((2, 480, 640), BLACK_LEVEL + 500.0, dtype=torch.float32)
    valid_pixels = torch.ones((2, 1, 480, 640), dtype=torch.bool)
    homography = torch.eye(3, dtype=torch.float32)
    for b in ("clean", "1", "4", "16", "64", "100"):
        torch.save({
            "noisy_bayer_dn": noisy_bayer,
            "valid_pixels": valid_pixels,
            "homography": homography,
            "white_balance_g_norm": wb_g,
        }, cache_dir / f"000_{b}.pt")

    seen_inputs_v1 = []
    seen_inputs_oracle = []

    class CaptureModel(torch.nn.Module):
        def __init__(self, sink):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.sink = sink

        def forward(self, packed):
            self.sink.append(packed.detach().cpu().clone())
            n, _, h, w = packed.shape
            logits = torch.zeros((n, 65, h // 4, w // 4), dtype=packed.dtype, device=packed.device)
            logits[:, 64] = 10.0
            desc = torch.ones((n, 128, h // 4, w // 4), dtype=packed.dtype, device=packed.device)
            return {"logits": logits, "descriptors": desc}

    m_v1 = CaptureModel(seen_inputs_v1).eval()
    evaluate(manifest_path, cache_dir, tmp_path / "out_v1", model=m_v1, input_contract="v1", save_predictions=False, metric_workers=1)
    expected_v1, _ = contract_from_bayer(noisy_bayer, ref_bayer_dn=noisy_bayer[0:1], white_balance=wb_g)
    torch.testing.assert_close(seen_inputs_v1[0], expected_v1, atol=0, rtol=0)

    m_or = CaptureModel(seen_inputs_oracle).eval()
    evaluate(manifest_path, cache_dir, tmp_path / "out_or", model=m_or, oracle_rescale=True, save_predictions=False, metric_workers=1)
    expected_wb_oracle = tuple(WB_ANCHOR * x for x in wb_g)
    expected_or_clean = pack_student(noisy_bayer, white_balance=expected_wb_oracle)
    torch.testing.assert_close(seen_inputs_oracle[0], expected_or_clean, atol=0, rtol=0)


def test_wb_anchor_bitwise_canon_and_neutral_scale_invariance():
    canon_anchored = anchored_white_balance(CANON_RED_GAIN, CANON_BLUE_GAIN)
    assert canon_anchored == WHITE_BALANCE
    assert torch.equal(
        torch.tensor(canon_anchored, dtype=torch.float32),
        torch.tensor(WHITE_BALANCE, dtype=torch.float32),
    )

    # Neutral mid-gray sRGB with extreme high blue gain wb_B = 3.92 maintains constant packed amplitude
    srgb = torch.full((2, 3, 16, 16), 0.5, dtype=torch.float32)
    red_g = torch.tensor([CANON_RED_GAIN, 1.45], dtype=torch.float32)
    blue_g = torch.tensor([CANON_BLUE_GAIN, 3.92], dtype=torch.float32)
    sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=1.0, red_gain=red_g, blue_gain=blue_g)
    wb_train = anchored_white_balance(red_g, blue_g)
    from rawfeat.sensor import sample_bayer
    packed = pack_student(sample_bayer(sensor), white_balance=wb_train)
    # Neutral signal amplitude must be identical between Canon WB (idx 0) and high-blue WB (idx 1)
    torch.testing.assert_close(packed[0], packed[1], atol=1e-5, rtol=1e-5)

    # Unit noise in DN scales strictly as (wb_R : 1 : 1 : wb_B)
    noise_bayer = torch.full((1, 16, 16), BLACK_LEVEL + 100.0, dtype=torch.float32)
    wb_high = anchored_white_balance(1.5, 3.92)
    p_noise = pack_student(noise_bayer, white_balance=wb_high)[0, :, 0, 0]
    ratios = p_noise / p_noise[1]
    torch.testing.assert_close(ratios, torch.tensor([1.5, 1.0, 1.0, 3.92]), atol=1e-5, rtol=1e-5)


def test_online_hdr_moffat_and_soft_knee_formula():
    h = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -5.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p1 = sample_online_hdr_params(111, 222, h, hdr_prob=1.0)
    p2 = sample_online_hdr_params(111, 222, h, hdr_prob=1.0)
    assert p1 is not None and p1 == p2
    assert 0.18 <= p1["a_base"] <= 0.70
    assert 1 <= len(p1["lights_a"]) <= 3
    for light in p1["lights_a"]:
        assert 0.5 <= light["ar"] <= 2.0
        assert 0.0 <= light["theta"] <= np.pi
        assert 1.2 <= light["beta"] <= 2.5
        assert 6.0 <= light["A"] <= 180.0

    lmap_a = render_moffat_lmap(p1["a_a"], p1["lights_a"], device=torch.device("cpu"))
    assert lmap_a.shape == (480, 640)
    assert torch.isfinite(lmap_a).all()
    assert float(lmap_a.min()) >= p1["a_a"]

    # Student soft knee matches Contract V1 apply_contract with w=(1,1,1,1), g0=1.0, knee=0.35
    x = torch.tensor(
        [[[[-0.2, 0.1, 0.35, 2.0]], [[-0.1, 0.2, 0.35, 4.0]], [[-0.05, 0.1, 0.35, 3.0]], [[0.0, 0.2, 0.35, 5.0]]]],
        dtype=torch.float32,
    )
    out_knee, active = apply_student_soft_knee(x, 0.35)
    out_contract = apply_contract(x, w=(1.0, 1.0, 1.0, 1.0), g0=1.0, constants=CONTRACT_V1)
    torch.testing.assert_close(out_knee, out_contract, atol=1e-7, rtol=0)
    assert (out_knee[0, :, 0, 0] < 0).any()  # preserves negatives
    assert float(out_knee.max()) <= 1.0
    assert active.tolist() == [[[False, False, False, True]]]


@pytest.mark.skipif(not ELD_PROFILE.is_file() or not torch.cuda.is_available(), reason="CUDA and ELD asset required")
def test_pair_generator_f2_bitwise_and_expH_expW_behaviors(tmp_path):
    device = torch.device("cuda:0")
    eld = CanonELD(ELD_PROFILE)
    img_path = _write_dummy_image(tmp_path / "dummy.jpg")
    f2_cfg = load_config("configs/ablation_v4_expF2_noisefix_tied_30k.yaml")
    reqs = [training_request([img_path], 42, i, 20000, f2_cfg)[0] for i in range(4)]

    # 1. Default PairGenerator (F2) is bitwise identical whether Step 6 defaults are omitted or explicit
    gen_a = PairGenerator(eld, device, geometry_preset="v3b", appearance_noop_prob=0.40, eld_black_level_fix=True)
    gen_b = PairGenerator(
        eld, device, geometry_preset="v3b", appearance_noop_prob=0.40, eld_black_level_fix=True,
        hdr_prob=0.0, student_soft_knee=1.0, wb_random_prob=0.0,
    )
    ba = gen_a.generate_batch(reqs)
    bb = gen_b.generate_batch(reqs)
    for k in ("packed", "clean_gray", "valid_cells", "valid_pixels", "srgb_gray", "homographies"):
        assert torch.equal(ba[k], bb[k])
    assert "hdr_stats" not in ba and "wb_stats" not in ba

    # 2. Exp H: hdr_prob=1.0, student_soft_knee=0.35
    gen_h = PairGenerator(
        eld, device, geometry_preset="v3b", appearance_noop_prob=0.40, eld_black_level_fix=True,
        hdr_prob=1.0, student_soft_knee=0.35,
    )
    bh = gen_h.generate_batch(reqs)
    assert float(bh["packed"].max()) <= 1.0 + 1e-6
    assert (bh["packed"] < 0).any()
    assert "valid_pixels_corr" in bh and "valid_pixels_gray" in bh
    assert bh["hdr_stats"]["hdr_pairs"] == 4
    # clean_gray stays linear (not soft-knee compressed); where valid_pixels_gray is True (no fallback), c_gray <= 0.35
    for v in range(8):
        if int((bh["valid_pixels"][v] & (bh["clean_gray"][v] <= 0.35)).sum()) >= 64:
            assert float(bh["clean_gray"][v][bh["valid_pixels_gray"][v]].max()) <= 0.35 + 1e-6
    # Teacher srgb_gray is identical to F2 (un-glared, un-darkened)
    assert torch.equal(bh["srgb_gray"], ba["srgb_gray"])

    # 3. Exp W: wb_random_prob=1.0, recalibrate_bn reuses generator
    gen_w = PairGenerator(
        eld, device, geometry_preset="v3b", appearance_noop_prob=0.40, eld_black_level_fix=True,
        wb_random_prob=1.0, wb_red_range=(1.10, 2.60), wb_blue_range=(1.10, 4.00),
    )
    bw = gen_w.generate_batch(reqs)
    assert bw["wb_stats"]["randomized_pairs"] == 4
    assert all(1.10 <= x <= 2.60 for x in bw["wb_stats"]["wb_red"])
    assert all(1.10 <= x <= 4.00 for x in bw["wb_stats"]["wb_blue"])
    assert float(bw["clean_gray"].max()) <= 1.0 + 1e-6
    # Recalibrate BN works cleanly with Exp W generator
    model = RawFeatureExtractor(bn_momentum=0.01).to(device)
    recal = recalibrate_bn(model, gen_w, [img_path], load_config("configs/ablation_v4_expW_wb_30k.yaml"), device, num_pairs=1)
    assert not recal.training


def test_expM_init_gradients_freeze_resume_probe_and_fusion(tmp_path):
    cfg = load_config("configs/ablation_v4_expM_s2skip_30k.yaml")
    model = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")

    # 1. Init check: BN gamma = 0.1, bias = 0.0; step 1 has non-zero gradients to Conv1x1 and S2
    assert torch.allclose(model.detector_skip[1].weight, torch.full((96,), 0.1))
    assert torch.allclose(model.detector_skip[1].bias, torch.zeros(96))
    assert torch.allclose(model.descriptor_skip[1].weight, torch.full((96,), 0.1))
    assert torch.allclose(model.descriptor_skip[1].bias, torch.zeros(96))

    x = torch.randn(2, 4, 32, 40)
    out = model(x, compute_descriptors=True)
    loss = out["logits"].square().mean() + out["descriptors"].square().mean()
    loss.backward()
    assert model.detector_skip[0].weight.grad is not None and model.detector_skip[0].weight.grad.abs().sum() > 0
    assert model.descriptor_skip[0].weight.grad is not None and model.descriptor_skip[0].weight.grad.abs().sum() > 0
    assert model.stage2[0].conv3[0].weight.grad is not None and model.stage2[0].conv3[0].weight.grad.abs().sum() > 0

    # 2. Training mode & gradient_probe across all 4 phases (A, B1, B2, C)
    optimizer = make_optimizer(model, cfg)
    batch = {
        "packed": torch.randn(2, 4, 32, 40),
        "teacher_logits": torch.randn(2, 65, 8, 10),
        "valid_cells": torch.ones(2, 8, 10, dtype=torch.bool),
        "clean_gray": torch.rand(2, 1, 64, 80),
        "valid_pixels": torch.ones(2, 1, 64, 80, dtype=torch.bool),
        "matches": [(torch.tensor([[8.0, 8.0], [24.0, 24.0]]), torch.tensor([[8.0, 8.0], [24.0, 24.0]]))],
        "ratios": [16.0, 16.0],
    }
    phase_steps = {
        "A": 0,
        "B1": 10000,
        "B2": 12000,
        "C": 14000,
    }
    for phase_label, step_idx in phase_steps.items():
        set_training_mode(model, cfg, step_idx)
        if phase_label == "A":
            assert model.detector_skip.training and all(p.requires_grad for p in model.detector_skip.parameters())
            assert not model.descriptor_skip.training and all(not p.requires_grad for p in model.descriptor_skip.parameters())
        elif phase_label == "B1":
            assert not model.detector_skip.training and all(not p.requires_grad for p in model.detector_skip.parameters())
            assert model.descriptor_skip.training and all(p.requires_grad for p in model.descriptor_skip.parameters())
        else:
            assert model.detector_skip.training and all(p.requires_grad for p in model.detector_skip.parameters())
            assert model.descriptor_skip.training and all(p.requires_grad for p in model.descriptor_skip.parameters())

        probe = gradient_probe(model, [batch], cfg, step_idx, optimizer)
        assert probe["gradient_sum_relative_l2"] <= 5e-4, f"probe failed in phase {phase_label}"
        assert "detector_skip" in probe["groups"]
        assert "descriptor_skip" in probe["groups"]
        if phase_label == "A":
            assert probe["groups"]["descriptor_skip"]["weighted_gradient_norms"]["total"] == 0.0
            assert probe["groups"]["detector_skip"]["weighted_gradient_norms"]["det"] > 0.0
        elif phase_label == "B1":
            assert probe["groups"]["detector_skip"]["weighted_gradient_norms"]["total"] == 0.0
            assert probe["groups"]["descriptor_skip"]["weighted_gradient_norms"]["match"] > 0.0
        else:
            assert probe["groups"]["detector_skip"]["weighted_gradient_norms"]["det"] > 0.0
            assert probe["groups"]["detector_skip"]["weighted_gradient_norms"]["match"] == 0.0
            assert probe["groups"]["descriptor_skip"]["weighted_gradient_norms"]["match"] > 0.0
            assert probe["groups"]["descriptor_skip"]["weighted_gradient_norms"]["det"] == 0.0

    # 3. Checkpoint resume Adam-step validation across all 4 phases (A, B1, B2, C)
    det_u = cfg["schedule"]["detection_updates"]
    desc_w = cfg["schedule"]["descriptor_warmup"]
    for completed_step in (5000, 11000, 13000, 25000):
        m = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")
        opt = make_optimizer(m, cfg)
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
        ckpt_path = tmp_path / f"ckpt_{completed_step}.pt"
        save_checkpoint(ckpt_path, build_checkpoint(m, opt, cfg, completed_step, {"det": None, "geometry": None}, 0))
        restored = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")
        restored_opt = make_optimizer(restored, cfg)
        loaded = load_checkpoint(ckpt_path, restored, restored_opt, cfg, device="cpu")
        assert loaded["step"] == completed_step

    # 4. deploy_copy() fusion accuracy (< 1e-5), deployment_structure, load_export, and ONNX export + ORT
    model_eval = RawFeatureExtractor(bn_momentum=0.01, s2_skip_mode="dual")
    # Run a few training forwards so BN running stats are non-trivial
    model_eval.train()
    for _ in range(3):
        model_eval(torch.randn(2, 4, 32, 40))
    model_eval.eval()
    deployed = model_eval.deploy_copy()
    structure = assert_deployment_structure(deployed)
    assert structure["s2_skip_mode"] == "dual"
    assert structure["fused_s2_skips"] == ["detector_skip", "descriptor_skip"]
    assert structure["residual_bn_count"] == 0
    assert structure["repvgg_block_count"] == 11 and structure["fused_block_count"] == 11
    assert structure["gray_modules"] == []

    inp = torch.randn(1, 4, 48, 64)
    with torch.no_grad():
        out_train = model_eval(inp)
        out_deploy = deployed(inp)
    for k in ("logits", "descriptors"):
        max_err = float((out_train[k] - out_deploy[k]).abs().max())
        assert max_err < 1e-5, f"Exp M deploy_copy {k} max error {max_err} >= 1e-5"

    # Save & reload via load_export
    dep_path = tmp_path / "expM_deploy.pt"
    torch.save({
        "format": DEPLOYMENT_FORMAT,
        "metadata": {
            "source_checkpoint": "/tmp/expM.pt",
            "source_checkpoint_sha256": "0" * 64,
            "source_step": 30000,
            "code_identity_sha256": "1" * 64,
            "protocol": "rawfeat.coco.unprocessing.v1.sym",
            "manifest_sha256": "2" * 64,
            "fused": True,
            "gray_removed": True,
            "auxiliary": False,
            "s2_skip_mode": "dual",
        },
        "student": deployed.state_dict(),
        "config": cfg,
    }, dep_path)
    reloaded = load_export(dep_path, "cpu")
    with torch.no_grad():
        out_reloaded = reloaded(inp)
    for k in ("logits", "descriptors"):
        assert torch.equal(out_deploy[k], out_reloaded[k])

    # Export ONNX directly from a training checkpoint with s2_skip_mode="dual"
    train_ckpt = tmp_path / "expM_train.pt"
    opt_eval = make_optimizer(model_eval, cfg)
    save_checkpoint(train_ckpt, build_checkpoint(model_eval, opt_eval, cfg, 30000, {"det": None, "geometry": None}, 0))
    onnx_out = tmp_path / "expM.onnx"
    has_ort = importlib.util.find_spec("onnx") is not None and importlib.util.find_spec("onnxruntime") is not None
    meta = export_onnx(train_ckpt, onnx_out, input_height=32, input_width=40, validate=has_ort)
    assert meta["structure"]["s2_skip_mode"] == "dual"
    assert meta["structure"]["residual_bn_count"] == 0
    if has_ort:
        assert meta["validation"]["graph"]["checked"]
        assert meta["validation"]["runtime"]["checked"]
        assert max(meta["validation"]["runtime"]["max_abs"].values()) < 1e-4
        # Also test dynamic resolution in ONNX Runtime (e.g. 48x64 different from export 32x40)
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits", "descriptors"], {"packed": inp.numpy()})
        np.testing.assert_allclose(ort_out[0], out_deploy["logits"].numpy(), rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(ort_out[1], out_deploy["descriptors"].numpy(), rtol=1e-3, atol=1e-5)
