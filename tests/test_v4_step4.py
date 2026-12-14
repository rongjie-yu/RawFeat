"""Unit and contract tests for RawFeat V4 Step 4 (Exp C & Exp N)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
import torch

from rawfeat.checkpoint import build_checkpoint, core_training_contract
from rawfeat.config import load_config
from rawfeat.contract import (
    CANON_WB_G_NORM,
    CONTRACT_V1,
    apply_contract,
    apply_contract_numpy,
    contract_from_bayer,
    estimate_gain,
    estimate_gain_numpy,
    normalize_packed,
)
from rawfeat.data import PairGenerator
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.schedules import ratio_limit
from rawfeat.sensor import BLACK_LEVEL, WHITE_LEVEL
from rawfeat.training import make_optimizer, training_request
from scripts.generate_contract_golden import build_golden_cases
from tests.test_v4_ablation import legacy_request


ELD_PROFILE = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def _tukey_variance(lam: float) -> float:
    if abs(lam) < 1e-5:
        return math.pi**2 / 3.0
    return (2.0 / (lam * lam)) * (1.0 / (2.0 * lam + 1.0) - (math.gamma(lam + 1.0) ** 2) / math.gamma(2.0 * lam + 2.0))


@pytest.mark.parametrize("independent_gain", [False, True])
def test_default_ratio_tie_and_contract_preserve_legacy_rng_stream(independent_gain):
    config = load_config("configs/ablation_v3_run2_30k.yaml")
    config["independent_rgb_gain"] = independent_gain
    paths = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    for step in (0, 3999, 7999, 29999):
        for cursor in range(16):
            assert training_request(paths, 42, cursor, step, config) == legacy_request(paths, 42, cursor, step, config)


def test_ratio_tie_mutual_exclusivity_and_contract_compat():
    base = load_config("configs/ablation_v3_run2_30k.yaml")
    old = copy.deepcopy(base)
    del old["ratio_tie_prob"], old["input_contract"], old["eld_black_level_fix"]
    assert core_training_contract(old) == core_training_contract(base)

    exp_c = load_config("configs/ablation_v4_expC_corr_30k.yaml")
    assert exp_c["ratio_tie_prob"] == 0.5
    assert exp_c["input_contract"] == "none"
    assert exp_c["eld_black_level_fix"] is False

    exp_f = load_config("configs/ablation_v4_expF_noisefix_30k.yaml")
    assert exp_f["eld_black_level_fix"] is True
    assert exp_f["input_contract"] == "none"
    assert exp_f["ratio_tie_prob"] == 0.0

    bad = copy.deepcopy(exp_c)
    bad["joint_high_noise_prob"] = 0.2
    with pytest.raises(ValueError, match="cannot both be > 0"):
        training_request([Path("a.jpg")], 42, 0, 10000, bad)


def test_ratio_tie_sampling_statistics():
    config = load_config("configs/ablation_v4_expC_corr_30k.yaml")
    schedule = config["schedule"]
    step = 29999
    assert ratio_limit(step, schedule) == pytest.approx(100.0)
    paths = [Path("a.jpg")]
    ratios_a, ratios_b = [], []
    tied_count = 0
    for cursor in range(12_000):
        req, _ = training_request(paths, 42, cursor, step, config)
        ratios_a.append(req.ratio_a)
        ratios_b.append(req.ratio_b)
        if req.ratio_a == req.ratio_b:
            tied_count += 1
            assert req.noise_a_seed != req.noise_b_seed
    ratios_a = np.asarray(ratios_a)
    ratios_b = np.asarray(ratios_b)
    assert tied_count / len(ratios_a) == pytest.approx(0.5, abs=0.02)

    # Single-view marginals must remain log-uniform over [1, 100].
    for low, high in ((1.0, 4.0), (4.0, 16.0), (16.0, 64.0), (64.0, 100.0001)):
        expected_marginal = (math.log(min(high, 100.0)) - math.log(low)) / math.log(100.0)
        assert np.mean((ratios_a >= low) & (ratios_a < high)) == pytest.approx(expected_marginal, abs=0.015)
        assert np.mean((ratios_b >= low) & (ratios_b < high)) == pytest.approx(expected_marginal, abs=0.015)

    minima = np.minimum(ratios_a, ratios_b)
    for thresh in (32.0, 64.0):
        p = math.log(100.0 / thresh) / math.log(100.0)
        expected_both = 0.5 * p + 0.5 * (p * p)
        assert np.mean(minima >= thresh) == pytest.approx(expected_both, abs=0.012)


@pytest.mark.skipif(not ELD_PROFILE.is_file(), reason="ELD calibration asset not fetched")
def test_noise_fix_legacy_equivalence_variance_and_dark_mean(monkeypatch):
    eld = CanonELD(ELD_PROFILE)
    clean = torch.full((256, 256), BLACK_LEVEL + 1000.0)

    # 1. Default behavior matches legacy bit-for-bit.
    rng = np.random.default_rng(77)
    log_k = rng.uniform(math.log(eld.k_min), math.log(eld.k_max))
    k = math.exp(log_k)
    shape_idx = rng.choice(len(eld.shape_probabilities), p=eld.shape_probabilities)
    tukey_shape = rng.uniform(eld.shape_edges[shape_idx], eld.shape_edges[shape_idx + 1])
    g_scale = eld._scale(eld.g_scale, log_k, rng)
    row_scale = eld._scale(eld.row_scale, log_k, rng)
    gen = torch.Generator().manual_seed(77)
    c_seeds = np.random.SeedSequence([77, 1]).generate_state(3, dtype=np.uint64)
    r_gen, row_gen, q_gen = [torch.Generator().manual_seed(int(v)) for v in c_seeds]
    low = clean / 16.0
    shot = torch.poisson(low.clamp_min(0) / k, generator=gen) * k
    u = torch.rand(low.shape, generator=r_gen).clamp(1e-7, 1 - 1e-7)
    read = (u.pow(tukey_shape) - (1 - u).pow(tukey_shape)) / tukey_shape
    row = torch.randn((low.shape[0], 1), generator=row_gen) * row_scale
    quant = torch.rand(low.shape, generator=q_gen) - 0.5
    legacy_out = (shot + read * g_scale + row + quant) * 16.0
    assert torch.equal(eld.apply(clean, 16.0, 77), legacy_out)

    # 2. r=1 corrected mode variance matches K*signal + Var(read*g_scale) + row^2 + 1/12.
    signal_val = 3000.0
    clean_var = torch.full((2048, 256), BLACK_LEVEL + signal_val)
    monkeypatch.setattr(eld, "_scale", lambda params, lk, r: 0.0 if params is eld.row_scale else 2.5)
    # Recompute exact parameters drawn by seed 123:
    rng_check = np.random.default_rng(123)
    lk = rng_check.uniform(math.log(eld.k_min), math.log(eld.k_max))
    k_val = math.exp(lk)
    s_idx = rng_check.choice(len(eld.shape_probabilities), p=eld.shape_probabilities)
    t_shape = rng_check.uniform(eld.shape_edges[s_idx], eld.shape_edges[s_idx + 1])
    noisy_r1 = eld.apply(clean_var, 1.0, 123, black_level=BLACK_LEVEL, rescale=True)
    empirical_var = float((noisy_r1 - clean_var).var(unbiased=False))
    theoretical_var = k_val * signal_val + (2.5 ** 2) * _tukey_variance(t_shape) + (1.0 / 12.0)
    assert empirical_var == pytest.approx(theoretical_var, rel=0.03)
    monkeypatch.undo()

    # 3. Dark Raw mode mean equals signal/r + B.
    noisy_dark = eld.apply(clean_var, 16.0, 456, black_level=BLACK_LEVEL, rescale=False)
    expected_mean = signal_val / 16.0 + BLACK_LEVEL
    assert float(noisy_dark.mean()) == pytest.approx(expected_mean, abs=15.0)

    # 4. Saturation clip is off by default and works when enabled.
    bright = torch.full((32, 32), WHITE_LEVEL + 500.0)
    unclipped = eld.apply(bright, 1.0, 11, black_level=BLACK_LEVEL, rescale=True)
    clipped = eld.apply(bright, 1.0, 11, black_level=BLACK_LEVEL, rescale=True, white_level=WHITE_LEVEL, clip_saturation=True)
    assert float(unclipped.max()) > WHITE_LEVEL
    assert float(clipped.max()) <= WHITE_LEVEL


def test_contract_torch_matches_numpy_and_preserves_negatives():
    cases = build_golden_cases()
    for name, spec in cases.items():
        dn = spec["dn_packed"]
        wb = spec["wb"]
        b = float(spec["black_level"])
        w = float(spec["white_level"])

        p_np = ((dn - np.float32(b)) / np.float32(w - b)).astype(np.float32)
        gain_np = estimate_gain_numpy(p_np, wb, constants=CONTRACT_V1)
        out_np = apply_contract_numpy(p_np, wb, gain_np["g0"], constants=CONTRACT_V1)

        p_t = normalize_packed(torch.from_numpy(dn), black_level=b, white_level=w)
        p_t.requires_grad_(True)
        gain_t = estimate_gain(p_t, torch.from_numpy(wb), constants=CONTRACT_V1)
        out_t = apply_contract(p_t, torch.from_numpy(wb), gain_t["g0"], constants=CONTRACT_V1)

        assert not out_t.requires_grad
        assert not gain_t["g0"].requires_grad
        assert float(out_t.max()) <= 1.0 + 1e-7
        assert np.all(np.isfinite(out_np))
        assert float(np.max(np.abs(out_t.numpy() - out_np))) < 1e-6, f"mismatch in {name}"
        for k in ("logavg", "sigma_hat", "sigma_all", "sigma_nz"):
            assert float(np.max(np.abs(gain_t[k].numpy() - gain_np[k]))) < 1e-6, f"diag {k} mismatch in {name}"
        for k in ("g0", "g_sig", "g_noise"):
            np.testing.assert_allclose(gain_t[k].numpy(), gain_np[k], rtol=1e-6, atol=1e-6, err_msg=f"diag {k} mismatch in {name}")

    # Verify negative preservation in very_dark case.
    vd_p = normalize_packed(torch.from_numpy(cases["very_dark"]["dn_packed"]))
    vd_g = estimate_gain(vd_p, CANON_WB_G_NORM)
    vd_out = apply_contract(vd_p, CANON_WB_G_NORM, vd_g["g0"])
    assert (vd_out < 0).any()

    # Verify batched == unbatched.
    batch_dn = torch.stack([torch.from_numpy(cases[k]["dn_packed"]) for k in ("bright", "dark", "zeros")])
    batch_p = normalize_packed(batch_dn)
    batch_g = estimate_gain(batch_p, CANON_WB_G_NORM)
    batch_out = apply_contract(batch_p, CANON_WB_G_NORM, batch_g["g0"])
    for idx, name in enumerate(("bright", "dark", "zeros")):
        single_p = batch_p[idx]
        single_g = estimate_gain(single_p, CANON_WB_G_NORM)
        single_out = apply_contract(single_p, CANON_WB_G_NORM, single_g["g0"])
        torch.testing.assert_close(batch_out[idx], single_out, atol=1e-6, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_contract_gpu_overhead_under_1ms():
    device = torch.device("cuda:0")
    from rawfeat.sensor import pack_student

    bayer = torch.full((1, 480, 640), BLACK_LEVEL + 50.0, device=device)
    bayer += torch.randn_like(bayer) * 5.0
    for _ in range(20):
        contract_from_bayer(bayer)
        pack_student(bayer)
    torch.cuda.synchronize(device)
    contract_ms, pack_ms = [], []
    for _ in range(100):
        s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s1.record()
        contract_from_bayer(bayer)
        e1.record()
        e1.synchronize()
        contract_ms.append(s1.elapsed_time(e1))

        s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s2.record()
        pack_student(bayer)
        e2.record()
        e2.synchronize()
        pack_ms.append(s2.elapsed_time(e2))
    extra_ms = float(np.median(contract_ms) - np.median(pack_ms))
    assert extra_ms < 1.0


@pytest.mark.skipif(not ELD_PROFILE.is_file() or not torch.cuda.is_available(), reason="CUDA and ELD asset required")
def test_checkpoint_records_contract_and_generator_batch():
    config = load_config("configs/ablation_v4_expN_contract_30k.yaml")
    model = RawFeatureExtractor(bn_momentum=0.01)
    opt = make_optimizer(model, config)
    ckpt = build_checkpoint(model, opt, config, 1, {"det": None, "geometry": None}, 0)
    assert "contract" in ckpt
    assert ckpt["contract"]["constants"] == CONTRACT_V1
    req, _ = training_request([Path("a.jpg")], 42, 0, 0, config)
    assert req.contract_ref in (0, 1)
    gen = PairGenerator(CanonELD(ELD_PROFILE), torch.device("cuda:0"), input_contract="v1")
    assert gen.dark_raw is True
    gen_f = PairGenerator(CanonELD(ELD_PROFILE), torch.device("cuda:0"), eld_black_level_fix=True)
    assert gen_f.dark_raw is False
    assert gen_f.eld_black_level_fix is True
    with pytest.raises(ValueError, match="cannot be combined"):
        PairGenerator(CanonELD(ELD_PROFILE), torch.device("cuda:0"), input_contract="v1", eld_black_level_fix=True)
