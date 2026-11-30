from pathlib import Path

import numpy as np
import pytest
import torch

from rawfeat.noise import CanonELD
from rawfeat.sensor import (
    BLACK_LEVEL,
    CANON_BLUE_GAIN,
    CANON_RED_GAIN,
    SIGNAL_RANGE,
    WHITE_BALANCE,
    apply_ccm,
    canon_rgb2cam,
    clean_gray,
    gamma_expansion,
    inverse_smoothstep,
    pack_student,
    safe_invert_gains,
    sample_bayer,
    sample_rgb_gain,
    unprocess_to_sensor_rgb,
)

ELD_PROFILE = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


def test_unprocessing_math_and_canon_wb_closure():
    # inverse_smoothstep is the exact inverse of smoothstep(y) = 3y^2 - 2y^3 on [0, 1].
    y = torch.linspace(0.0, 1.0, 21)
    smoothstep = 3 * y.square() - 2 * y.pow(3)
    torch.testing.assert_close(inverse_smoothstep(smoothstep), y, atol=1e-5, rtol=1e-5)

    # Row-normalized Canon EOS 5D4 rgb2cam maps neutral gray to neutral gray.
    ccm = canon_rgb2cam()
    torch.testing.assert_close(ccm.sum(dim=-1), torch.ones(3), atol=1e-6, rtol=0)
    assert (ccm > 0).all()

    neutral = torch.full((1, 3, 4, 4), 0.5)
    torch.testing.assert_close(apply_ccm(neutral, ccm), neutral, atol=1e-5, rtol=1e-5)

    # Unsaturated neutral gray -> safe_invert_gains -> pack_student recovers neutral R=G1=G2=B.
    sensor = unprocess_to_sensor_rgb(neutral, rgb_gain=1.0)
    assert sensor.min() >= BLACK_LEVEL
    assert sensor.max() <= BLACK_LEVEL + SIGNAL_RANGE
    bayer = sample_bayer(sensor)
    packed = pack_student(bayer)
    assert packed.shape == (1, 4, 2, 2)
    torch.testing.assert_close(packed[:, 0], packed[:, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(packed[:, 1], packed[:, 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(packed[:, 1], packed[:, 3], atol=1e-5, rtol=1e-5)

    # Highlight protection keeps saturated white near (1, 1, 1) instead of turning green.
    white = torch.ones((1, 3, 4, 4))
    unprocessed_white = safe_invert_gains(white, rgb_gain=1.0, red_gain=CANON_RED_GAIN, blue_gain=CANON_BLUE_GAIN)
    torch.testing.assert_close(unprocessed_white, white, atol=1e-6, rtol=0)

    # Clean gray matches exact linear WB luminance formula.
    assert clean_gray(sensor).shape == (1, 1, 4, 4)
    reference = ((sensor - BLACK_LEVEL) / SIGNAL_RANGE) * sensor.new_tensor(
        (WHITE_BALANCE[0], WHITE_BALANCE[1], WHITE_BALANCE[3])
    )[None, :, None, None]
    expected = (reference * sensor.new_tensor((0.299, 0.587, 0.114))[None, :, None, None]).sum(1, keepdim=True)
    torch.testing.assert_close(clean_gray(sensor), expected)


def test_sample_rgb_gain_is_deterministic_and_bounded():
    a = sample_rgb_gain(12345)
    b = sample_rgb_gain(12345)
    assert a == b
    samples = [sample_rgb_gain(i) for i in range(1000)]
    assert min(samples) >= 1.0 / 1.2 - 1e-9
    assert max(samples) <= 1.0 / 0.4 + 1e-9
    assert 1.15 < float(np.mean(samples)) < 1.35


@pytest.mark.skipif(not ELD_PROFILE.is_file(), reason="ELD calibration asset not fetched")
def test_noise_is_seeded_and_preserves_negative_values():
    eld = CanonELD(ELD_PROFILE)
    clean = torch.full((32, 32), BLACK_LEVEL)
    a = eld.apply(clean, 100.0, 11)
    b = eld.apply(clean, 100.0, 11)
    torch.testing.assert_close(a, b)
    assert np.isfinite(a.numpy()).all()
    assert (pack_student(a[None]) < 0).any()


@pytest.mark.skipif(not ELD_PROFILE.is_file(), reason="ELD calibration asset not fetched")
def test_quantization_uses_one_dn_before_student_normalization(monkeypatch):
    eld = CanonELD(ELD_PROFILE)
    monkeypatch.setattr(eld, "_scale", lambda parameters, log_k, rng: 0.0)
    monkeypatch.setattr(torch, "poisson", lambda rate, generator: rate)
    clean = torch.full((128, 128), BLACK_LEVEL)
    noisy = eld.apply(clean, 1.0, 42)
    quant = noisy - clean
    assert 0.49 < float(quant.abs().max()) <= 0.5
    assert 0.28 < float(quant.std()) < 0.30
    packed = pack_student(noisy[None])
    expected_std = torch.tensor(WHITE_BALANCE) / (np.sqrt(12) * SIGNAL_RANGE)
    torch.testing.assert_close(packed[0].flatten(1).std(dim=1), expected_std, rtol=0.04, atol=0)


@pytest.mark.skipif(
    not ELD_PROFILE.is_file() or not torch.cuda.is_available(),
    reason="CUDA and ELD calibration asset required",
)
def test_cuda_noise_terms_do_not_share_poisson_random_numbers(monkeypatch):
    eld = CanonELD(ELD_PROFILE)
    clean = torch.full((512, 512), BLACK_LEVEL, device="cuda:0")
    full = (eld.apply(clean, 100.0, 11) - clean).double()
    sample_scale = eld._scale
    monkeypatch.setattr(eld, "_scale", lambda parameters, log_k, rng: sample_scale(parameters, log_k, rng) * 0)
    shot_quant = (eld.apply(clean, 100.0, 11) - clean).double()
    read_row = full - shot_quant
    correlation = torch.corrcoef(torch.stack((shot_quant.flatten(), read_row.flatten())))[0, 1]
    assert abs(float(correlation)) < 0.01
