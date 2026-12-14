"""Regression coverage for the V4 sampling and descriptor distillation paths."""

import copy
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from rawfeat.checkpoint import core_training_contract
from rawfeat.config import load_config
from rawfeat.data import PairRequest
from rawfeat.losses import descriptor_distill_loss
from rawfeat.model import RawFeatureExtractor
from rawfeat.schedules import distill_coefficient, ratio_limit, sample_ratio, update_schedule
from rawfeat.sensor import sample_rgb_gain
from rawfeat.training import clean_descriptor_targets, set_training_mode, training_request


def legacy_request(paths, seed, sample_number, step, config):
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_number]))
    image = str(paths[int(rng.integers(len(paths)))])
    values = rng.integers(0, 2**31 - 1, size=8).tolist()
    ratio_a = sample_ratio(step, float(rng.random()), config["schedule"])
    ratio_b = sample_ratio(step, float(rng.random()), config["schedule"])
    if config.get("independent_rgb_gain", False):
        gain_seeds = np.random.SeedSequence([values[7], 1]).generate_state(2, dtype=np.uint32)
        ga, gb = [
            sample_rgb_gain(int(s), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
            for s in gain_seeds
        ]
        return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=ga, rgb_gain_b=gb), values[6]
    return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=sample_rgb_gain(values[7])), values[6]


@pytest.mark.parametrize("independent_gain", [False, True])
def test_disabled_joint_sampling_matches_legacy(independent_gain):
    config = load_config("configs/ablation_v3_run2_30k.yaml")
    config["independent_rgb_gain"] = independent_gain
    paths = [Path("a.jpg"), Path("b.jpg"), Path("c.jpg")]
    for step in (0, 3999, 7999, 29999):
        for cursor in range(16):
            assert training_request(paths, 42, cursor, step, config) == legacy_request(paths, 42, cursor, step, config)


def test_joint_sampling_distribution():
    config = load_config("configs/ablation_v4_expA_highnoise_30k.yaml")
    schedule = config["schedule"]
    paths = [Path("a.jpg")]
    with patch("rawfeat.training.ratio_limit", return_value=32.0):
        for cursor in range(64):
            args = paths, 42, cursor, 5500, config
            assert training_request(*args) == legacy_request(*args)
    step = 29999
    assert ratio_limit(step, schedule) == pytest.approx(100.0)
    minima = []
    for cursor in range(12_000):
        request, _ = training_request(paths, 42, cursor, step, config)
        minima.append(min(request.ratio_a, request.ratio_b))
    minima = np.asarray(minima)
    for threshold in (32.0, 64.0):
        tail = math.log(100.0 / threshold)
        expected = 0.8 * (tail / math.log(100.0))**2 + 0.2 * (tail / math.log(100.0 / 32.0))**2
        assert np.mean(minima >= threshold) == pytest.approx(expected, abs=0.012)


def test_distill_schedule_and_legacy_checkpoint_contract():
    config = load_config("configs/ablation_v4_expB_distill_30k.yaml")
    schedule = config["schedule"]
    for step, expected in ((0, 0), (9999, 0), (10000, 0), (11999, 0), (12000, 0.00025),
                           (12999, 0.25), (13999, 0.5), (14000, 0.5), (29999, 0.5)):
        assert distill_coefficient(step, schedule) == expected
        assert update_schedule(step, schedule)["distill_weight"] == expected
    default = load_config("configs/ablation_v3_run2_30k.yaml")
    old = copy.deepcopy(default)
    del old["schedule"]["desc_distill_weight_max"]
    del old["joint_high_noise_prob"], old["joint_high_noise_min"]
    assert distill_coefficient(29999, old["schedule"]) == 0.0
    assert core_training_contract(old) == core_training_contract(default)


def test_descriptor_distill_loss_masks_weights_and_detaches():
    student = torch.zeros(2, 128, 2, 2)
    student[:, 0] = 1
    student.requires_grad_()
    opposite = (-student).detach().requires_grad_()
    valid = torch.ones(2, 2, 2, dtype=torch.bool)
    valid[:, 0, 0] = False
    opposite.data[:, 0, 0, 0] = 1
    assert descriptor_distill_loss(student, opposite, valid, [1.0, 1.0]).item() == 0
    assert descriptor_distill_loss(student, student, valid, [100.0, 100.0]).item() == 0
    loss = descriptor_distill_loss(student, opposite, valid, [100.0, 100.0])
    assert loss.item() == 2
    assert descriptor_distill_loss(student, opposite, valid, [1.0, 10.0]).item() == pytest.approx(0.5)
    loss.backward()
    assert opposite.grad is None
    assert student.grad[:, :, 0, 0].count_nonzero().item() == 0
    assert student.grad.count_nonzero().item() == 6


def test_clean_descriptor_forward_preserves_bn_and_modes():
    config = load_config("configs/ablation_v4_expB_distill_30k.yaml")
    model = RawFeatureExtractor(bn_momentum=0.01)
    set_training_mode(model, config, 12000)
    # Check mixed module modes as well as the normal B2 training path.
    next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d)).eval()
    packed = torch.rand(2, 4, 16, 16)
    noisy = model(packed, compute_descriptors=True)["descriptors"]
    bn_names = ("running_mean", "running_var", "num_batches_tracked")
    before = [(m, {k: getattr(m, k).clone() for k in bn_names})
              for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    modes = [m.training for m in model.modules()]

    def check_eval(module, _args):
        assert not any(m.training for m in module.modules())
        assert not torch.is_grad_enabled()

    with model.register_forward_pre_hook(check_eval):
        target = clean_descriptor_targets(model, packed)
    assert target.shape == noisy.shape
    assert not target.requires_grad
    assert [m.training for m in model.modules()] == modes
    for module, buffers in before:
        for name, value in buffers.items():
            actual = getattr(module, name)
            assert torch.equal(actual.reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8))
    (noisy - target).square().mean().backward()
    assert any(p.grad is not None for p in model.parameters())
