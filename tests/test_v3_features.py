"""Unit tests for V3 training schedule (Phase B1 frozen warmup), BN momentum, gray_v3, and v3b data."""

import copy
from pathlib import Path

import pytest
import torch

from rawfeat.checkpoint import build_checkpoint, load_checkpoint, save_checkpoint
from rawfeat.config import load_config
from rawfeat.losses import pair_losses
from rawfeat.model import RawFeatureExtractor
from rawfeat.schedules import backbone_frozen, gray_coefficient, learning_rate, matching_coefficient, phase, update_schedule
from rawfeat.training import make_optimizer, set_training_mode, training_request


def test_ablation_configs_load_cleanly():
    for name in ("ablation_v3_run0_30k", "ablation_v3_run1_30k", "ablation_v3_run2_30k"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg["schedule"]["updates"] == 30000


def test_v3_schedule_and_frozen_backbone_warmup():
    cfg = load_config("configs/ablation_v3_run1_30k.yaml")
    s = cfg["schedule"]
    # Phase A: 1..10000
    assert phase(0, s) == "A" and not backbone_frozen(0, s) and matching_coefficient(0, s) == 0.0
    assert gray_coefficient(0, s) == pytest.approx(0.1)
    assert gray_coefficient(1999, s) == pytest.approx(2.5)
    assert gray_coefficient(5000, s) == pytest.approx(2.5)
    assert phase(9999, s) == "A" and not backbone_frozen(9999, s)
    # Phase B1 (frozen backbone): 10001..12000
    assert phase(10000, s) == "B" and backbone_frozen(10000, s) and matching_coefficient(10000, s) == 1.0
    assert learning_rate(10000, s) == pytest.approx(3e-4)
    assert phase(11999, s) == "B" and backbone_frozen(11999, s) and learning_rate(11999, s) == pytest.approx(3e-4)
    # Phase B2 (ramp): 12001..14000
    assert phase(12000, s) == "B" and not backbone_frozen(12000, s)
    assert matching_coefficient(12000, s) == pytest.approx(0.4 / 2000)
    assert matching_coefficient(13999, s) == pytest.approx(0.4)
    assert learning_rate(12000, s) < 3e-4
    # Phase C: 14001..30000
    assert phase(14000, s) == "C" and matching_coefficient(14000, s) == pytest.approx(0.4)
    assert learning_rate(29999, s) == pytest.approx(3e-6)


def test_frozen_backbone_step_updates_only_descriptor_and_checkpoint_roundtrip(tmp_path):
    cfg = load_config("configs/ablation_v3_run1_30k.yaml")
    model = RawFeatureExtractor(bn_momentum=cfg["bn_momentum"])
    assert model.stage1[0].conv3[1].momentum == pytest.approx(0.01)
    opt = make_optimizer(model, cfg)

    # Step in Phase B1 (step=10000 -> backbone frozen, descriptor active)
    set_training_mode(model, cfg, 10000)
    assert not model.stage1.training and model.descriptor.training
    assert not any(p.requires_grad for p in model.stage1.parameters())
    assert all(p.requires_grad for p in model.descriptor.parameters())
    before_s1 = copy.deepcopy(model.stage1.state_dict())

    x = torch.randn(4, 4, 16, 16)
    teacher = torch.randn(4, 65, 4, 4)
    cells = torch.ones(4, 4, 4, dtype=torch.bool)
    gray = torch.rand(4, 1, 32, 32)
    pixels = torch.ones(4, 1, 32, 32, dtype=torch.bool)
    pts = torch.tensor([[8.0, 8.0], [16.0, 16.0], [24.0, 8.0], [8.0, 24.0]])
    corrs = [(pts, pts), (pts, pts)]
    sched = update_schedule(10000, cfg["schedule"])
    out = model(x, compute_descriptors=True)
    losses = pair_losses(
        out, teacher, cells, gray, pixels, corrs, sched["matching_weight"],
        gray_weight=sched["gray_weight"], gray_loss_type="v3", ratios=[1.0, 16.0, 64.0, 100.0],
        backbone_frozen=sched["backbone_frozen"],
    )
    losses["total"].backward()
    opt.step()
    assert all(torch.equal(v, model.stage1.state_dict()[k]) for k, v in before_s1.items())
    assert all(int(opt.state[p]["step"]) == 1 for p in model.descriptor.parameters())
    assert all(not opt.state[p] for p in model.stage1.parameters())

    # Checkpoint Adam step count verification across B1 boundary (step = 13000 -> desc=3000, others=11000)
    for name, p in model.named_parameters():
        cnt = 3000 if name.startswith("descriptor.") else 11000
        opt.state[p] = {"step": torch.tensor(float(cnt)), "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    payload = build_checkpoint(model, opt, cfg, 13000, {"det": None, "geometry": None}, 0)
    save_checkpoint(tmp_path / "b1.pt", payload)
    m2 = RawFeatureExtractor(bn_momentum=cfg["bn_momentum"])
    o2 = make_optimizer(m2, cfg)
    loaded = load_checkpoint(tmp_path / "b1.pt", m2, o2, cfg)
    assert loaded["step"] == 13000


def test_independent_rgb_gain_and_gray_v3_gradients():
    cfg = load_config("configs/ablation_v3_run2_30k.yaml")
    req, _ = training_request([Path("a.jpg"), Path("b.jpg")], 42, 10, 500, cfg)
    assert req.rgb_gain_b is not None and req.rgb_gain != req.rgb_gain_b

    model = RawFeatureExtractor(bn_momentum=cfg["bn_momentum"])
    x = torch.randn(4, 4, 16, 16)
    teacher = torch.randn(4, 65, 4, 4)
    cells = torch.ones(4, 4, 4, dtype=torch.bool)
    gray = torch.rand(4, 1, 32, 32)
    pixels = torch.ones(4, 1, 32, 32, dtype=torch.bool)
    out = model(x, compute_descriptors=False)
    losses = pair_losses(
        out, teacher, cells, gray, pixels, None, 0.0,
        gray_weight=2.5, gray_loss_type="v3", ratios=[1.0, 10.0, 50.0, 100.0],
    )
    assert torch.isfinite(losses["gray"]) and losses["gray"] > 0
    losses["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for n, p in model.named_parameters() if not n.startswith("descriptor."))
