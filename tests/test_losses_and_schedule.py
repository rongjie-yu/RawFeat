"""Tests for V4 losses, 3-stage training schedule, and clean V4 config validation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from rawfeat.config import load_config
from rawfeat.losses import detection_loss, gray_loss_v3, matching_loss, pair_losses
from rawfeat.schedules import update_schedule


def test_v4_and_smoke_configs_load() -> None:
    v4 = load_config("configs/v4.yaml")
    assert v4["mode"] == "formal"
    assert v4["s2_skip_mode"] == "dual"
    assert v4["schedule"]["updates"] == 100000
    assert v4["hdr_prob"] == 0.30 and v4["hdr_glare_cap"] == 2.5 and v4["student_soft_knee"] == 0.35
    assert v4["wb_random_prob"] == 0.35

    smoke = load_config("configs/smoke.yaml")
    assert smoke["mode"] == "smoke"
    assert smoke["schedule"]["updates"] == 20


def test_config_rejects_legacy_unknown_keys(tmp_path: Path) -> None:
    cfg = Path("configs/smoke.yaml").read_text() + "recalibrate_bn_pairs: 512\n"
    bad = tmp_path / "bad.yaml"
    bad.write_text(cfg)
    with pytest.raises(ValueError, match="schema mismatch"):
        load_config(bad)


def test_v4_three_stage_schedule() -> None:
    sched_cfg = load_config("configs/v4.yaml")["schedule"]
    s0 = update_schedule(0, sched_cfg)
    assert s0["phase"] == "A" and not s0["backbone_frozen"] and s0["matching_weight"] == 0.0
    assert math.isclose(s0["lr"], sched_cfg["lr_initial"])
    assert math.isclose(s0["gray_weight"], sched_cfg["gray_weight_initial"])

    # Phase B1: steps 25000..27999 (k = 25001..28000) -> frozen backbone, match_w = 1.0
    sb1 = update_schedule(25000, sched_cfg)
    assert sb1["phase"] == "B" and sb1["backbone_frozen"] and sb1["matching_weight"] == 1.0

    # Phase B2: step 28000 (k = 28001) -> unfrozen, ramp from 1/4000 * 0.8
    sb2 = update_schedule(28000, sched_cfg)
    assert sb2["phase"] == "B" and not sb2["backbone_frozen"]
    assert math.isclose(sb2["matching_weight"], 0.8 / 4000.0)

    # Phase C end: step 99999 (k = 100000) -> lr == lr_min, match_w == 0.8, ratio_limit == 100
    sc_end = update_schedule(99999, sched_cfg)
    assert sc_end["phase"] == "C" and not sc_end["backbone_frozen"]
    assert math.isclose(sc_end["lr"], sched_cfg["lr_min"], rel_tol=1e-6)
    assert math.isclose(sc_end["matching_weight"], 0.8)
    assert math.isclose(sc_end["ratio_limit"], 100.0, rel_tol=1e-6)


def test_losses_gradients_and_backbone_frozen_behavior() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 65, 8, 8, requires_grad=True)
    teacher = torch.randn(2, 65, 8, 8)
    desc = torch.nn.functional.normalize(torch.randn(2, 128, 8, 8, requires_grad=True), dim=1)
    gray_pred = torch.rand(2, 1, 64, 64, requires_grad=True)
    gray_tgt = torch.rand(2, 1, 64, 64)
    valid_cells = torch.ones(2, 8, 8, dtype=torch.bool)
    valid_pixels = torch.ones(2, 1, 64, 64, dtype=torch.bool)
    pts = torch.tensor([[10.0, 10.0], [20.0, 30.0], [40.0, 20.0], [50.0, 50.0]])

    assert detection_loss(logits, teacher, valid_cells).item() >= 0.0
    assert gray_loss_v3(gray_pred, gray_tgt, valid_pixels, [1.0, 64.0]).item() > 0.0
    assert matching_loss(desc[0], desc[1], pts, pts, 64, 64).item() > 0.0

    # Frozen backbone (Phase B1): total == matching_weight * match
    student = {"logits": logits, "descriptors": desc, "gray": gray_pred}
    out_b1 = pair_losses(
        student, teacher, valid_cells, gray_tgt, valid_pixels, [(pts, pts)], 1.0,
        gray_weight=2.5, ratios=[4.0, 4.0], backbone_frozen=True,
    )
    torch.testing.assert_close(out_b1["total"], out_b1["match"])

    # Phase C: total == det + gray_weight * gray + match_weight * match
    out_c = pair_losses(
        student, teacher, valid_cells, gray_tgt, valid_pixels, [(pts, pts)], 0.8,
        gray_weight=2.5, ratios=[4.0, 4.0], backbone_frozen=False,
    )
    expected = out_c["det"] + 2.5 * out_c["gray"] + 0.8 * out_c["match"]
    torch.testing.assert_close(out_c["total"], expected)
    out_c["total"].backward()
    assert logits.grad is not None and gray_pred.grad is not None
