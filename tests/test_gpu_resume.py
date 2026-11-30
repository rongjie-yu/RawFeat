"""Tests for the device-portable v2 checkpoint and resume system."""

import copy

import pytest
import torch

from rawfeat.checkpoint import (
    CHECKPOINT_FORMAT,
    build_checkpoint,
    link_checkpoint,
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
)
from rawfeat.config import load_config
from rawfeat.model import RawFeatureExtractor
from rawfeat.training import make_optimizer


def test_resume_allows_non_contract_changes_and_cross_device(tmp_path):
    config = load_config("configs/smoke.yaml")
    model = RawFeatureExtractor()
    optimizer = make_optimizer(model, config)
    step = 299
    for name, parameter in model.named_parameters():
        if not name.startswith("descriptor."):
            optimizer.state[parameter] = {
                "step": torch.tensor(float(step)),
                "exp_avg": torch.ones_like(parameter) * 0.01,
                "exp_avg_sq": torch.ones_like(parameter) * 0.001,
            }
    payload = build_checkpoint(model, optimizer, config, step, {"det": 0.2, "geometry": None}, 3)
    assert payload["format"] == CHECKPOINT_FORMAT
    ckpt = tmp_path / "checkpoint_step_000299.pt"
    save_checkpoint(ckpt, payload)
    link_checkpoint(tmp_path, "latest.pt", ckpt)

    # Auto-resume resolves latest.pt cleanly.
    assert resolve_resume_path("auto", tmp_path) == ckpt.resolve()

    # Changing non-contract fields (output dir, device, intervals, paths) must be allowed.
    moved = copy.deepcopy(config)
    moved["output"] = "/another/machine/output"
    moved["device"] = "cuda:3"
    moved["log_interval"] = 5
    moved["coco_root"] = "/another/path/coco"

    restored = RawFeatureExtractor()
    restored_opt = make_optimizer(restored, moved)
    loaded = load_checkpoint(ckpt, restored, restored_opt, moved, device="cpu")
    assert loaded["step"] == step
    assert loaded["best"] == {"det": 0.2, "geometry": None}
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in payload["student"].items())
    for name, parameter in restored.named_parameters():
        if name.startswith("descriptor."):
            assert not restored_opt.state[parameter]
        else:
            assert int(restored_opt.state[parameter]["step"]) == step


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(seed=99),
        lambda c: c.update(batch_pairs=2),
        lambda c: c["schedule"].update(updates=1000),
        lambda c: c["schedule"].update(detection_updates=100),
    ],
)
def test_resume_rejects_core_training_contract_mismatch(tmp_path, mutate):
    config = load_config("configs/smoke.yaml")
    model = RawFeatureExtractor()
    optimizer = make_optimizer(model, config)
    ckpt = tmp_path / "state.pt"
    save_checkpoint(ckpt, build_checkpoint(model, optimizer, config, 0, {"det": None, "geometry": None}, 0))

    changed = copy.deepcopy(config)
    mutate(changed)
    with pytest.raises(RuntimeError, match="training config mismatch"):
        load_checkpoint(ckpt, RawFeatureExtractor(), make_optimizer(RawFeatureExtractor(), changed), changed)


def test_resolve_resume_auto_fails_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="auto-resume"):
        resolve_resume_path("auto", tmp_path)
