import math

import pytest
import torch

from rawfeat.config import load_config
from rawfeat.model import RawFeatureExtractor, configure_fp32
from rawfeat.muon import MoonlightMuon
from rawfeat.train import build_checkpoint, load_resume_checkpoint, make_optimizer, set_training_mode


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("shape", [(8, 8, 3, 3), (16, 8, 1, 1)])
def test_moonlight_update(shape):
    configure_fp32()
    p = torch.nn.Parameter(torch.randn(shape, device="cuda"))
    opt = MoonlightMuon([p], lr=0.01, weight_decay=0.1)
    expected = p.detach().clone()
    buf = torch.zeros_like(p)
    for _ in range(2):
        p.grad = torch.randn_like(p)
        buf = 0.95 * buf + p.grad
        x = (p.grad + 0.95 * buf).flatten(1)
        rows, cols = x.shape
        if rows > cols:
            x = x.T
        x = x / (x.norm() + 1e-7)
        for _ in range(5):
            a = x @ x.T
            x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
        update = (x.T if rows > cols else x).reshape_as(p)
        expected = 0.999 * expected - 0.002 * math.sqrt(max(rows, cols)) * update
        opt.step()
        torch.testing.assert_close(p, expected, atol=1e-6, rtol=1e-6)
    assert opt.state[p]["step"] == 2


def test_muon_groups_freeze_resume(tmp_path):
    configure_fp32()
    cfg = load_config("configs/v7.yaml")
    base = load_config("configs/v6.yaml")
    assert {k for k in cfg if cfg[k] != base[k]} == {"optimizer", "output"}
    cfg["schedule"].update(detection_updates=1, descriptor_warmup=1)
    model = RawFeatureExtractor(activation="silu").cuda()
    opt = make_optimizer(model, cfg)
    groups = [group["params"] for group in opt.param_groups]
    assert [sum(p.numel() for p in group) for group in groups] == [680064, 25760, 4773]
    assert sum(map(len, groups)) == len(set(model.parameters()))
    assert set().union(*groups) == set(model.parameters())

    def advance(net, optimizer, step):
        set_training_mode(net, cfg, step)
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = 3e-4
        for p in net.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        optimizer.step()

    advance(model, opt, 0)
    backbone = model.stage2[0].conv3[0].weight
    before = backbone.detach().clone()
    advance(model, opt, 1)
    assert torch.equal(backbone, before)
    assert opt.muon.state[backbone]["step"] == 1
    path = tmp_path / "state.pt"
    torch.save(build_checkpoint(model, opt, cfg, 2, None, 0, device="cuda:0"), path)
    advance(model, opt, 2)
    other = RawFeatureExtractor(activation="silu").cuda()
    adamw = make_optimizer(other, base)
    assert isinstance(adamw, torch.optim.AdamW)
    with pytest.raises(RuntimeError, match="optimizer"):
        load_resume_checkpoint(path, other, adamw, dict(cfg, optimizer="adamw"), device="cuda:0")
    restored = make_optimizer(other, cfg)
    load_resume_checkpoint(path, other, restored, cfg, device="cuda:0")
    advance(other, restored, 2)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(a, b)
