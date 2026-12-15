"""Tests for RepVGG/RawFeatureExtractor, v1-v4 checkpoint loading, fusion, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from rawfeat.export import assert_deployment_structure, deployment_structure, export_deployment
from rawfeat.model import RawFeatureExtractor, configure_fp32, load_model


V4_CKPT = Path("weights/v4/checkpoint_step_100000.pt")
V4_DEPLOY_PT = Path("weights/v4/deployment_step_100000.pt")
V4_DEPLOY_ONNX = Path("weights/v4/deployment_step_100000.onnx")
V3_CKPT = Path("weights/v3/checkpoint_step_100000.pt")


def test_model_forward_and_deploy_fusion_dual_and_none() -> None:
    configure_fp32()
    torch.manual_seed(0)
    for mode in ("dual", "none"):
        model = RawFeatureExtractor(auxiliary=True, deploy=False, s2_skip_mode=mode).eval()
        # Populate non-trivial BN stats
        x = torch.randn(2, 4, 48, 64)
        model.train()
        _ = model(x)
        model.eval()
        out_train = model(x)
        assert out_train["logits"].shape == (2, 65, 12, 16)
        assert out_train["descriptors"].shape == (2, 128, 12, 16)
        assert out_train["gray"].shape == (2, 1, 96, 128)
        norms = out_train["descriptors"].norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)

        deployed = model.deploy_copy()
        struct = assert_deployment_structure(deployed)
        assert struct["fused_block_count"] == 11
        assert struct["residual_bn_count"] == 0
        assert struct["gray_modules"] == []
        assert len(struct["fused_s2_skips"]) == (2 if mode == "dual" else 0)

        out_deploy = deployed(x)
        assert "gray" not in out_deploy
        torch.testing.assert_close(out_train["logits"], out_deploy["logits"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_train["descriptors"], out_deploy["descriptors"], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not V4_CKPT.is_file(), reason="released V4 checkpoint not present")
def test_load_v4_and_v3_weights_and_reexport_onnx(tmp_path: Path) -> None:
    configure_fp32()
    m_ckpt = load_model(V4_CKPT, device="cpu", deploy=False)
    m_deploy = load_model(V4_DEPLOY_PT, device="cpu")
    assert m_ckpt.s2_skip_mode == "dual"
    assert m_deploy.s2_skip_mode == "dual"
    assert deployment_structure(m_deploy)["parameter_count"] == 632_161

    if V3_CKPT.is_file():
        m_v3 = load_model(V3_CKPT, device="cpu")
        assert m_v3.s2_skip_mode == "none"

    x = torch.randn(1, 4, 240, 320, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        y_ckpt = m_ckpt(x)
        y_deploy = m_deploy(x)
    torch.testing.assert_close(y_ckpt["logits"], y_deploy["logits"], atol=5e-5, rtol=1e-4)
    torch.testing.assert_close(y_ckpt["descriptors"], y_deploy["descriptors"], atol=1e-5, rtol=1e-4)

    out_dir = tmp_path / "deploy_v4"
    report = export_deployment(V4_CKPT, out_dir, device="cpu", validate=True, overwrite=True)
    assert report["structure"]["is_deployed"] is True
    assert report["onnx"]["validation"]["graph"]["checked"] is True
    assert report["onnx"]["validation"]["runtime"]["checked"] is True
    assert (out_dir / "deployment.pt").is_file()
    assert (out_dir / "deployment.onnx").is_file()
    assert (out_dir / "contract_v1.json").is_file()

    if V4_DEPLOY_ONNX.is_file():
        sess_ref = ort.InferenceSession(str(V4_DEPLOY_ONNX), providers=["CPUExecutionProvider"])
        sess_new = ort.InferenceSession(str(out_dir / "deployment.onnx"), providers=["CPUExecutionProvider"])
        inp = {"packed": x.numpy()}
        ref_l, ref_d = sess_ref.run(["logits", "descriptors"], inp)
        new_l, new_d = sess_new.run(["logits", "descriptors"], inp)
        assert float(np.max(np.abs(ref_l - new_l))) <= 1e-5
        assert float(np.max(np.abs(ref_d - new_d))) <= 1e-5


def test_silu_activation_replaces_all_relu_and_exports_onnx(tmp_path: Path) -> None:
    configure_fp32()
    torch.manual_seed(42)
    model = RawFeatureExtractor(auxiliary=True, deploy=False, s2_skip_mode="dual", activation="silu")
    relu_mods = [m for m in model.modules() if isinstance(m, torch.nn.ReLU)]
    silu_mods = [m for m in model.modules() if isinstance(m, torch.nn.SiLU)]
    assert len(relu_mods) == 0
    assert len(silu_mods) == 12  # 11 RepVGG blocks + 1 gray_conv

    x = torch.randn(2, 4, 48, 64)
    model.train()
    _ = model(x)
    model.eval()
    out_train = model(x)

    # Same weights with ReLU must produce different outputs
    relu_model = RawFeatureExtractor(auxiliary=True, deploy=False, s2_skip_mode="dual", activation="relu")
    relu_model.load_state_dict(model.state_dict(), strict=True)
    relu_model.eval()
    out_relu = relu_model(x)
    assert float((out_train["logits"] - out_relu["logits"]).abs().max().item()) > 1e-2

    deployed = model.deploy_copy()
    assert len([m for m in deployed.modules() if isinstance(m, torch.nn.ReLU)]) == 0
    assert len([m for m in deployed.modules() if isinstance(m, torch.nn.SiLU)]) == 11
    struct = assert_deployment_structure(deployed)
    assert struct["activation"] == "silu"
    assert struct["parameter_count"] == 632_161

    out_deploy = deployed(x)
    torch.testing.assert_close(out_train["logits"], out_deploy["logits"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_train["descriptors"], out_deploy["descriptors"], atol=1e-4, rtol=1e-4)

    ckpt_path = tmp_path / "silu_ckpt.pt"
    torch.save(
        {"student": model.state_dict(), "config": {"s2_skip_mode": "dual", "activation": "silu"}, "step": 10},
        ckpt_path,
    )
    reloaded_ckpt = load_model(ckpt_path, device="cpu", deploy=False)
    assert reloaded_ckpt.activation == "silu"
    out_reloaded_ckpt = reloaded_ckpt(x)
    torch.testing.assert_close(out_train["logits"], out_reloaded_ckpt["logits"], atol=0, rtol=0)

    out_dir = tmp_path / "deploy_silu"
    report = export_deployment(ckpt_path, out_dir, device="cpu", validate=True, overwrite=True)
    assert report["metadata"]["activation"] == "silu"
    assert report["structure"]["activation"] == "silu"
    assert report["onnx"]["validation"]["graph"]["checked"] is True
    assert report["onnx"]["validation"]["runtime"]["checked"] is True

    reloaded_deploy = load_model(out_dir / "deployment.pt", device="cpu")
    assert reloaded_deploy.activation == "silu"
    assert len([m for m in reloaded_deploy.modules() if isinstance(m, torch.nn.SiLU)]) == 11
    out_reloaded_deploy = reloaded_deploy(x)
    torch.testing.assert_close(out_deploy["logits"], out_reloaded_deploy["logits"], atol=0, rtol=0)
    torch.testing.assert_close(out_deploy["descriptors"], out_reloaded_deploy["descriptors"], atol=0, rtol=0)


@pytest.mark.skipif(
    not Path("weights/v6/deployment_step_090000.pt").is_file(),
    reason="released V6 weights not present",
)
def test_load_v6_released_silu_weights_and_onnx() -> None:
    configure_fp32()
    m_v6 = load_model("weights/v6/deployment_step_090000.pt", device="cpu")
    assert m_v6.activation == "silu"
    assert m_v6.s2_skip_mode == "dual"
    assert deployment_structure(m_v6)["parameter_count"] == 632_161

    x = torch.randn(1, 4, 240, 320, generator=torch.Generator().manual_seed(11))
    with torch.inference_mode():
        y_pt = m_v6(x)
    sess = ort.InferenceSession("weights/v6/deployment_step_090000.onnx", providers=["CPUExecutionProvider"])
    l_ort, d_ort = sess.run(["logits", "descriptors"], {"packed": x.numpy()})
    assert float(np.max(np.abs(y_pt["logits"].numpy() - l_ort))) <= 2e-5
    assert float(np.max(np.abs(y_pt["descriptors"].numpy() - d_ort))) <= 5e-6


