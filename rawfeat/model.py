"""Three-stage RepVGG student network, deployment fusion, and universal checkpoint loading."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


DEPLOYMENT_FORMAT = "rawfeat.deployment.v1"
SUPPORTED_ACTIVATIONS = ("relu", "silu")


def _make_activation(activation: str) -> nn.Module:
    if activation == "relu":
        return nn.ReLU(inplace=False)
    if activation == "silu":
        return nn.SiLU(inplace=False)
    raise ValueError(f"unsupported activation: {activation!r}")


def configure_cpu_threads() -> None:
    """Apply multi-core CPU thread discipline to avoid BLAS/OpenMP/PyTorch oversubscription."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(min(8, max(1, (os.cpu_count() or 8) // 4)))


def configure_fp32() -> None:
    """Enforce strict FP32 execution (no TF32) for training, export, and evaluation."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class RepVGGBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        deploy: bool = False,
        bn_momentum: float = 0.01,
        activation: str = "relu",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.activation = activation
        self.act = _make_activation(activation)
        if deploy:
            self.fused = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=True)
        else:
            self.conv3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                nn.BatchNorm2d(out_channels, eps=1e-5, momentum=bn_momentum),
            )
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels, eps=1e-5, momentum=bn_momentum),
            )
            self.identity = (
                nn.BatchNorm2d(in_channels, eps=1e-5, momentum=bn_momentum)
                if in_channels == out_channels and stride == 1
                else None
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "fused"):
            return self.act(self.fused(x))
        branches = self.conv3(x) + self.conv1(x)
        if self.identity is not None:
            branches = branches + self.identity(x)
        return self.act(branches)

    @staticmethod
    def _fuse_conv_bn(branch: nn.Sequential) -> tuple[torch.Tensor, torch.Tensor]:
        conv, bn = branch
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        weight = conv.weight * scale[:, None, None, None]
        bias = bn.bias + (torch.zeros_like(bn.running_mean) - bn.running_mean) * scale
        return weight, bias

    def switch_to_deploy(self) -> None:
        if hasattr(self, "fused"):
            return
        if self.training:
            raise RuntimeError("RepVGG fusion requires eval mode and frozen BN statistics")
        kernel3, bias3 = self._fuse_conv_bn(self.conv3)
        kernel1, bias1 = self._fuse_conv_bn(self.conv1)
        kernel = kernel3 + F.pad(kernel1, (1, 1, 1, 1))
        bias = bias3 + bias1
        if self.identity is not None:
            identity = torch.zeros_like(kernel)
            indices = torch.arange(self.in_channels, device=kernel.device)
            identity[indices, indices, 1, 1] = 1
            scale = self.identity.weight / torch.sqrt(self.identity.running_var + self.identity.eps)
            kernel = kernel + identity * scale[:, None, None, None]
            bias = bias + self.identity.bias - self.identity.running_mean * scale
        fused = nn.Conv2d(self.in_channels, self.out_channels, 3, self.stride, 1, bias=True)
        fused = fused.to(device=kernel.device, dtype=kernel.dtype)
        fused.weight.data.copy_(kernel)
        fused.bias.data.copy_(bias)
        self.fused = fused
        del self.conv3, self.conv1, self.identity


class RawFeatureExtractor(nn.Module):
    """Input [N, 4, H/2, W/2]; outputs 65-ch detector logits and 128-ch unit descriptors at H/8."""

    def __init__(
        self,
        auxiliary: bool = True,
        deploy: bool = False,
        bn_momentum: float = 0.01,
        s2_skip_mode: str = "dual",
        activation: str = "relu",
    ):
        super().__init__()
        if s2_skip_mode not in ("none", "dual"):
            raise ValueError(f"unsupported s2_skip_mode: {s2_skip_mode!r}")
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"unsupported activation: {activation!r}")
        self.s2_skip_mode = s2_skip_mode
        self.activation = activation
        self.stage1 = nn.Sequential(
            RepVGGBlock(4, 24, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(24, 24, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
        )
        self.stage2 = nn.Sequential(
            RepVGGBlock(24, 48, 2, deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(48, 48, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(48, 48, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
        )
        self.stage3 = nn.Sequential(
            RepVGGBlock(48, 96, 2, deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(96, 96, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(96, 96, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            RepVGGBlock(96, 96, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
        )
        self.detector = nn.Sequential(
            RepVGGBlock(96, 128, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            nn.Conv2d(128, 65, 1),
        )
        self.descriptor = nn.Sequential(
            RepVGGBlock(96, 128, deploy=deploy, bn_momentum=bn_momentum, activation=activation),
            nn.Conv2d(128, 128, 1),
        )
        if s2_skip_mode == "dual":
            if deploy:
                self.detector_skip: nn.Module = nn.Conv2d(48 * 4, 96, kernel_size=1, stride=1, padding=0, bias=True)
                self.descriptor_skip: nn.Module = nn.Conv2d(48 * 4, 96, kernel_size=1, stride=1, padding=0, bias=True)
            else:
                self.detector_skip = nn.Sequential(
                    nn.Conv2d(48 * 4, 96, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(96, eps=1e-5, momentum=bn_momentum),
                )
                self.descriptor_skip = nn.Sequential(
                    nn.Conv2d(48 * 4, 96, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(96, eps=1e-5, momentum=bn_momentum),
                )
        self.auxiliary = auxiliary
        if auxiliary:
            self.gray_reduce = nn.Conv2d(48, 24, 1)
            self.gray_conv = nn.Sequential(nn.Conv2d(48, 24, 3, padding=1), _make_activation(activation))
            self.gray_output = nn.Conv2d(24, 4, 1)
        if not deploy:
            self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        final_layers = [self.detector[-1], self.descriptor[-1]]
        if self.auxiliary:
            final_layers.append(self.gray_output)
        for layer in final_layers:
            nn.init.xavier_normal_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)
        if self.s2_skip_mode == "dual":
            with torch.no_grad():
                assert isinstance(self.detector_skip, nn.Sequential)
                assert isinstance(self.descriptor_skip, nn.Sequential)
                self.detector_skip[1].weight.fill_(0.1)
                self.descriptor_skip[1].weight.fill_(0.1)

    def forward(self, packed: torch.Tensor, *, compute_descriptors: bool = True) -> dict[str, torch.Tensor]:
        s1 = self.stage1(packed)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        if self.s2_skip_mode == "dual":
            s2_folded = F.pixel_unshuffle(s2, 2)
            det_in = s3 + self.detector_skip(s2_folded)
        else:
            det_in = s3
        result = {"logits": self.detector(det_in)}
        if compute_descriptors:
            desc_in = (s3 + self.descriptor_skip(s2_folded)) if self.s2_skip_mode == "dual" else s3
            result["descriptors"] = F.normalize(self.descriptor(desc_in), dim=1)
        if self.auxiliary:
            reduced = F.interpolate(self.gray_reduce(s2), size=s1.shape[-2:], mode="bilinear", align_corners=False)
            result["gray"] = F.pixel_shuffle(self.gray_output(self.gray_conv(torch.cat((s1, reduced), dim=1))), 2)
        return result

    def deploy_copy(self) -> "RawFeatureExtractor":
        model = copy.deepcopy(self).eval()
        if model.auxiliary:
            del model.gray_reduce, model.gray_conv, model.gray_output
            model.auxiliary = False
        for module in model.modules():
            if isinstance(module, RepVGGBlock):
                module.switch_to_deploy()
        if model.s2_skip_mode == "dual":
            for attr in ("detector_skip", "descriptor_skip"):
                skip_mod = getattr(model, attr)
                if isinstance(skip_mod, nn.Sequential):
                    weight, bias = RepVGGBlock._fuse_conv_bn(skip_mod)
                    fused = nn.Conv2d(
                        skip_mod[0].in_channels,
                        skip_mod[0].out_channels,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        bias=True,
                    ).to(device=weight.device, dtype=weight.dtype)
                    fused.weight.data.copy_(weight)
                    fused.bias.data.copy_(bias)
                    setattr(model, attr, fused)
        return model


def infer_s2_skip_mode(stored: dict[str, Any]) -> str:
    """Resolve s2_skip_mode from checkpoint config, deployment metadata, or state_dict keys."""
    cfg = stored.get("config")
    if isinstance(cfg, dict) and "s2_skip_mode" in cfg:
        return str(cfg["s2_skip_mode"])
    meta = stored.get("metadata")
    if isinstance(meta, dict) and "s2_skip_mode" in meta:
        return str(meta["s2_skip_mode"])
    state_dict = stored.get("student") if isinstance(stored.get("student"), dict) else stored
    if isinstance(state_dict, dict) and any(k.startswith("detector_skip.") for k in state_dict):
        return "dual"
    return "none"


def infer_activation(stored: dict[str, Any]) -> str:
    """Resolve activation from checkpoint config or deployment metadata (defaults to 'relu')."""
    cfg = stored.get("config")
    if isinstance(cfg, dict) and "activation" in cfg:
        return str(cfg["activation"])
    meta = stored.get("metadata")
    if isinstance(meta, dict) and "activation" in meta:
        return str(meta["activation"])
    return "relu"


def load_model(
    path: str | Path,
    device: torch.device | str = "cpu",
    *,
    deploy: bool = False,
) -> RawFeatureExtractor:
    """Load any RawFeat training checkpoint (v1-v5+) or fused deployment artifact with strict=True."""
    ckpt_path = Path(path)
    stored = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(stored, dict):
        raise RuntimeError(f"not a valid RawFeat checkpoint: {ckpt_path}")

    s2_skip_mode = infer_s2_skip_mode(stored)
    activation = infer_activation(stored)
    state_dict = stored["student"] if "student" in stored else stored
    is_deployed = stored.get("format") == DEPLOYMENT_FORMAT or any(
        k.endswith(".fused.weight") for k in state_dict
    )
    if is_deployed:
        model = RawFeatureExtractor(
            auxiliary=False, deploy=True, s2_skip_mode=s2_skip_mode, activation=activation
        )
        model.load_state_dict(state_dict, strict=True)
        return model.eval().to(device)

    has_gray = any(k.startswith("gray_") for k in state_dict)
    model = RawFeatureExtractor(
        auxiliary=has_gray, deploy=False, s2_skip_mode=s2_skip_mode, activation=activation
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    if deploy:
        model = model.deploy_copy()
    return model.eval().to(device)
