"""Frozen official MagicLeap SuperPoint checkpoint with raw 65-class logits."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


def load_teacher(repo: str | Path, device: torch.device | str = "cuda") -> torch.nn.Module:
    repo = Path(repo)
    source = repo / "demo_superpoint.py"
    weight = repo / "superpoint_v1.pth"
    if not source.is_file() or not weight.is_file():
        raise FileNotFoundError(f"official MagicLeap source and checkpoint required in {repo}")
    spec = importlib.util.spec_from_file_location("magicleap_superpoint", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official SuperPoint source: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    teacher = module.SuperPointNet()
    teacher.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    teacher.rawfeat_checkpoint_path = str(weight)
    teacher.requires_grad_(False).eval()
    return teacher.to(device)


_SUPERPOINT_DETECTOR_ATTRS = (
    "conv1a", "conv1b", "conv2a", "conv2b", "conv3a", "conv3b",
    "conv4a", "conv4b", "convPa", "convPb", "relu", "pool",
)


def teacher_logits_only(teacher: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run SuperPoint shared encoder and detector head only, skipping unused descriptors."""
    if all(hasattr(teacher, attr) for attr in _SUPERPOINT_DETECTOR_ATTRS):
        x = teacher.relu(teacher.conv1a(x))
        x = teacher.relu(teacher.conv1b(x))
        x = teacher.pool(x)
        x = teacher.relu(teacher.conv2a(x))
        x = teacher.relu(teacher.conv2b(x))
        x = teacher.pool(x)
        x = teacher.relu(teacher.conv3a(x))
        x = teacher.relu(teacher.conv3b(x))
        x = teacher.pool(x)
        x = teacher.relu(teacher.conv4a(x))
        x = teacher.relu(teacher.conv4b(x))
        return teacher.convPb(teacher.relu(teacher.convPa(x)))
    return teacher(x)[0]


class TeacherLogitsWrapper(torch.nn.Module):
    """Thin nn.Module wrapper for clean torch.compile of teacher_logits_only."""

    def __init__(self, teacher: torch.nn.Module) -> None:
        super().__init__()
        self.teacher = teacher

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return teacher_logits_only(self.teacher, x)
