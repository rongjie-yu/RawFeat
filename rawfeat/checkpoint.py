"""Self-contained atomic checkpoints and device-portable training resume."""

from __future__ import annotations

import copy
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contract import contract_v1_json_spec
from .schedules import update_schedule


CHECKPOINT_FORMAT = "rawfeat.checkpoint.v2"
CONTRACT_KEYS = ("mode", "seed", "batch_pairs", "accumulation", "weight_decay", "gradient_clip", "schedule")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def link_checkpoint(directory: Path, name: str, checkpoint: Path) -> None:
    temporary = directory / f".{name}.tmp"
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(checkpoint.name)
    os.replace(temporary, directory / name)


def capture_rng(device: torch.device | str | None = None) -> dict[str, Any]:
    cuda_state = None
    if torch.cuda.is_available():
        target = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if target.type == "cuda":
            cuda_state = torch.cuda.get_rng_state(target).cpu()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_state,
    }


def restore_rng(state: dict[str, Any], device: torch.device | str | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        target = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if target.type == "cuda":
            if isinstance(cuda_state, list):
                cuda_state = cuda_state[0]
            torch.cuda.set_rng_state(cuda_state.cpu(), target)


def core_training_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Essential training hyperparameters that must remain consistent across resume."""
    contract = {key: copy.deepcopy(config[key]) for key in CONTRACT_KEYS}
    contract["schedule"].setdefault("desc_distill_weight_max", 0.0)
    contract["joint_high_noise_prob"] = float(config.get("joint_high_noise_prob", 0.0))
    if contract["joint_high_noise_prob"] > 0.0:
        contract["joint_high_noise_min"] = float(config.get("joint_high_noise_min", 32.0))
    contract["ratio_tie_prob"] = float(config.get("ratio_tie_prob", 0.0))
    contract["input_contract"] = str(config.get("input_contract", "none"))
    contract["eld_black_level_fix"] = bool(config.get("eld_black_level_fix", False))
    contract["s2_skip_mode"] = str(config.get("s2_skip_mode", "none"))
    contract["hdr_prob"] = float(config.get("hdr_prob", 0.0))
    if contract["hdr_prob"] > 0.0 and float(config.get("hdr_glare_cap", 0.0)) > 0.0:
        contract["hdr_glare_cap"] = float(config["hdr_glare_cap"])
    contract["student_soft_knee"] = float(config.get("student_soft_knee", 1.0))
    contract["wb_random_prob"] = float(config.get("wb_random_prob", 0.0))
    if contract["wb_random_prob"] > 0.0:
        contract["wb_red_range"] = [float(x) for x in config.get("wb_red_range", [1.10, 2.60])]
        contract["wb_blue_range"] = [float(x) for x in config.get("wb_blue_range", [1.10, 4.00])]
    return contract


def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def build_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    step: int,
    best: dict[str, Any],
    clipped_count: int,
    *,
    validation: dict[str, Any] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    effective_batch = config["batch_pairs"] * config["accumulation"]
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "phase": update_schedule(max(0, step - 1), config["schedule"])["phase"],
        "sample_cursor": int(step) * effective_batch,
        "scheduler": update_schedule(step, config["schedule"]),
        "student": _to_cpu(model.state_dict()),
        "optimizer": _to_cpu(optimizer.state_dict()),
        "rng": capture_rng(device),
        "config": copy.deepcopy(config),
        "best": copy.deepcopy(best),
        "validation": copy.deepcopy(validation),
        "clipped_count": int(clipped_count),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    if config.get("input_contract", "none") == "v1" or config.get("validation_input_contract") == "v1":
        payload["contract"] = contract_v1_json_spec()
    return payload


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def resolve_resume_path(resume: str | Path, output_dir: str | Path) -> Path:
    if str(resume) == "auto":
        candidate = Path(output_dir) / "latest.pt"
        if not candidate.exists():
            raise FileNotFoundError(f"cannot auto-resume: {candidate} does not exist")
        return candidate.resolve()
    candidate = Path(resume)
    if not candidate.exists():
        raise FileNotFoundError(f"resume checkpoint does not exist: {candidate}")
    return candidate.resolve()


def _diff_dicts(saved: dict[str, Any], current: dict[str, Any], prefix: str = "") -> list[str]:
    diffs: list[str] = []
    for key in sorted(saved.keys() | current.keys()):
        label = f"{prefix}.{key}" if prefix else str(key)
        if key not in saved or key not in current:
            diffs.append(label)
        elif isinstance(saved[key], dict) and isinstance(current[key], dict):
            diffs.extend(_diff_dicts(saved[key], current[key], label))
        elif saved[key] != current[key]:
            diffs.append(label)
    return diffs


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError(
            f"unsupported checkpoint format {state.get('format')!r}; expected {CHECKPOINT_FORMAT!r}"
        )
    diffs = _diff_dicts(core_training_contract(state["config"]), core_training_contract(config))
    if diffs:
        raise RuntimeError("checkpoint training config mismatch: " + ", ".join(diffs))

    step = state.get("step")
    updates = config["schedule"]["updates"]
    if not isinstance(step, int) or not 0 <= step <= updates:
        raise RuntimeError(f"checkpoint step {step!r} outside configured budget [0, {updates}]")

    effective_batch = config["batch_pairs"] * config["accumulation"]
    if state.get("sample_cursor") != step * effective_batch:
        raise RuntimeError("checkpoint sample_cursor disagrees with completed step")

    model.load_state_dict(state["student"], strict=True)
    optimizer.load_state_dict(state["optimizer"])

    detection_updates = config["schedule"]["detection_updates"]
    descriptor_warmup = config["schedule"].get("descriptor_warmup", 0)
    for name, parameter in model.named_parameters():
        if name.startswith("descriptor.") or name.startswith("descriptor_skip."):
            expected = max(0, step - detection_updates)
        else:
            frozen_steps = max(0, min(step, detection_updates + descriptor_warmup) - detection_updates)
            expected = step - frozen_steps
        actual = int(optimizer.state[parameter]["step"]) if optimizer.state[parameter] else 0
        if actual != expected:
            raise RuntimeError(f"per-parameter Adam step mismatch for {name}: {actual} != {expected}")

    restore_rng(state["rng"], device=device)
    return state


def load_training_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a training checkpoint for evaluation or export (supports v2 and legacy v1 weights)."""
    stored = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(stored, dict) or "student" not in stored:
        raise RuntimeError(f"not a valid RawFeat training checkpoint: {path}")
    return stored
