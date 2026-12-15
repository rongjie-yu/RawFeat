"""Unified deployment export: fused .pt, dynamic ONNX (opset 17), ORT check, and contract_v1.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .contract import contract_v1_json_spec
from .model import (
    DEPLOYMENT_FORMAT,
    RawFeatureExtractor,
    RepVGGBlock,
    configure_fp32,
    infer_activation,
    infer_s2_skip_mode,
    load_model,
)


DEPLOYMENT_OUTPUTS = ("logits", "descriptors")
REPVGG_BLOCK_COUNT = 11
ONNX_FORMAT = "rawfeat.onnx.v1"
DEFAULT_OPSET = 17
DEFAULT_INPUT_HEIGHT = 240
DEFAULT_INPUT_WIDTH = 320


class OnnxOutputWrapper(nn.Module):
    """Turn RawFeatureExtractor's dict output into a stable (logits, descriptors) tuple."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(packed)
        return output["logits"], output["descriptors"]


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _atomic_torch_save(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def deployment_structure(model: torch.nn.Module) -> dict[str, Any]:
    blocks = [m for m in model.modules() if isinstance(m, RepVGGBlock)]
    branch_blocks = [
        i for i, b in enumerate(blocks) if any(hasattr(b, name) for name in ("conv3", "conv1", "identity"))
    ]
    fused_blocks = [
        i
        for i, b in enumerate(blocks)
        if hasattr(b, "fused")
        and isinstance(b.fused, nn.Conv2d)
        and b.fused.bias is not None
        and tuple(b.fused.kernel_size) == (3, 3)
    ]
    gray_modules = [name for name in ("gray_reduce", "gray_conv", "gray_output") if hasattr(model, name)]
    residual_bn = sum(1 for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    s2_skip_mode = str(getattr(model, "s2_skip_mode", "none"))
    if s2_skip_mode == "dual":
        fused_skips = [
            name
            for name in ("detector_skip", "descriptor_skip")
            if hasattr(model, name)
            and isinstance(getattr(model, name), nn.Conv2d)
            and getattr(model, name).bias is not None
            and tuple(getattr(model, name).kernel_size) == (1, 1)
            and getattr(model, name).in_channels == 192
            and getattr(model, name).out_channels == 96
        ]
        skips_ok = len(fused_skips) == 2
    else:
        fused_skips = []
        skips_ok = not hasattr(model, "detector_skip") and not hasattr(model, "descriptor_skip")
    return {
        "repvgg_block_count": len(blocks),
        "fused_block_count": len(fused_blocks),
        "branch_block_indices": branch_blocks,
        "gray_modules": gray_modules,
        "s2_skip_mode": s2_skip_mode,
        "activation": str(getattr(model, "activation", "relu")),
        "fused_s2_skips": fused_skips,
        "residual_bn_count": residual_bn,
        "auxiliary": bool(getattr(model, "auxiliary", False)),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "is_deployed": (
            len(blocks) == REPVGG_BLOCK_COUNT
            and len(fused_blocks) == REPVGG_BLOCK_COUNT
            and not branch_blocks
            and not gray_modules
            and residual_bn == 0
            and skips_ok
            and not bool(getattr(model, "auxiliary", False))
        ),
    }


def assert_deployment_structure(model: torch.nn.Module) -> dict[str, Any]:
    structure = deployment_structure(model)
    if not structure["is_deployed"]:
        raise RuntimeError(f"model is not a fused deployment model: {structure}")
    return structure


def _graph_check(path: Path) -> dict[str, Any]:
    import onnx

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    input_names = [v.name for v in graph.graph.input]
    output_names = [v.name for v in graph.graph.output]
    if input_names != ["packed"] or output_names != list(DEPLOYMENT_OUTPUTS):
        raise RuntimeError(f"unexpected ONNX I/O: inputs={input_names}, outputs={output_names}")
    graph_text = "\n".join(
        [n.name for n in graph.graph.node]
        + [val for n in graph.graph.node for val in list(n.input) + list(n.output)]
    ).lower()
    if "gray" in graph_text or "grey" in graph_text:
        raise RuntimeError("ONNX graph contains a gray branch")
    return {"checked": True, "node_count": len(graph.graph.node), "input_names": input_names, "output_names": output_names}


def _runtime_check(path: Path, wrapper: OnnxOutputWrapper, example: torch.Tensor, device: torch.device) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"checked": False, "available": False, "reason": "onnxruntime not installed"}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = wrapper(example.to(device))
    actual = session.run(list(DEPLOYMENT_OUTPUTS), {"packed": example.detach().cpu().numpy()})
    max_abs: dict[str, float] = {}
    mean_abs: dict[str, float] = {}
    for name, exp_t, act_arr in zip(DEPLOYMENT_OUTPUTS, expected, actual, strict=True):
        exp_arr = exp_t.detach().cpu().numpy()
        if exp_arr.shape != act_arr.shape:
            raise RuntimeError(f"ONNX Runtime shape mismatch for {name}: {act_arr.shape} != {exp_arr.shape}")
        delta = np.abs(act_arr - exp_arr)
        max_abs[name] = float(delta.max()) if delta.size else 0.0
        mean_abs[name] = float(delta.mean()) if delta.size else 0.0
        np.testing.assert_allclose(act_arr, exp_arr, rtol=1e-3, atol=1e-5)
    return {"checked": True, "available": True, "max_abs": max_abs, "mean_abs": mean_abs}


@torch.inference_mode()
def export_deployment(
    checkpoint: str | Path,
    output: str | Path,
    *,
    export_onnx: bool = True,
    input_height: int = DEFAULT_INPUT_HEIGHT,
    input_width: int = DEFAULT_INPUT_WIDTH,
    opset: int = DEFAULT_OPSET,
    device: torch.device | str = "cpu",
    dynamic: bool = True,
    validate: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export fused deployment .pt, optional dynamic ONNX, and contract_v1.json."""
    if input_height <= 0 or input_width <= 0 or input_height % 4 or input_width % 4:
        raise ValueError("packed input height and width must be positive and divisible by 4")
    if opset < 11:
        raise ValueError("opset must be at least 11")

    configure_fp32()
    target = torch.device(device)
    ckpt_path = Path(checkpoint).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {ckpt_path}")

    out_candidate = Path(output).resolve()
    if out_candidate.suffix.lower() == ".onnx":
        out_dir = out_candidate.parent
        pt_path: Path | None = None
        onnx_path: Path | None = out_candidate
    elif out_candidate.suffix.lower() == ".pt":
        out_dir = out_candidate.parent
        pt_path = out_candidate
        onnx_path = out_candidate.with_suffix(".onnx") if export_onnx else None
    else:
        out_dir = out_candidate
        pt_path = out_dir / "deployment.pt"
        onnx_path = (out_dir / "deployment.onnx") if export_onnx else None

    for dest in (pt_path, onnx_path):
        if dest is not None and dest.exists() and not overwrite:
            raise FileExistsError(f"output already exists: {dest}; pass --force / overwrite=True")

    stored = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(stored, dict) or "student" not in stored:
        raise RuntimeError(f"not a valid RawFeat checkpoint: {ckpt_path}")
    s2_skip_mode = infer_s2_skip_mode(stored)
    activation = infer_activation(stored)
    is_already_deployed = stored.get("format") == DEPLOYMENT_FORMAT
    source_step = stored.get("metadata", {}).get("source_step") if is_already_deployed else stored.get("step")

    source_model = load_model(ckpt_path, target, deploy=False)
    deployed = source_model if is_already_deployed else source_model.deploy_copy().eval().to(target)
    structure = assert_deployment_structure(deployed)

    rng_gen = torch.Generator(device="cpu").manual_seed(0)
    example = torch.randn(1, 4, input_height, input_width, generator=rng_gen).to(target)
    fusion_check: dict[str, Any] = {"checked": False}
    if not is_already_deployed:
        before = source_model(example)
        after = deployed(example)
        diffs: dict[str, float] = {}
        for name in DEPLOYMENT_OUTPUTS:
            diff = float((before[name] - after[name]).abs().max().item())
            diffs[name] = diff
            torch.testing.assert_close(before[name], after[name], atol=1e-4, rtol=1e-4)
        fusion_check = {"checked": True, "max_abs": diffs}

    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": DEPLOYMENT_FORMAT,
        "source_checkpoint": str(ckpt_path),
        "source_checkpoint_sha256": file_digest(ckpt_path),
        "source_step": None if source_step is None else int(source_step),
        "fused": True,
        "gray_removed": True,
        "auxiliary": False,
        "s2_skip_mode": s2_skip_mode,
        "activation": activation,
        "repvgg_block_count": structure["repvgg_block_count"],
        "fused_repvgg_block_count": structure["fused_block_count"],
        "parameter_count": structure["parameter_count"],
        "outputs": list(DEPLOYMENT_OUTPUTS),
        "precision": "FP32",
    }

    report: dict[str, Any] = {
        "format": DEPLOYMENT_FORMAT,
        "metadata": metadata,
        "structure": structure,
        "fusion_check": fusion_check,
    }

    if pt_path is not None:
        if pt_path == ckpt_path:
            raise ValueError("deployment output must differ from source checkpoint")
        payload = {
            "format": DEPLOYMENT_FORMAT,
            "metadata": metadata,
            "student": {k: v.detach().cpu() for k, v in deployed.state_dict().items()},
            "config": stored.get("config"),
        }
        _atomic_torch_save(payload, pt_path)
        reloaded = load_model(pt_path, target)
        assert_deployment_structure(reloaded)
        out_orig = deployed(example)
        out_reloaded = reloaded(example)
        for name in DEPLOYMENT_OUTPUTS:
            torch.testing.assert_close(out_orig[name], out_reloaded[name], atol=0, rtol=0)
        report["deployment_pt"] = str(pt_path)
        report["deployment_pt_sha256"] = file_digest(pt_path)

    if onnx_path is not None:
        wrapper = OnnxOutputWrapper(deployed).eval().to(target)
        dynamic_axes = (
            {
                "packed": {0: "batch", 2: "packed_height", 3: "packed_width"},
                "logits": {0: "batch", 2: "grid_height", 3: "grid_width"},
                "descriptors": {0: "batch", 2: "grid_height", 3: "grid_width"},
            }
            if dynamic
            else None
        )
        tmp = onnx_path.with_name(onnx_path.name + ".tmp")
        try:
            torch.onnx.export(
                wrapper,
                (example,),
                str(tmp),
                input_names=["packed"],
                output_names=list(DEPLOYMENT_OUTPUTS),
                opset_version=opset,
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )
            tmp.replace(onnx_path)
        finally:
            if tmp.exists():
                tmp.unlink()
        val_info: dict[str, Any] = {"graph": {"checked": False}, "runtime": {"checked": False}}
        if validate:
            val_info["graph"] = _graph_check(onnx_path)
            val_info["runtime"] = _runtime_check(onnx_path, wrapper, example, target)
        report["onnx"] = {
            "format": ONNX_FORMAT,
            "path": str(onnx_path),
            "sha256": file_digest(onnx_path),
            "opset": int(opset),
            "dynamic": bool(dynamic),
            "validation": val_info,
        }

    contract_path = out_dir / "contract_v1.json"
    _atomic_write_json(contract_path, contract_v1_json_spec())
    report["contract_v1"] = str(contract_path)
    return report
