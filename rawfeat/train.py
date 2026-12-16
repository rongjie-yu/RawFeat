"""FP32 V4 trainer: multi-process DataLoader, torch.compile, atomic checkpoint/resume, 0-cache val."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import signal
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from .config import load_config
from .contract import contract_v1_json_spec
from .correspondences import sample_correspondences
from .data import (
    PairGenerator,
    PairRequest,
    geometry_matrix_with_masks_cpu,
    image_paths,
    prepare_pair_images,
    sample_online_hdr_params,
    sample_online_wb,
)
from .eval_synthetic import evaluate_coco
from .features import extract_keypoints_numpy
from .losses import pair_losses
from .model import RawFeatureExtractor, configure_cpu_threads, configure_fp32
from .muon import MoonlightMuon, MuonAdamW
from .noise import CanonELD
from .schedules import matching_coefficient, sample_ratio, update_schedule
from .sensor import CANON_BLUE_GAIN, CANON_RED_GAIN, sample_rgb_gain
from .teacher import TeacherLogitsWrapper, load_teacher, teacher_logits_only


CHECKPOINT_FORMAT = "rawfeat.checkpoint.v2"
CONTRACT_KEYS = (
    "mode", "seed", "optimizer", "batch_pairs", "accumulation", "weight_decay", "gradient_clip",
    "s2_skip_mode", "activation", "ratio_tie_prob", "hdr_prob", "hdr_glare_cap",
    "student_soft_knee", "wb_random_prob", "wb_red_range", "wb_blue_range", "schedule",
)


class _NullWriter:
    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def _make_writer(log_dir: Path, *, purge_step: int | None = None) -> Any:
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir, purge_step=purge_step)
    except ImportError:
        return _NullWriter()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _link_checkpoint(directory: Path, name: str, checkpoint: Path) -> None:
    tmp = directory / f".{name}.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(checkpoint.name)
    os.replace(tmp, directory / name)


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


def _core_contract(config: dict[str, Any]) -> dict[str, Any]:
    out = {key: copy.deepcopy(config[key]) for key in CONTRACT_KEYS if key in config}
    out.setdefault("activation", "relu")
    out.setdefault("optimizer", "adamw")
    return out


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


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def build_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | MuonAdamW,
    config: dict[str, Any],
    step: int,
    best_score: float | None,
    clipped_count: int,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    raw_model = _unwrap_model(model)
    effective_batch = config["batch_pairs"] * config["accumulation"]
    return {
        "format": CHECKPOINT_FORMAT,
        "step": int(step),
        "phase": update_schedule(max(0, step - 1), config["schedule"])["phase"],
        "sample_cursor": int(step) * effective_batch,
        "scheduler": update_schedule(step, config["schedule"]),
        "student": _to_cpu(raw_model.state_dict()),
        "optimizer": _to_cpu(optimizer.state_dict()),
        "rng": capture_rng(device),
        "config": copy.deepcopy(config),
        "best_score": best_score,
        "clipped_count": int(clipped_count),
        "contract": contract_v1_json_spec(),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _resolve_resume_path(resume: str | Path, output_dir: Path) -> Path:
    candidate = (output_dir / "latest.pt") if str(resume) == "auto" else Path(resume)
    if not candidate.exists():
        raise FileNotFoundError(f"resume checkpoint does not exist: {candidate}")
    return candidate.resolve()


def load_resume_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | MuonAdamW,
    config: dict[str, Any],
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError(f"unsupported checkpoint format {state.get('format')!r}; expected {CHECKPOINT_FORMAT!r}")
    diffs = _diff_dicts(_core_contract(state["config"]), _core_contract(config))
    if diffs:
        raise RuntimeError("checkpoint training config mismatch: " + ", ".join(diffs))
    step = state.get("step")
    updates = config["schedule"]["updates"]
    if not isinstance(step, int) or not 0 <= step <= updates:
        raise RuntimeError(f"checkpoint step {step!r} outside configured budget [0, {updates}]")
    effective_batch = config["batch_pairs"] * config["accumulation"]
    if state.get("sample_cursor") != step * effective_batch:
        raise RuntimeError("checkpoint sample_cursor disagrees with completed step")

    raw_model = _unwrap_model(model)
    raw_model.load_state_dict(state["student"], strict=True)
    optimizer.load_state_dict(state["optimizer"])

    det = config["schedule"]["detection_updates"]
    desc_warm = config["schedule"].get("descriptor_warmup", 0)
    states = optimizer.state
    for name, param in raw_model.named_parameters():
        if name.startswith("descriptor.") or name.startswith("descriptor_skip."):
            expected = max(0, step - det)
        else:
            frozen_steps = max(0, min(step, det + desc_warm) - det)
            expected = step - frozen_steps
        actual = int(states[param]["step"]) if states.get(param) else 0
        if actual != expected:
            raise RuntimeError(f"per-parameter optimizer step mismatch for {name}: {actual} != {expected}")
    restore_rng(state["rng"], device=device)
    return state


def _reconcile_metrics_log(output: Path, step: int) -> None:
    path = output / "metrics.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    kept = [r for r in rows if int(r["step"]) <= step]
    if len(kept) != len(rows):
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in kept))
        tmp.replace(path)


def retain_checkpoints(output: Path, boundaries: set[int], *, keep_recent: int = 3) -> None:
    protected = {p.resolve() for name in ("latest.pt", "best.pt") if (p := output / name).exists()}
    ordinary = [
        p for p in sorted(output.glob("checkpoint_step_*.pt"))
        if int(p.stem.split("_")[-1]) not in boundaries
    ]
    for p in ordinary[:-keep_recent]:
        if p.resolve() not in protected:
            p.unlink()


def make_optimizer(model: RawFeatureExtractor, config: dict[str, Any]) -> torch.optim.AdamW | MuonAdamW:
    raw = _unwrap_model(model)
    use_muon = config.get("optimizer") == "muon_adamw"
    # Keep the input block and the three final projections on AdamW.
    outer = ("stage1.0.", "detector.1", "descriptor.1", "gray_output")
    hidden, decay, no_decay = [], [], []
    for path, module in raw.named_modules():
        for name, param in module.named_parameters(recurse=False):
            if not isinstance(module, torch.nn.Conv2d) or name != "weight":
                no_decay.append(param)
            elif use_muon and not path.startswith(outer):
                hidden.append(param)
            else:
                decay.append(param)
    first_param = next(raw.parameters(), None)
    use_fused = first_param is not None and first_param.device.type == "cuda"
    adamw = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config["schedule"]["lr_initial"],
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=use_fused,
    )
    if use_muon:
        return MuonAdamW(MoonlightMuon(hidden, config["schedule"]["lr_initial"], config["weight_decay"]), adamw)
    return adamw


def set_training_mode(model: RawFeatureExtractor, config: dict[str, Any], step: int = 0) -> None:
    raw = _unwrap_model(model)
    sched = update_schedule(step, config["schedule"])
    active = sched["matching_weight"] > 0
    frozen = sched["backbone_frozen"]
    has_dual = getattr(raw, "s2_skip_mode", "none") == "dual"
    if frozen:
        raw.eval()
        raw.requires_grad_(False)
        for p in raw.parameters():
            p.grad = None
        raw.descriptor.train(True)
        raw.descriptor.requires_grad_(True)
        if has_dual:
            raw.descriptor_skip.train(True)
            raw.descriptor_skip.requires_grad_(True)
    else:
        raw.train(True)
        raw.requires_grad_(True)
        raw.descriptor.train(active)
        raw.descriptor.requires_grad_(active)
        if not active:
            for p in raw.descriptor.parameters():
                p.grad = None
        if has_dual:
            raw.descriptor_skip.train(active)
            raw.descriptor_skip.requires_grad_(active)
            if not active:
                for p in raw.descriptor_skip.parameters():
                    p.grad = None


def training_request(
    paths: list[Path],
    seed: int,
    sample_number: int,
    step: int,
    config: dict[str, Any],
) -> tuple[PairRequest, int]:
    """Deterministic per-sample V4 request matching exact RNG draw order."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_number]))
    image = str(paths[int(rng.integers(len(paths)))])
    values = rng.integers(0, 2**31 - 1, size=8).tolist()
    u_a = float(rng.random())
    u_b = float(rng.random())
    tie_prob = float(config.get("ratio_tie_prob", 1.0))
    if tie_prob > 0.0 and float(rng.random()) < tie_prob:
        u_b = u_a
    schedule = config["schedule"]
    ratio_a = sample_ratio(step, u_a, schedule)
    ratio_b = sample_ratio(step, u_b, schedule)
    gain_seeds = np.random.SeedSequence([values[7], 1]).generate_state(2, dtype=np.uint32)
    rgb_gain = sample_rgb_gain(int(gain_seeds[0]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
    rgb_gain_b = sample_rgb_gain(int(gain_seeds[1]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
    return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=rgb_gain, rgb_gain_b=rgb_gain_b), values[6]


def _worker_init_fn(_worker_id: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class _TrainingPairDataset(Dataset):
    """Deterministic CPU worker dataset: crop, appearance, CPU geometry/masks, HDR & WB params."""

    def __init__(self, paths: list[Path], config: dict[str, Any], start_step: int, stop_step: int) -> None:
        self.paths = [str(p) for p in paths]
        self.config = config
        self.seed = int(config["seed"])
        self.start_step = int(start_step)
        self.effective_batch = int(config["batch_pairs"]) * int(config["accumulation"])
        self.total_samples = max(0, int(stop_step) - self.start_step) * self.effective_batch
        self.noop_prob = float(config.get("appearance_noop_prob", 0.40))
        self.hdr_prob = float(config.get("hdr_prob", 0.30))
        self.wb_random_prob = float(config.get("wb_random_prob", 0.35))
        wb_r = config.get("wb_red_range", (1.10, 2.60))
        wb_b = config.get("wb_blue_range", (1.10, 4.00))
        self.wb_red_range = (float(wb_r[0]), float(wb_r[1]))
        self.wb_blue_range = (float(wb_b[0]), float(wb_b[1]))

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        step_idx = self.start_step + idx // self.effective_batch
        sample_number = self.start_step * self.effective_batch + idx
        req, corr_seed = training_request(self.paths, self.seed, sample_number, step_idx, self.config)
        images = prepare_pair_images(req, appearance_noop_prob=self.noop_prob)
        homography, valid_pixels, valid_cells = geometry_matrix_with_masks_cpu(req.geometry_seed)
        hdr_params = (
            sample_online_hdr_params(req.crop_seed, req.geometry_seed, homography, hdr_prob=self.hdr_prob)
            if self.hdr_prob > 0.0
            else None
        )
        if self.wb_random_prob > 0.0:
            wb_r, wb_b, _ = sample_online_wb(
                req.crop_seed,
                req.appearance_a_seed,
                wb_random_prob=self.wb_random_prob,
                wb_red_range=self.wb_red_range,
                wb_blue_range=self.wb_blue_range,
            )
        else:
            wb_r, wb_b = CANON_RED_GAIN, CANON_BLUE_GAIN
        return {
            "images": images,
            "homography": homography,
            "valid_pixels": valid_pixels,
            "valid_cells": valid_cells,
            "rgb_gains": (req.rgb_gain, req.rgb_gain if req.rgb_gain_b is None else req.rgb_gain_b),
            "wb_gains": (wb_r, wb_b),
            "ratios": (req.ratio_a, req.ratio_b),
            "noise_seeds": (req.noise_a_seed, req.noise_b_seed),
            "clean": req.clean,
            "corr_seed": corr_seed,
            "hdr_params": hdr_params,
        }


def _collate_training_pairs(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.from_numpy(np.concatenate([x["images"] for x in items], axis=0)),
        "homographies": torch.from_numpy(np.stack([x["homography"] for x in items], axis=0)),
        "valid_pixels": torch.from_numpy(np.concatenate([x["valid_pixels"] for x in items], axis=0)),
        "valid_cells": torch.from_numpy(np.concatenate([x["valid_cells"] for x in items], axis=0)),
        "rgb_gains": torch.tensor([g for x in items for g in x["rgb_gains"]], dtype=torch.float32),
        "wb_red": torch.tensor([x["wb_gains"][0] for x in items for _ in range(2)], dtype=torch.float32),
        "wb_blue": torch.tensor([x["wb_gains"][1] for x in items for _ in range(2)], dtype=torch.float32),
        "ratios": [r for x in items for r in x["ratios"]],
        "noise_seeds": [s for x in items for s in x["noise_seeds"]],
        "clean_flags": [x["clean"] for x in items],
        "corr_seeds": [x["corr_seed"] for x in items],
        "hdr_params": [x["hdr_params"] for x in items],
    }


def make_microbatch(
    generator: PairGenerator,
    teacher: torch.nn.Module,
    paths: list[Path],
    config: dict[str, Any],
    step: int,
    cursor: int,
    device: torch.device,
    *,
    cpu_batch: dict[str, Any] | None = None,
    teacher_exec: torch.nn.Module | None = None,
) -> dict[str, Any]:
    active = matching_coefficient(step, config["schedule"]) > 0
    if cpu_batch is not None:
        generated = generator.generate_from_cpu_batch(cpu_batch)
        corr_seeds = cpu_batch["corr_seeds"]
    else:
        requests, corr_seeds = [], []
        for slot in range(config["batch_pairs"]):
            req, cseed = training_request(paths, config["seed"], cursor + slot, step, config)
            requests.append(req)
            corr_seeds.append(cseed)
        generated = generator.generate_batch(requests)

    matches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    corr_valid = generated.get("valid_pixels_corr", generated["valid_pixels"])
    with torch.no_grad():
        logits = teacher_exec(generated["srgb_gray"]) if teacher_exec is not None else teacher_logits_only(teacher, generated["srgb_gray"])
        if active:
            keypoints = extract_keypoints_numpy(logits, valid=corr_valid[:, 0])
            if cpu_batch is not None and "valid_pixels_corr" not in generated:
                valid_np = cpu_batch["valid_pixels"][:, 0].numpy()
                orig_valid_np = valid_np
            else:
                valid_np = corr_valid[:, 0].cpu().numpy()
                orig_valid_np = (
                    cpu_batch["valid_pixels"][:, 0].numpy()
                    if cpu_batch is not None
                    else (generated["valid_pixels"][:, 0].cpu().numpy() if "valid_pixels_corr" in generated else valid_np)
                )
            homographies_np = (
                cpu_batch["homographies"].numpy() if cpu_batch is not None else generated["homographies"].cpu().numpy()
            )
            matches = []
            for i, corr_seed in enumerate(corr_seeds):
                try:
                    a, b, _ = sample_correspondences(
                        keypoints[2 * i], keypoints[2 * i + 1], homographies_np[i],
                        valid_np[2 * i], valid_np[2 * i + 1], np.random.default_rng(corr_seed),
                    )
                except ValueError:
                    if "valid_pixels_corr" not in generated:
                        raise
                    fb_kp = extract_keypoints_numpy(
                        logits[2 * i : 2 * i + 2], valid=generated["valid_pixels"][2 * i : 2 * i + 2, 0]
                    )
                    a, b, _ = sample_correspondences(
                        fb_kp[0], fb_kp[1], homographies_np[i],
                        orig_valid_np[2 * i], orig_valid_np[2 * i + 1], np.random.default_rng(corr_seed),
                    )
                matches.append((
                    torch.from_numpy(a).to(device, non_blocking=True),
                    torch.from_numpy(b).to(device, non_blocking=True),
                ))

    return {
        "packed": generated["packed"],
        "clean_gray": generated["clean_gray"],
        "valid_cells": generated["valid_cells"],
        "valid_pixels": generated.get("valid_pixels_gray", generated["valid_pixels"]),
        "teacher_logits": logits,
        "matches": matches,
        "ratios": generated["ratios"],
    }


def train(
    config_path: str | Path,
    *,
    resume: str | Path | None = None,
    max_updates: int | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run FP32 V4 training with strict disk discipline and 0-cache on-the-fly validation."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RawFeat training")

    config = load_config(config_path)
    if output_root is not None:
        config["output"] = str(output_root)
    output = Path(config["output"])
    if resume is None and output.exists() and any(output.iterdir()):
        raise RuntimeError("training output already contains a run; choose a new directory or --resume")

    stop = config["schedule"]["updates"] if max_updates is None else int(max_updates)
    if not 1 <= stop <= config["schedule"]["updates"]:
        raise ValueError("max_updates must lie within [1, schedule.updates]")

    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    configure_cpu_threads()
    configure_fp32()
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])

    paths = image_paths(config["coco_root"], "train2017")
    raw_student = RawFeatureExtractor(
        bn_momentum=float(config["bn_momentum"]),
        s2_skip_mode=str(config["s2_skip_mode"]),
        activation=str(config["activation"]),
    ).to(device)
    optimizer = make_optimizer(raw_student, config)
    teacher = load_teacher(config["superpoint_repo"], device)
    generator = PairGenerator(
        CanonELD(config["eld_calibration"]),
        device,
        appearance_noop_prob=float(config["appearance_noop_prob"]),
        hdr_prob=float(config["hdr_prob"]),
        hdr_glare_cap=float(config["hdr_glare_cap"]),
        student_soft_knee=float(config["student_soft_knee"]),
        wb_random_prob=float(config["wb_random_prob"]),
        wb_red_range=config["wb_red_range"],
        wb_blue_range=config["wb_blue_range"],
    )

    step, clipped_count, best_score = 0, 0, None
    output.mkdir(parents=True, exist_ok=True)
    if resume is not None:
        resume_path = _resolve_resume_path(resume, output)
        state = load_resume_checkpoint(resume_path, raw_student, optimizer, config, device=device)
        step = int(state["step"])
        clipped_count = int(state["clipped_count"])
        best_score = state.get("best_score")
        _reconcile_metrics_log(output, step)
    else:
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    if stop < step:
        raise ValueError(f"max_updates ({stop}) precedes restored step ({step})")

    use_compile = bool(config.get("compile", False))
    student_exec: torch.nn.Module = torch.compile(raw_student, mode="default") if use_compile else raw_student
    teacher_mod = TeacherLogitsWrapper(teacher).eval()
    teacher_exec: torch.nn.Module = torch.compile(teacher_mod, mode="default") if use_compile else teacher_mod

    set_training_mode(raw_student, config, step)
    init_sched = update_schedule(step, config["schedule"])
    current_mode_key = (init_sched["phase"], bool(init_sched["backbone_frozen"]), init_sched["matching_weight"] > 0)

    effective_batch = config["batch_pairs"] * config["accumulation"]
    accumulation = config["accumulation"]
    grad_clip = float(config["gradient_clip"])
    det_updates = config["schedule"]["detection_updates"]
    desc_warmup = config["schedule"]["descriptor_warmup"]
    boundaries = {
        det_updates,
        det_updates + desc_warmup,
        det_updates + desc_warmup + config["schedule"]["matching_ramp"],
        config["schedule"]["updates"],
    }
    val_manifest = config.get("validation_manifest")
    can_validate = bool(val_manifest and Path(val_manifest).is_file())

    writer = _make_writer(output / "tensorboard", purge_step=step + 1 if resume else None)
    metrics_log = (output / "metrics.jsonl").open("a")
    completed_step = step
    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(json.dumps({"event": "stop_requested", "signal": signum, "current_step": completed_step}), flush=True)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    num_workers = int(config.get("num_workers", 12))
    loader_iter = None
    clipped_count_t = torch.tensor(clipped_count, device=device, dtype=torch.int64)
    try:
        if stop > step:
            dataset = _TrainingPairDataset(paths, config, step, stop)
            loader = DataLoader(
                dataset,
                batch_size=int(config["batch_pairs"]),
                shuffle=False,
                num_workers=num_workers,
                collate_fn=_collate_training_pairs,
                pin_memory=True,
                persistent_workers=num_workers > 0,
                prefetch_factor=2 if num_workers > 0 else None,
                multiprocessing_context="forkserver" if num_workers > 0 else None,
                worker_init_fn=_worker_init_fn if num_workers > 0 else None,
                generator=torch.Generator().manual_seed(int(config["seed"]) + int(step)),
            )
            loader_iter = iter(loader)
        for step_index in range(step, stop):
            if stop_requested:
                break
            started = time.perf_counter()
            schedule = update_schedule(step_index, config["schedule"])
            completed = step_index + 1
            mode_key = (schedule["phase"], bool(schedule["backbone_frozen"]), schedule["matching_weight"] > 0)
            if mode_key != current_mode_key:
                set_training_mode(raw_student, config, step_index)
                current_mode_key = mode_key
            for group in optimizer.param_groups:
                group["lr"] = schedule["lr"]
            optimizer.zero_grad(set_to_none=True)

            loss_acc: dict[str, torch.Tensor | None] = {
                k: None for k in ("det", "occupancy", "position", "gray", "match", "total")
            }
            assert loader_iter is not None
            for micro in range(accumulation):
                cursor = step_index * effective_batch + micro * config["batch_pairs"]
                cpu_batch = next(loader_iter)
                batch = make_microbatch(
                    generator, teacher, paths, config, step_index, cursor, device,
                    cpu_batch=cpu_batch, teacher_exec=teacher_exec,
                )
                out = student_exec(batch["packed"], compute_descriptors=schedule["matching_weight"] > 0)
                losses = pair_losses(
                    out,
                    batch["teacher_logits"],
                    batch["valid_cells"],
                    batch["clean_gray"],
                    batch["valid_pixels"],
                    batch["matches"],
                    schedule["matching_weight"],
                    gray_weight=schedule["gray_weight"],
                    ratios=batch["ratios"],
                    gray_grad_weight=float(config["gray_grad_weight"]),
                    gray_min_ratio_weight=float(config["gray_min_ratio_weight"]),
                    backbone_frozen=bool(schedule["backbone_frozen"]),
                    check_valid=False,
                )
                (losses["total"] / accumulation).backward()
                for name in loss_acc:
                    val = losses[name]
                    if val is not None:
                        v = val.detach()
                        loss_acc[name] = v if loss_acc[name] is None else (loss_acc[name] + v)

            if loss_acc["total"] is None:
                raise FloatingPointError(f"missing total loss at step {completed}")

            grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_student.parameters(), grad_clip, error_if_nonfinite=True)
            if not bool(torch.isfinite(loss_acc["total"]).item()):
                raise FloatingPointError(f"nonfinite loss at step {completed}")
            clipped_count_t.add_((grad_norm_t > grad_clip).to(torch.int64))
            optimizer.step()
            completed_step = completed

            should_log = (
                completed == 1
                or completed % config["log_interval"] == 0
                or completed == stop
                or completed in boundaries
                or stop_requested
            )
            if should_log:
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - started
                totals = {k: None if v is None else float((v / accumulation).item()) for k, v in loss_acc.items()}
                if totals["total"] is None or not math.isfinite(totals["total"]):
                    raise FloatingPointError(f"nonfinite loss at step {completed}")
                norm = float(grad_norm_t.item())
                clipped_count = int(clipped_count_t.item())
                row = {
                    "step": completed,
                    "phase": schedule["phase"],
                    "lr": schedule["lr"],
                    "matching_weight": schedule["matching_weight"],
                    "gray_weight": schedule["gray_weight"],
                    "loss_total": totals["total"],
                    "loss_det": totals["det"],
                    "loss_occupancy": totals["occupancy"],
                    "loss_position": totals["position"],
                    "loss_gray": totals["gray"],
                    "loss_match": totals["match"],
                    "grad_norm": norm,
                    "clipped_count": clipped_count,
                    "step_sec": round(seconds, 4),
                }
                metrics_log.write(json.dumps(row, allow_nan=False) + "\n")
                metrics_log.flush()
                for key in ("loss_total", "loss_det", "loss_occupancy", "loss_position", "loss_gray", "loss_match", "lr", "grad_norm"):
                    if row[key] is not None:
                        writer.add_scalar(key, float(row[key]), completed)
                writer.flush()
                print(json.dumps(row, allow_nan=False), flush=True)

            new_best = False
            should_validate = can_validate and schedule["phase"] != "A" and (
                completed in boundaries or completed % config["validation_interval"] == 0
            )
            if should_validate:
                rng_snap = capture_rng(device)
                try:
                    tested = raw_student.deploy_copy()
                    val_summary = evaluate_coco(
                        tested,
                        mode="sym",
                        protocol="deploy",
                        manifest_path=val_manifest,
                        coco_root=config["coco_root"],
                        eld_calibration=config["eld_calibration"],
                        max_images=int(config["validation_images"]),
                        threshold=float(config["validation_threshold"]),
                        lowe_ratio=config["validation_lowe_ratio"],
                        save_per_pair=False,
                    )
                    del tested
                finally:
                    restore_rng(rng_snap, device)
                val_summary["step"] = completed
                val_summary["phase"] = schedule["phase"]
                _write_json(output / "val" / f"step_{completed:06d}.json", val_summary)
                writer.add_scalar("val/h_auc_5", float(val_summary["score"]), completed)
                writer.flush()
                if schedule["phase"] == "C" and (best_score is None or val_summary["score"] > best_score):
                    best_score = float(val_summary["score"])
                    new_best = True

            should_save = (
                stop_requested
                or completed in boundaries
                or completed % config["checkpoint_interval"] == 0
                or completed == stop
                or new_best
            )
            if should_save:
                if not should_log:
                    clipped_count = int(clipped_count_t.item())
                ckpt_path = output / f"checkpoint_step_{completed:06d}.pt"
                payload = build_checkpoint(raw_student, optimizer, config, completed, best_score, clipped_count, device=device)
                save_checkpoint(ckpt_path, payload)
                _link_checkpoint(output, "latest.pt", ckpt_path)
                if new_best:
                    _link_checkpoint(output, "best.pt", ckpt_path)
                retain_checkpoints(output, boundaries)
                if stop_requested:
                    break
    finally:
        if loader_iter is not None and hasattr(loader_iter, "_shutdown_workers"):
            loader_iter._shutdown_workers()
        cv2.setNumThreads(prev_cv_threads)
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        metrics_log.close()
        writer.close()

    return {
        "completed_updates": completed_step,
        "new_updates": completed_step - step,
        "stopped_early": stop_requested,
        "output": str(output),
        "best_score": best_score,
    }
