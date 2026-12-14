"""FP32 staged trainer with Unprocessing synthesis, deterministic cursor, and clean resume."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
import math
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import (
    build_checkpoint,
    capture_rng,
    link_checkpoint,
    load_checkpoint,
    resolve_resume_path,
    restore_rng,
    save_checkpoint,
    write_json,
)
from .config import load_config
from .contract import CONTRACT_V1
from .correspondences import sample_correspondences
from .data import PairGenerator, PairRequest, image_paths, prepare_pair_images
from .features import extract_keypoints_numpy
from .losses import pair_losses
from .model import RawFeatureExtractor
from .noise import CanonELD
from .runtime import configure_fp32
from .schedules import distill_coefficient, matching_coefficient, ratio_limit, sample_ratio, update_schedule
from .sensor import sample_rgb_gain
from .teacher import load_teacher, teacher_logits_only
from .validation import evaluate


class _NullWriter:
    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        pass

    def add_text(self, *args: Any, **kwargs: Any) -> None:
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


def training_paths(config: dict[str, Any]) -> list[Path]:
    return image_paths(config["coco_root"], "train2017")


def formal_preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Read-only asset, data, and GPU preflight check."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; check nvidia-smi and PyTorch installation")
    device = torch.device(config["device"])
    torch.cuda.set_device(device)
    configure_fp32()

    teacher_weights = Path(config["superpoint_repo"]) / "superpoint_v1.pth"
    if not teacher_weights.is_file():
        raise FileNotFoundError(f"SuperPoint weights missing: {teacher_weights}")
    calibration = Path(config["eld_calibration"])
    if not calibration.is_file():
        raise FileNotFoundError(f"ELD calibration file missing: {calibration}")

    paths = training_paths(config)
    val_cache = config.get("validation_cache")
    val_manifest = config.get("validation_manifest")
    validation_ready = bool(
        val_cache and val_manifest and Path(val_cache).is_dir() and Path(val_manifest).is_file()
    )

    free, total = torch.cuda.mem_get_info(device)
    return {
        "ready": True,
        "mode": config["mode"],
        "raw_synthesis": "unprocessing.canon5d4",
        "train_sources": len(paths),
        "validation_ready": validation_ready,
        "gpu": torch.cuda.get_device_name(device),
        "free_memory_bytes": free,
        "total_memory_bytes": total,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def make_optimizer(model: RawFeatureExtractor, config: dict[str, Any]) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            (decay if isinstance(module, torch.nn.Conv2d) and name == "weight" else no_decay).append(parameter)
    assert len(decay + no_decay) == len(list(model.parameters()))
    assert {id(p) for p in decay + no_decay} == {id(p) for p in model.parameters()}
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config["schedule"]["lr_initial"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def set_training_mode(model: RawFeatureExtractor, config: dict[str, Any], step: int = 0) -> None:
    sched = update_schedule(step, config["schedule"])
    active = sched["matching_weight"] > 0
    frozen = sched.get("backbone_frozen", False)
    has_dual_skip = getattr(model, "s2_skip_mode", "none") == "dual"
    if frozen:
        model.eval()
        model.requires_grad_(False)
        for p in model.parameters():
            p.grad = None
        model.descriptor.train(True)
        model.descriptor.requires_grad_(True)
        if has_dual_skip:
            model.descriptor_skip.train(True)
            model.descriptor_skip.requires_grad_(True)
    else:
        model.train(True)
        model.requires_grad_(True)
        model.descriptor.train(active)
        model.descriptor.requires_grad_(active)
        if not active:
            for p in model.descriptor.parameters():
                p.grad = None
        if has_dual_skip:
            model.descriptor_skip.train(active)
            model.descriptor_skip.requires_grad_(active)
            if not active:
                for p in model.descriptor_skip.parameters():
                    p.grad = None


@torch.no_grad()
def clean_descriptor_targets(model: RawFeatureExtractor, clean_packed: torch.Tensor) -> torch.Tensor:
    was_training = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        return model(clean_packed, compute_descriptors=True)["descriptors"].detach()
    finally:
        for module, mode in was_training:
            module.training = mode


def training_request(
    paths: list[Path],
    seed: int,
    sample_number: int,
    step: int,
    config: dict[str, Any],
) -> tuple[PairRequest, int]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_number]))
    image = str(paths[int(rng.integers(len(paths)))])
    values = rng.integers(0, 2**31 - 1, size=8).tolist()
    u_a = float(rng.random())
    u_b = float(rng.random())
    joint_prob = float(config.get("joint_high_noise_prob", 0.0))
    tie_prob = float(config.get("ratio_tie_prob", 0.0))
    if joint_prob > 0.0 and tie_prob > 0.0:
        raise ValueError("ratio_tie_prob and joint_high_noise_prob cannot both be > 0")
    schedule = config["schedule"]
    joint = False
    if joint_prob > 0.0:
        u_joint = float(rng.random())
        r_lim = ratio_limit(step, schedule)
        r_min = float(config.get("joint_high_noise_min", 32.0))
        joint = r_lim > r_min and u_joint < joint_prob
    elif tie_prob > 0.0:
        u_tie = float(rng.random())
        if u_tie < tie_prob:
            u_b = u_a
    if joint:
        log_min = math.log(r_min)
        log_span = math.log(r_lim) - log_min
        ratio_a = math.exp(log_min + u_a * log_span)
        ratio_b = math.exp(log_min + u_b * log_span)
    else:
        ratio_a = sample_ratio(step, u_a, schedule)
        ratio_b = sample_ratio(step, u_b, schedule)
    contract_ref = int(rng.integers(2)) if config.get("input_contract", "none") == "v1" else 0
    if config.get("independent_rgb_gain", False):
        gain_seeds = np.random.SeedSequence([values[7], 1]).generate_state(2, dtype=np.uint32)
        rgb_gain = sample_rgb_gain(int(gain_seeds[0]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
        rgb_gain_b = sample_rgb_gain(int(gain_seeds[1]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
        return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=rgb_gain, rgb_gain_b=rgb_gain_b, contract_ref=contract_ref), values[6]
    rgb_gain = sample_rgb_gain(values[7])
    return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=rgb_gain, contract_ref=contract_ref), values[6]


def point_pairs(teacher_features: list[dict[str, torch.Tensor]], pair: dict[str, Any], seed: int, device: torch.device):
    valid = pair["valid_pixels"][:, 0].cpu().numpy()
    a, b, counts = sample_correspondences(
        teacher_features[0]["points"].cpu().numpy(),
        teacher_features[1]["points"].cpu().numpy(),
        pair["homography"].cpu().numpy(),
        valid[0],
        valid[1],
        np.random.default_rng(seed),
    )
    return (torch.from_numpy(a).to(device), torch.from_numpy(b).to(device)), counts


class _MicrobatchPrefetcher:
    """Deterministic multi-threaded CPU prefetcher for crop_rgb + dual-view appearance."""

    def __init__(
        self,
        paths: list[Path],
        config: dict[str, Any],
        start_step: int,
        stop_step: int,
        *,
        workers: int = 8,
        prefetch_microbatches: int = 4,
    ) -> None:
        self.paths = paths
        self.config = config
        self.batch_pairs = int(config["batch_pairs"])
        self.accumulation = int(config["accumulation"])
        self.effective_batch = self.batch_pairs * self.accumulation
        self.stop_step = stop_step
        self._next_step = start_step
        self._next_micro = 0
        self._executor = ThreadPoolExecutor(max_workers=workers)
        self._queue: deque[tuple[int, int, list[PairRequest], list[int], list[Future]]] = deque()
        for _ in range(prefetch_microbatches):
            if not self._enqueue_one():
                break

    def _enqueue_one(self) -> bool:
        if self._next_step >= self.stop_step:
            return False
        step_index = self._next_step
        micro = self._next_micro
        cursor = step_index * self.effective_batch + micro * self.batch_pairs
        requests: list[PairRequest] = []
        corr_seeds: list[int] = []
        futures: list[Future] = []
        noop_prob = float(self.config.get("appearance_noop_prob", 0.70))
        for slot in range(self.batch_pairs):
            req, cseed = training_request(self.paths, self.config["seed"], cursor + slot, step_index, self.config)
            requests.append(req)
            corr_seeds.append(cseed)
            futures.append(self._executor.submit(prepare_pair_images, req, appearance_noop_prob=noop_prob))
        self._queue.append((step_index, micro, requests, corr_seeds, futures))
        self._next_micro += 1
        if self._next_micro >= self.accumulation:
            self._next_micro = 0
            self._next_step += 1
        return True

    def next(self, expected_step: int, expected_micro: int) -> tuple[list[PairRequest], list[int], list[tuple[np.ndarray, dict]]]:
        step_index, micro, requests, corr_seeds, futures = self._queue.popleft()
        if step_index != expected_step or micro != expected_micro:
            raise RuntimeError(f"prefetcher desync: got ({step_index}, {micro}), expected ({expected_step}, {expected_micro})")
        self._enqueue_one()
        prepared = [f.result() for f in futures]
        return requests, corr_seeds, prepared

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def make_microbatch(
    generator: PairGenerator,
    teacher: torch.nn.Module,
    paths: list[Path],
    config: dict[str, Any],
    step: int,
    cursor: int,
    device: torch.device,
    *,
    prefetched: tuple[list[PairRequest], list[int], list[tuple[np.ndarray, dict]]] | None = None,
    sync_counts: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    active = matching_coefficient(step, config["schedule"]) > 0
    if prefetched is None:
        requests, corr_seeds = [], []
        for slot in range(config["batch_pairs"]):
            req, corr_seed = training_request(paths, config["seed"], cursor + slot, step, config)
            requests.append(req)
            corr_seeds.append(corr_seed)
        prepared_images = None
    else:
        requests, corr_seeds, prepared_images = prefetched

    clean_options = {"return_clean_packed": True} if distill_coefficient(step, config["schedule"]) > 0 else {}
    generated = generator.generate_batch(requests, prepared_images=prepared_images, **clean_options)
    matches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    counts: list[dict[str, int]] = []
    corr_valid = generated.get("valid_pixels_corr", generated["valid_pixels"])
    with torch.no_grad():
        logits = teacher_logits_only(teacher, generated["srgb_gray"])
        if active:
            keypoints = extract_keypoints_numpy(logits, valid=corr_valid[:, 0])
            valid_np = corr_valid[:, 0].cpu().numpy()
            orig_valid_np = (
                generated["valid_pixels"][:, 0].cpu().numpy()
                if "valid_pixels_corr" in generated
                else valid_np
            )
            homographies_np = generated["homographies"].cpu().numpy()
            matches = []
            for i, corr_seed in enumerate(corr_seeds):
                try:
                    a, b, count = sample_correspondences(
                        keypoints[2 * i],
                        keypoints[2 * i + 1],
                        homographies_np[i],
                        valid_np[2 * i],
                        valid_np[2 * i + 1],
                        np.random.default_rng(corr_seed),
                    )
                except ValueError:
                    if "valid_pixels_corr" not in generated:
                        raise
                    fb_kp = extract_keypoints_numpy(
                        logits[2 * i : 2 * i + 2],
                        valid=generated["valid_pixels"][2 * i : 2 * i + 2, 0],
                    )
                    a, b, count = sample_correspondences(
                        fb_kp[0],
                        fb_kp[1],
                        homographies_np[i],
                        orig_valid_np[2 * i],
                        orig_valid_np[2 * i + 1],
                        np.random.default_rng(corr_seed),
                    )
                matches.append((
                    torch.from_numpy(a).to(device, non_blocking=True),
                    torch.from_numpy(b).to(device, non_blocking=True),
                ))
                counts.append(count)

    gray_valid_pixels = generated.get("valid_pixels_gray", generated["valid_pixels"])
    batch: dict[str, Any] = {
        "packed": generated["packed"],
        "clean_gray": generated["clean_gray"],
        "valid_cells": generated["valid_cells"],
        "valid_pixels": gray_valid_pixels,
        "teacher_logits": logits,
        "matches": matches,
        "ratios": generated["ratios"],
    }
    if "clean_packed" in generated:
        batch["clean_packed"] = generated["clean_packed"]
    vc_sum = batch["valid_cells"].sum()
    vp_sum = batch["valid_pixels"].sum()
    measured = {
        "ratios": generated["ratios"],
        "correspondences": sum(len(a) for a, _ in matches) if matches is not None else None,
        "teacher_points": sum(c["teacher_a"] + c["teacher_b"] for c in counts) if active else None,
        "uniform_points": sum(c["uniform"] for c in counts) if active else None,
        "valid_cells": int(vc_sum) if sync_counts else vc_sum,
        "valid_pixels": int(vp_sum) if sync_counts else vp_sum,
        "contract_stats": generated.get("contract_stats"),
        "hdr_stats": generated.get("hdr_stats"),
        "wb_stats": generated.get("wb_stats"),
    }
    return batch, measured


def check_training_output(output: Path, resume: str | Path | None) -> None:
    if resume is None and output.exists() and any(output.iterdir()):
        raise RuntimeError("training output already contains a run; choose a new directory or --resume")


def reconcile_logs(output: Path, step: int) -> None:
    """Trim scalar records beyond the recovered checkpoint step, archiving originals."""
    path = output / "scalars.jsonl"
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    kept = [r for r in rows if r["step"] <= step]
    if [r["step"] for r in kept] != list(range(1, step + 1)):
        raise RuntimeError("scalar history has missing or duplicate steps before checkpoint")
    if len(kept) != len(rows):
        archive = output / f"scalars_before_recovery_{time.time_ns()}.jsonl"
        archive.write_text("\n".join(lines) + "\n")
        path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in kept))


def update_best(best: dict[str, Any], phase: str, detection: dict[str, Any], geometry: dict[str, Any] | None) -> tuple[bool, bool]:
    new_det = (
        phase == "A"
        and detection.get("full_protocol", False)
        and detection.get("teacher_recall_1px") is not None
        and (best["det"] is None or detection["teacher_recall_1px"] > best["det"])
    )
    new_geometry = (
        phase == "C"
        and geometry is not None
        and geometry.get("full_protocol", False)
        and (best["geometry"] is None or geometry["score"] > best["geometry"])
    )
    if new_det:
        best["det"] = detection["teacher_recall_1px"]
    if new_geometry:
        best["geometry"] = geometry["score"]
    return new_det, new_geometry


def retain_checkpoints(output: Path, boundaries: set[int], *, keep_recent: int = 3) -> None:
    protected = {
        p.resolve()
        for name in ("latest.pt", "best_det.pt", "best_geometry.pt")
        if (p := output / name).exists()
    }
    ordinary = [
        p for p in sorted(output.glob("checkpoint_step_*.pt"))
        if int(p.stem.split("_")[-1]) not in boundaries
    ]
    for p in ordinary[:-keep_recent]:
        if p.resolve() not in protected:
            p.unlink()


@torch.no_grad()
def recalibrate_bn(
    model: RawFeatureExtractor,
    generator: PairGenerator,
    paths: list[Path],
    config: dict[str, Any],
    device: torch.device,
    *,
    num_pairs: int = 256,
) -> RawFeatureExtractor:
    """Recompute exact cumulative BN running statistics on balanced train2017 samples (copy only)."""
    recalibrated = copy.deepcopy(model).to(device).train()
    for module in recalibrated.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None
    rng = np.random.default_rng(int(config["seed"]) + 99991)
    indices = rng.choice(len(paths), size=min(num_pairs, len(paths)), replace=False)
    batch_pairs = int(config["batch_pairs"])
    noop_prob = float(config.get("appearance_noop_prob", 0.70))
    indep_gain = bool(config.get("independent_rgb_gain", False))
    use_contract = config.get("input_contract", "none") == "v1"
    tie_prob = float(config.get("ratio_tie_prob", 0.0))
    for start in range(0, len(indices), batch_pairs):
        reqs = []
        for offset, idx in enumerate(indices[start : start + batch_pairs]):
            seeds = rng.integers(0, 2**31 - 1, size=7).tolist()
            is_clean = ((start + offset) % 10 == 0)
            if is_clean:
                ra = rb = 1.0
            else:
                u_a = float(rng.random())
                u_b = float(rng.random())
                if tie_prob > 0.0 and float(rng.random()) < tie_prob:
                    u_b = u_a
                ra = math.exp(u_a * math.log(100.0))
                rb = math.exp(u_b * math.log(100.0))
            contract_ref = int(rng.integers(2)) if use_contract else 0
            if indep_gain:
                gseeds = np.random.SeedSequence([seeds[6], 1]).generate_state(2, dtype=np.uint32)
                ga = sample_rgb_gain(int(gseeds[0]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
                gb = sample_rgb_gain(int(gseeds[1]), mean=0.75, std=0.25, min_inv_gain=0.15, max_inv_gain=1.25)
            else:
                ga = sample_rgb_gain(seeds[6])
                gb = None
            reqs.append(PairRequest(
                str(paths[int(idx)]), *seeds[:6], ra, rb, clean=is_clean,
                rgb_gain=ga, rgb_gain_b=gb, contract_ref=contract_ref,
            ))
        prepared = [prepare_pair_images(r, appearance_noop_prob=noop_prob) for r in reqs]
        generated = generator.generate_batch(reqs, prepared_images=prepared)
        recalibrated(generated["packed"].to(device), compute_descriptors=True)
    recalibrated.eval()
    return recalibrated


def _has_validation_assets(config: dict[str, Any]) -> bool:
    manifest = config.get("validation_manifest")
    cache = config.get("validation_cache")
    return bool(manifest and cache and Path(manifest).is_file() and Path(cache).is_dir())


def train(
    config_path: str | Path,
    *,
    resume: str | Path | None = None,
    max_updates: int | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    from .analysis import analyze_run
    from .diagnostics import diagnose_model, gradient_probe

    config = load_config(config_path)
    if output_root is not None:
        config["output"] = str(output_root)
    output = Path(config["output"])
    check_training_output(output, resume)

    stop = config["schedule"]["updates"] if max_updates is None else max_updates
    if not 1 <= stop <= config["schedule"]["updates"]:
        raise ValueError("max_updates must lie within [1, schedule.updates]")

    preflight = formal_preflight(config)
    device = torch.device(config["device"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])

    paths = training_paths(config)
    student = RawFeatureExtractor(
        bn_momentum=float(config.get("bn_momentum", 0.1)),
        s2_skip_mode=str(config.get("s2_skip_mode", "none")),
    ).to(device)
    optimizer = make_optimizer(student, config)
    teacher = load_teacher(config["superpoint_repo"], device)
    input_contract = str(config.get("input_contract", "none"))
    eld_black_level_fix = bool(config.get("eld_black_level_fix", False))
    hdr_prob = float(config.get("hdr_prob", 0.0))
    hdr_glare_cap = float(config.get("hdr_glare_cap", 0.0))
    student_soft_knee = float(config.get("student_soft_knee", 1.0))
    wb_random_prob = float(config.get("wb_random_prob", 0.0))
    generator = PairGenerator(
        CanonELD(config["eld_calibration"]),
        device,
        geometry_preset=str(config.get("geometry_preset", "v2")),
        appearance_noop_prob=float(config.get("appearance_noop_prob", 0.70)),
        input_contract=input_contract,
        eld_black_level_fix=eld_black_level_fix,
        hdr_prob=hdr_prob,
        hdr_glare_cap=hdr_glare_cap,
        student_soft_knee=student_soft_knee,
        wb_random_prob=wb_random_prob,
        wb_red_range=config.get("wb_red_range", [1.10, 2.60]),
        wb_blue_range=config.get("wb_blue_range", [1.10, 4.00]),
    )

    step, clipped_count, best, validation = 0, 0, {"det": None, "geometry": None}, None
    output.mkdir(parents=True, exist_ok=True)

    if resume is not None:
        resume_path = resolve_resume_path(resume, output)
        state = load_checkpoint(resume_path, student, optimizer, config, device=device)
        step = state["step"]
        clipped_count = state["clipped_count"]
        best = state["best"]
        validation = state["validation"]
        reconcile_logs(output, step)
        with (output / "resume_events.jsonl").open("a") as log:
            log.write(json.dumps({
                "step": step,
                "checkpoint": str(resume_path),
                "gpu": torch.cuda.get_device_name(device),
                "resumed_utc": datetime.now(timezone.utc).isoformat(),
            }) + "\n")
    else:
        write_json(output / "run_manifest.json", {
            "command": sys.argv,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "preflight": preflight,
        })
        write_json(output / "resolved_config.json", config)

    if stop < step:
        raise ValueError(f"max_updates ({stop}) precedes restored step ({step})")

    set_training_mode(student, config, step)
    effective_batch = config["batch_pairs"] * config["accumulation"]
    accumulation = config["accumulation"]
    grad_clip = float(config["gradient_clip"])
    high_noise_min = float(config.get("joint_high_noise_min", 32.0))
    det_updates = config["schedule"]["detection_updates"]
    desc_warmup = config["schedule"].get("descriptor_warmup", 0)
    boundaries = {
        det_updates,
        det_updates + desc_warmup,
        det_updates + desc_warmup + config["schedule"]["matching_ramp"],
        config["schedule"]["updates"],
    }
    can_validate = _has_validation_assets(config)

    writer = _make_writer(output / "tensorboard", purge_step=step + 1 if resume else None)
    scalar_log = (output / "scalars.jsonl").open("a")
    checkpoint_seconds, validation_seconds = [], []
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

    prefetcher = _MicrobatchPrefetcher(paths, config, step, stop)
    try:
        for step_index in range(step, stop):
            if stop_requested:
                break
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            schedule = update_schedule(step_index, config["schedule"])
            completed = step_index + 1
            set_training_mode(student, config, step_index)
            for group in optimizer.param_groups:
                group["lr"] = schedule["lr"]
            optimizer.zero_grad(set_to_none=True)

            loss_tensors: dict[str, torch.Tensor | None] = {
                name: None
                for name in ("det", "occupancy", "position", "gray", "match", "distill", "total", "teacher_mass", "position_scale")
            }
            counts: dict[str, int | None] = {
                k: None if k in ("correspondences", "teacher_points", "uniform_points") and schedule["matching_weight"] == 0 else 0
                for k in ("correspondences", "teacher_points", "uniform_points")
            }
            valid_cells_total: torch.Tensor | None = None
            valid_pixels_total: torch.Tensor | None = None
            ratios: list[float] = []
            contract_ref_ratios: list[float] = []
            contract_g0_list: list[torch.Tensor] = []
            contract_g_sig_list: list[torch.Tensor] = []
            contract_g_noise_list: list[torch.Tensor] = []
            contract_knee_active: torch.Tensor | None = None
            contract_knee_total = 0
            contract_p50_list: list[torch.Tensor] = []
            contract_p99_list: list[torch.Tensor] = []
            contract_ref_p50_list: list[torch.Tensor] = []
            contract_nonref_p50_list: list[torch.Tensor] = []
            contract_p50_ratio_list: list[torch.Tensor] = []
            hdr_pairs_total = 0
            hdr_total_pairs = 0
            hdr_sat_pixels_total: torch.Tensor | None = None
            hdr_valid_pixels_total: torch.Tensor | None = None
            soft_knee_active_total: torch.Tensor | None = None
            soft_knee_total_pixels = 0
            wb_rand_pairs_total = 0
            wb_total_pairs = 0
            wb_red_all: list[float] = []
            wb_blue_all: list[float] = []
            probe = completed == 1 or completed in boundaries or completed % config["probe_interval"] == 0
            batches = []

            for micro in range(accumulation):
                cursor = step_index * effective_batch + micro * config["batch_pairs"]
                prefetched = prefetcher.next(step_index, micro)
                batch, observed = make_microbatch(
                    generator, teacher, paths, config, step_index, cursor, device,
                    prefetched=prefetched, sync_counts=False,
                )
                if probe:
                    batches.append(batch)
                out = student(batch["packed"], compute_descriptors=schedule["matching_weight"] > 0)
                clean_desc = None
                if schedule["distill_weight"] > 0:
                    clean_desc = clean_descriptor_targets(student, batch["clean_packed"])
                losses = pair_losses(
                    out,
                    batch["teacher_logits"],
                    batch["valid_cells"],
                    batch["clean_gray"],
                    batch["valid_pixels"],
                    batch["matches"],
                    schedule["matching_weight"],
                    gray_weight=schedule["gray_weight"],
                    gray_loss_type=str(config.get("gray_loss_type", "v2")),
                    ratios=batch["ratios"],
                    gray_grad_weight=float(config.get("gray_grad_weight", 2.0)),
                    gray_min_ratio_weight=float(config.get("gray_min_ratio_weight", 0.2)),
                    backbone_frozen=bool(schedule.get("backbone_frozen", False)),
                    check_valid=False,
                    clean_descriptors=clean_desc,
                    distill_weight=schedule["distill_weight"],
                )
                (losses["total"] / accumulation).backward()
                for name in loss_tensors:
                    val = losses[name]
                    if val is not None:
                        v = val.detach()
                        loss_tensors[name] = v if loss_tensors[name] is None else (loss_tensors[name] + v)
                ratios.extend(observed["ratios"])
                for name in counts:
                    if observed[name] is not None:
                        counts[name] = int(counts[name]) + int(observed[name])
                vc = observed["valid_cells"]
                vp = observed["valid_pixels"]
                valid_cells_total = vc if valid_cells_total is None else (valid_cells_total + vc)
                valid_pixels_total = vp if valid_pixels_total is None else (valid_pixels_total + vp)
                cs = observed.get("contract_stats")
                if cs is not None:
                    contract_ref_ratios.extend(cs["ref_ratios"])
                    contract_g0_list.append(cs["g0"])
                    contract_g_sig_list.append(cs["g_sig"])
                    contract_g_noise_list.append(cs["g_noise"])
                    ka = cs["knee_active_pixels"]
                    contract_knee_active = ka if contract_knee_active is None else (contract_knee_active + ka)
                    contract_knee_total += int(cs["knee_total_pixels"])
                    contract_p50_list.append(cs["p50"])
                    contract_p99_list.append(cs["p99"])
                    if "ref_p50" in cs:
                        contract_ref_p50_list.append(cs["ref_p50"])
                        contract_nonref_p50_list.append(cs["nonref_p50"])
                        contract_p50_ratio_list.append(cs["nonref_ref_p50_ratio"])
                hs = observed.get("hdr_stats")
                if hs is not None:
                    hdr_pairs_total += int(hs["hdr_pairs"])
                    hdr_total_pairs += int(hs["total_pairs"])
                    if hs["hdr_sat_pixels"] is not None:
                        sp = hs["hdr_sat_pixels"]
                        vp_h = hs["hdr_valid_pixels"]
                        hdr_sat_pixels_total = sp if hdr_sat_pixels_total is None else (hdr_sat_pixels_total + sp)
                        hdr_valid_pixels_total = vp_h if hdr_valid_pixels_total is None else (hdr_valid_pixels_total + vp_h)
                    if hs["knee_active_pixels"] is not None:
                        kp = hs["knee_active_pixels"]
                        soft_knee_active_total = kp if soft_knee_active_total is None else (soft_knee_active_total + kp)
                        soft_knee_total_pixels += int(hs["knee_total_pixels"])
                ws = observed.get("wb_stats")
                if ws is not None:
                    wb_rand_pairs_total += int(ws["randomized_pairs"])
                    wb_total_pairs += int(ws["total_pairs"])
                    wb_red_all.extend(ws["wb_red"])
                    wb_blue_all.extend(ws["wb_blue"])

            totals: dict[str, float | None] = {
                name: None if tensor is None else float(tensor / accumulation)
                for name, tensor in loss_tensors.items()
            }
            if totals["total"] is None or not math.isfinite(totals["total"]):
                raise FloatingPointError(f"nonfinite loss at step {completed}")
            counts["valid_cells"] = int(valid_cells_total) if valid_cells_total is not None else 0
            counts["valid_pixels"] = int(valid_pixels_total) if valid_pixels_total is not None else 0

            norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip, error_if_nonfinite=True))
            clipped_count += int(norm > grad_clip)
            optimizer.step()
            completed_step = completed
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started

            ratio_pairs = list(zip(ratios[::2], ratios[1::2], strict=True))
            tied_pairs = sum(a == b for a, b in ratio_pairs)
            contract_log: dict[str, Any] = {}
            if contract_g0_list:
                g0_vals = torch.cat(contract_g0_list).detach().cpu().tolist()
                g_sig_vals = torch.cat(contract_g_sig_list).detach().cpu().tolist()
                g_noise_vals = torch.cat(contract_g_noise_list).detach().cpu().tolist()
                g_min_val = float(CONTRACT_V1["g_min"])
                p50_extra: dict[str, Any] = {}
                p50_pairs: dict[str, Any] = {}
                if contract_p50_ratio_list:
                    ref_p50_vals = torch.cat(contract_ref_p50_list).detach().cpu().tolist()
                    nonref_p50_vals = torch.cat(contract_nonref_p50_list).detach().cpu().tolist()
                    p50_ratio_vals = torch.cat(contract_p50_ratio_list).detach().cpu().tolist()
                    p50_extra = {
                        "contract_nonref_ref_p50_ratio_mean": float(np.mean(p50_ratio_vals)),
                        "contract_nonref_ref_p50_ratio_min": float(min(p50_ratio_vals)),
                        "contract_nonref_ref_p50_ratio_max": float(max(p50_ratio_vals)),
                    }
                    p50_pairs = {
                        "ref_p50": [float(x) for x in ref_p50_vals],
                        "nonref_p50": [float(x) for x in nonref_p50_vals],
                        "nonref_ref_p50_ratio": [float(x) for x in p50_ratio_vals],
                    }
                contract_log = {
                    "contract_g0_mean": float(np.mean(g0_vals)),
                    "contract_g0_min": float(min(g0_vals)),
                    "contract_g0_max": float(max(g0_vals)),
                    "contract_g_sig_mean": float(np.mean(g_sig_vals)),
                    "contract_g_noise_mean": float(np.mean(g_noise_vals)),
                    "contract_noise_cap_frac": float(np.mean([gn < gs for gn, gs in zip(g_noise_vals, g_sig_vals)])),
                    "contract_g_min_frac": float(np.mean([g0 <= g_min_val + 1e-7 for g0 in g0_vals])),
                    "contract_knee_pixel_frac": float(contract_knee_active) / max(1, contract_knee_total),
                    "contract_input_p50": float(torch.stack(contract_p50_list).mean()),
                    "contract_input_p99": float(torch.stack(contract_p99_list).mean()),
                    **p50_extra,
                    "contract_pairs": {
                        "ref_ratio": [float(r) for r in contract_ref_ratios],
                        "g0": [float(x) for x in g0_vals],
                        "g_sig": [float(x) for x in g_sig_vals],
                        "g_noise": [float(x) for x in g_noise_vals],
                        **p50_pairs,
                    },
                }
            row = {
                "step": completed,
                **schedule,
                "det_weight": 1.0,
                "match_available": totals["match"] is not None,
                "sample_cursor": completed * effective_batch,
                "ratio_min": min(ratios),
                "ratio_mean": float(np.mean(ratios)),
                "ratio_max": max(ratios),
                "tied_ratio_pairs": tied_pairs,
                "tied_ratio_fraction": tied_pairs / len(ratio_pairs),
                "joint_high_noise_pairs": sum(min(a, b) >= high_noise_min for a, b in ratio_pairs),
                "both_ge64_pairs": sum(min(a, b) >= 64.0 for a, b in ratio_pairs),
                "ratio_counts": {
                    label: sum(low <= r < high for r in ratios)
                    for label, low, high in (
                        ("[1,4)", 1.0, 4.0),
                        ("[4,16)", 4.0, 16.0),
                        ("[16,64)", 16.0, 64.0),
                        ("[64,100]", 64.0, 100.000001),
                    )
                },
                **{f"loss_{k}": v for k, v in totals.items() if k not in ("teacher_mass", "position_scale")},
                "teacher_mass": totals["teacher_mass"],
                "position_scale": totals["position_scale"],
                "loss_gray_weighted": float(schedule["gray_weight"]) * float(totals["gray"]),
                "loss_match_weighted": None if totals["match"] is None else schedule["matching_weight"] * float(totals["match"]),
                "loss_distill_weighted": None if totals["distill"] is None else schedule["distill_weight"] * totals["distill"],
                "gradient_norm_before_clip": norm,
                "clip_factor": min(1.0, grad_clip / (norm + 1e-6)),
                "clipped": norm > grad_clip,
                "clipped_count": clipped_count,
                "clip_frequency": clipped_count / completed,
                "update_seconds": seconds,
                "pairs_per_second": effective_batch / seconds,
                "max_memory_bytes": torch.cuda.max_memory_allocated(device),
                **counts,
                **contract_log,
            }
            if hdr_prob > 0.0:
                row["hdr_pair_frac"] = hdr_pairs_total / max(1, hdr_total_pairs)
                row["hdr_sat_pixel_frac"] = (
                    float(hdr_sat_pixels_total) / max(1, int(hdr_valid_pixels_total))
                    if hdr_sat_pixels_total is not None and hdr_valid_pixels_total is not None
                    else 0.0
                )
            if student_soft_knee < 1.0:
                row["soft_knee_pixel_frac"] = (
                    float(soft_knee_active_total) / max(1, soft_knee_total_pixels)
                    if soft_knee_active_total is not None
                    else 0.0
                )
            if wb_random_prob > 0.0:
                row["wb_randomized_frac"] = wb_rand_pairs_total / max(1, wb_total_pairs)
                row["wb_red_mean"] = float(np.mean(wb_red_all))
                row["wb_blue_mean"] = float(np.mean(wb_blue_all))
                row["wb_blue_p90"] = float(np.quantile(wb_blue_all, 0.90))
            if student.s2_skip_mode == "dual":
                assert isinstance(student.detector_skip, torch.nn.Sequential)
                assert isinstance(student.descriptor_skip, torch.nn.Sequential)
                row["det_skip_gamma_abs_mean"] = float(student.detector_skip[1].weight.detach().abs().mean())
                row["desc_skip_gamma_abs_mean"] = float(student.descriptor_skip[1].weight.detach().abs().mean())
            scalar_log.write(json.dumps(row, allow_nan=False) + "\n")
            scalar_log.flush()

            if completed == 1 or completed % config["log_interval"] == 0 or completed == stop or completed in boundaries:
                for key, value in row.items():
                    if key != "step" and isinstance(value, (int, float)):
                        writer.add_scalar(key, int(value) if isinstance(value, bool) else value, completed)
                for label, value in row["ratio_counts"].items():
                    writer.add_scalar("ratio_counts/" + label, value, completed)
                writer.add_text("phase", schedule["phase"], completed)
                print(json.dumps(row, allow_nan=False), flush=True)
                writer.flush()

            if probe:
                rng = capture_rng(device)
                try:
                    probe_report = gradient_probe(student, batches, config, step_index, optimizer)
                    write_json(output / "probes" / f"step_{completed:06d}.json", probe_report)
                finally:
                    restore_rng(rng, device)
                batches.clear()

            new_det = new_geometry = False
            should_validate = completed in boundaries or completed % config["validation_interval"] == 0
            should_diagnose = can_validate and (should_validate or completed % config["diagnostic_interval"] == 0)
            if should_diagnose:
                rng = capture_rng(device)
                start_validation = time.perf_counter()
                try:
                    tested = copy.deepcopy(student).eval()
                    images = config["validation_images"] if should_validate else config["diagnostic_images"]
                    detection = diagnose_model(
                        tested,
                        teacher,
                        config,
                        output / "diagnostics" / f"step_{completed:06d}",
                        completed,
                        images=images,
                        geometry=schedule["phase"] != "A",
                    )
                    geometry = None
                    if should_validate and schedule["phase"] != "A":
                        baseline_summary = config.get("baseline_summary")
                        if baseline_summary and not Path(baseline_summary).is_file():
                            baseline_summary = None
                        val_contract = config.get("validation_input_contract") or input_contract
                        val_oracle = eld_black_level_fix and (val_contract == "none")
                        val_threshold = float(config.get("validation_threshold", 0.005))
                        val_lowe_ratio = config.get("validation_lowe_ratio")
                        geometry = evaluate(
                            config["validation_manifest"],
                            config["validation_cache"],
                            output / "validation" / f"step_{completed:06d}",
                            model=tested,
                            baseline_summary=baseline_summary,
                            max_images=config["validation_images"],
                            input_contract=val_contract,
                            oracle_rescale=val_oracle,
                            threshold=val_threshold,
                            lowe_ratio=val_lowe_ratio,
                        )
                    validation = {"step": completed, "phase": schedule["phase"], "detection": detection, "geometry": geometry}
                    write_json(output / "validation" / f"step_{completed:06d}" / "selection.json", validation)
                    new_det, new_geometry = update_best(best, schedule["phase"], detection, geometry)
                    for label, value in [
                        ("teacher_recall_1px", detection["teacher_recall_1px"]),
                        ("geometry_score", geometry["score"] if geometry else None),
                    ]:
                        if value is not None:
                            writer.add_scalar("validation/" + label, value, completed)
                    del tested
                finally:
                    restore_rng(rng, device)
                validation_seconds.append({"step": completed, "seconds": time.perf_counter() - start_validation})
                analyze_run(output)

            should_save = (
                stop_requested
                or completed in boundaries
                or completed % config["checkpoint_interval"] == 0
                or completed == stop
            )
            if should_save:
                checkpoint = output / f"checkpoint_step_{completed:06d}.pt"
                start_save = time.perf_counter()
                payload = build_checkpoint(
                    student,
                    optimizer,
                    config,
                    completed,
                    best,
                    clipped_count,
                    validation=validation,
                    device=device,
                )
                save_checkpoint(checkpoint, payload)
                link_checkpoint(output, "latest.pt", checkpoint)
                if new_det:
                    link_checkpoint(output, "best_det.pt", checkpoint)
                if new_geometry:
                    link_checkpoint(output, "best_geometry.pt", checkpoint)
                retain_checkpoints(output, boundaries)
                checkpoint_seconds.append({"step": completed, "seconds": time.perf_counter() - start_save})
                if stop_requested:
                    break
    finally:
        prefetcher.close()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        scalar_log.close()
        writer.close()
        with (output / "overhead.jsonl").open("a") as log:
            log.write(json.dumps({
                "resumed_from": step,
                "completed_updates": completed_step,
                "stopped_early": stop_requested,
                "validation": validation_seconds,
                "checkpoint": checkpoint_seconds,
            }) + "\n")

    bn_recal_summary = None
    recal_pairs = int(config.get("recalibrate_bn_pairs", 0))
    if completed_step == stop and recal_pairs > 0:
        recalibrated = recalibrate_bn(student, generator, paths, config, device, num_pairs=recal_pairs)
        recal_ckpt = output / f"checkpoint_step_{completed_step:06d}_bnrecal.pt"
        recal_payload = build_checkpoint(
            recalibrated,
            optimizer,
            config,
            completed_step,
            best,
            clipped_count,
            validation=validation,
            device=device,
        )
        save_checkpoint(recal_ckpt, recal_payload)
        if can_validate and update_schedule(max(0, completed_step - 1), config["schedule"])["phase"] != "A":
            baseline_summary = config.get("baseline_summary")
            if baseline_summary and not Path(baseline_summary).is_file():
                baseline_summary = None
            val_contract = config.get("validation_input_contract") or input_contract
            val_oracle = eld_black_level_fix and (val_contract == "none")
            val_threshold = float(config.get("validation_threshold", 0.005))
            val_lowe_ratio = config.get("validation_lowe_ratio")
            bn_recal_summary = evaluate(
                config["validation_manifest"],
                config["validation_cache"],
                output / "validation" / f"step_{completed_step:06d}_bnrecal",
                model=recalibrated,
                baseline_summary=baseline_summary,
                max_images=config["validation_images"],
                input_contract=val_contract,
                oracle_rescale=val_oracle,
                threshold=val_threshold,
                lowe_ratio=val_lowe_ratio,
            )
            print(json.dumps({"event": "bn_recalibration", "step": completed_step, "score": bn_recal_summary["score"]}), flush=True)
        del recalibrated

    if completed_step > 0:
        analyze_run(output)
    return {
        "completed_updates": completed_step,
        "new_updates": completed_step - step,
        "stopped_early": stop_requested,
        "output": str(output),
        "best": best,
        "bn_recal_score": None if bn_recal_summary is None else bn_recal_summary["score"],
    }
