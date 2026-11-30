"""FP32 staged trainer with Unprocessing synthesis, deterministic cursor, and clean resume."""

from __future__ import annotations

import copy
import json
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
from .correspondences import sample_correspondences
from .data import PairGenerator, PairRequest, image_paths
from .features import extract_features
from .losses import pair_losses
from .model import RawFeatureExtractor
from .noise import CanonELD
from .runtime import configure_fp32
from .schedules import matching_coefficient, sample_ratio, update_schedule
from .sensor import sample_rgb_gain
from .teacher import load_teacher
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
    model.train()
    active = matching_coefficient(step, config["schedule"]) > 0
    model.descriptor.train(active)
    model.descriptor.requires_grad_(active)
    if not active:
        for p in model.descriptor.parameters():
            p.grad = None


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
    ratio_a = sample_ratio(step, float(rng.random()), config["schedule"])
    ratio_b = sample_ratio(step, float(rng.random()), config["schedule"])
    rgb_gain = sample_rgb_gain(values[7])
    return PairRequest(image, *values[:6], ratio_a, ratio_b, rgb_gain=rgb_gain), values[6]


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


def make_microbatch(
    generator: PairGenerator,
    teacher: torch.nn.Module,
    paths: list[Path],
    config: dict[str, Any],
    step: int,
    cursor: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    active = matching_coefficient(step, config["schedule"]) > 0
    pairs, logits_list, matches, counts, ratios = [], [], [], [], []
    for slot in range(config["batch_pairs"]):
        request, corr_seed = training_request(paths, config["seed"], cursor + slot, step, config)
        pair = generator.generate(request)
        with torch.no_grad():
            logits, grid = teacher(pair["srgb_gray"])
            if active:
                features = extract_features(logits, grid, valid=pair["valid_pixels"][:, 0])
                points, count = point_pairs(features, pair, corr_seed, device)
                matches.append(points)
                counts.append(count)
        pairs.append(pair)
        logits_list.append(logits)
        ratios.extend(pair["ratios"])
    batch: dict[str, Any] = {
        name: torch.cat([p[name] for p in pairs])
        for name in ("packed", "clean_gray", "valid_cells", "valid_pixels")
    }
    batch.update(teacher_logits=torch.cat(logits_list), matches=matches if active else None)
    measured = {
        "ratios": ratios,
        "correspondences": sum(len(a) for a, _ in matches) if active else None,
        "teacher_points": sum(c["teacher_a"] + c["teacher_b"] for c in counts) if active else None,
        "uniform_points": sum(c["uniform"] for c in counts) if active else None,
        "valid_cells": int(batch["valid_cells"].sum()),
        "valid_pixels": int(batch["valid_pixels"].sum()),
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
    student = RawFeatureExtractor().to(device)
    optimizer = make_optimizer(student, config)
    teacher = load_teacher(config["superpoint_repo"], device)
    generator = PairGenerator(CanonELD(config["eld_calibration"]), device)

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
    boundaries = {
        config["schedule"]["detection_updates"],
        config["schedule"]["detection_updates"] + config["schedule"]["matching_ramp"],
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

            totals: dict[str, float | None] = {
                name: None if name == "match" and schedule["matching_weight"] == 0 else 0.0
                for name in ("det", "occupancy", "position", "gray", "match", "total", "teacher_mass", "position_scale")
            }
            counts: dict[str, int | None] = {
                k: None if k in ("correspondences", "teacher_points", "uniform_points") and schedule["matching_weight"] == 0 else 0
                for k in ("correspondences", "teacher_points", "uniform_points", "valid_cells", "valid_pixels")
            }
            ratios: list[float] = []
            probe = completed == 1 or completed in boundaries or completed % config["probe_interval"] == 0
            batches = []

            for micro in range(accumulation):
                cursor = step_index * effective_batch + micro * config["batch_pairs"]
                batch, observed = make_microbatch(generator, teacher, paths, config, step_index, cursor, device)
                if probe:
                    batches.append(batch)
                out = student(batch["packed"], compute_descriptors=schedule["matching_weight"] > 0)
                losses = pair_losses(
                    out,
                    batch["teacher_logits"],
                    batch["valid_cells"],
                    batch["clean_gray"],
                    batch["valid_pixels"],
                    batch["matches"],
                    schedule["matching_weight"],
                )
                if not bool(torch.isfinite(losses["total"])):
                    raise FloatingPointError(f"nonfinite loss at step {completed}, cursor {cursor}")
                (losses["total"] / accumulation).backward()
                for name in totals:
                    if losses[name] is not None:
                        totals[name] = float(totals[name]) + float(losses[name].detach()) / accumulation
                ratios.extend(observed["ratios"])
                for name in counts:
                    if observed[name] is not None:
                        counts[name] = int(counts[name]) + int(observed[name])

            norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip, error_if_nonfinite=True))
            clipped_count += int(norm > grad_clip)
            optimizer.step()
            completed_step = completed
            torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started

            row = {
                "step": completed,
                **schedule,
                "det_weight": 1.0,
                "match_available": totals["match"] is not None,
                "sample_cursor": completed * effective_batch,
                "ratio_min": min(ratios),
                "ratio_mean": float(np.mean(ratios)),
                "ratio_max": max(ratios),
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
                "loss_gray_weighted": 10.0 * float(totals["gray"]),
                "loss_match_weighted": None if totals["match"] is None else schedule["matching_weight"] * float(totals["match"]),
                "gradient_norm_before_clip": norm,
                "clip_factor": min(1.0, grad_clip / (norm + 1e-6)),
                "clipped": norm > grad_clip,
                "clipped_count": clipped_count,
                "clip_frequency": clipped_count / completed,
                "update_seconds": seconds,
                "pairs_per_second": effective_batch / seconds,
                "max_memory_bytes": torch.cuda.max_memory_allocated(device),
                **counts,
            }
            scalar_log.write(json.dumps(row, allow_nan=False) + "\n")
            scalar_log.flush()

            if completed == 1 or completed % config["log_interval"] == 0 or completed == stop or completed in boundaries:
                for key, value in row.items():
                    if key != "step" and isinstance(value, (int, float)):
                        writer.add_scalar(key, value, completed)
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
                        geometry = evaluate(
                            config["validation_manifest"],
                            config["validation_cache"],
                            output / "validation" / f"step_{completed:06d}",
                            model=tested,
                            baseline_summary=baseline_summary,
                            max_images=config["validation_images"],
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

    if completed_step > 0:
        analyze_run(output)
    return {
        "completed_updates": completed_step,
        "new_updates": completed_step - step,
        "stopped_early": stop_requested,
        "output": str(output),
        "best": best,
    }
