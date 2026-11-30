"""Training configuration loading and structural validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REQUIRED_FIELDS = {
    "mode",
    "device",
    "seed",
    "coco_root",
    "superpoint_repo",
    "eld_calibration",
    "output",
    "batch_pairs",
    "accumulation",
    "weight_decay",
    "gradient_clip",
    "log_interval",
    "validation_interval",
    "validation_images",
    "diagnostic_interval",
    "diagnostic_images",
    "checkpoint_interval",
    "probe_interval",
    "schedule",
}
OPTIONAL_FIELDS = {
    "validation_manifest",
    "validation_cache",
    "baseline_summary",
}
SCHEDULE_FIELDS = {
    "updates",
    "detection_updates",
    "matching_ramp",
    "lr_initial",
    "lr_peak",
    "lr_min",
    "lr_warmup",
    "ratio_start",
    "ratio_end",
}


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("configuration file must decode to a mapping")
    unknown = set(config) - (REQUIRED_FIELDS | OPTIONAL_FIELDS)
    missing = REQUIRED_FIELDS - set(config)
    if unknown or missing:
        raise ValueError(f"configuration schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
    for field in OPTIONAL_FIELDS:
        config.setdefault(field, None)

    if config["mode"] not in ("formal", "smoke"):
        raise ValueError("mode must be 'formal' or 'smoke'")

    schedule = config["schedule"]
    if not isinstance(schedule, dict) or set(schedule) != SCHEDULE_FIELDS:
        raise ValueError("schedule fields mismatch")

    updates = schedule["updates"]
    det = schedule["detection_updates"]
    ramp = schedule["matching_ramp"]
    warmup = schedule["lr_warmup"]
    ratio_start = schedule["ratio_start"]
    ratio_end = schedule["ratio_end"]
    if not isinstance(updates, int) or updates <= 0:
        raise ValueError("schedule.updates must be a positive integer")
    if not isinstance(det, int) or not 0 <= det <= updates:
        raise ValueError("schedule.detection_updates must lie in [0, updates]")
    if det < updates and (not isinstance(ramp, int) or ramp <= 0 or det + ramp > updates):
        raise ValueError("schedule.matching_ramp must fit within [detection_updates, updates]")
    if not isinstance(warmup, int) or warmup < 2 or warmup > max(2, updates):
        raise ValueError("schedule.lr_warmup must be an integer >= 2")
    if not isinstance(ratio_start, int) or not isinstance(ratio_end, int) or not 0 <= ratio_start < ratio_end:
        raise ValueError("schedule.ratio_start must be < schedule.ratio_end")
    if not (0 < schedule["lr_min"] <= schedule["lr_peak"] and 0 < schedule["lr_initial"] <= schedule["lr_peak"]):
        raise ValueError("learning rates must satisfy 0 < lr_initial, lr_min <= lr_peak")

    for key in (
        "batch_pairs",
        "accumulation",
        "log_interval",
        "validation_interval",
        "diagnostic_interval",
        "checkpoint_interval",
        "probe_interval",
    ):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["gradient_clip"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("gradient_clip must be positive and weight_decay non-negative")
    return config
