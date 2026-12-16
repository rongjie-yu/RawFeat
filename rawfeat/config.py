"""Pure V4 configuration loading and lightweight validation."""

from __future__ import annotations

import math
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
    "checkpoint_interval",
    "schedule",
}

OPTIONAL_DEFAULTS: dict[str, Any] = {
    "optimizer": "adamw",
    "validation_manifest": "manifests/coco_val2017_seed2027_sym.json",
    "validation_threshold": 0.0005,
    "validation_lowe_ratio": 0.9,
    "bn_momentum": 0.01,
    "s2_skip_mode": "dual",
    "activation": "relu",
    "appearance_noop_prob": 0.40,
    "ratio_tie_prob": 1.0,
    "hdr_prob": 0.30,
    "hdr_glare_cap": 2.5,
    "student_soft_knee": 0.35,
    "wb_random_prob": 0.35,
    "wb_red_range": [1.10, 2.60],
    "wb_blue_range": [1.10, 4.00],
    "gray_grad_weight": 2.0,
    "gray_min_ratio_weight": 0.2,
    "num_workers": 12,
    "compile": False,
}

REQUIRED_SCHEDULE_FIELDS = {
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

OPTIONAL_SCHEDULE_DEFAULTS: dict[str, Any] = {
    "descriptor_warmup": 3000,
    "matching_weight_max": 0.8,
    "gray_weight_initial": 0.1,
    "gray_weight_final": 2.5,
    "gray_warmup": 2000,
}


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("configuration file must decode to a mapping")

    allowed = REQUIRED_FIELDS | set(OPTIONAL_DEFAULTS)
    missing = REQUIRED_FIELDS - set(config)
    unknown = set(config) - allowed
    if missing or unknown:
        raise ValueError(f"configuration schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
    for key, default in OPTIONAL_DEFAULTS.items():
        config.setdefault(key, default if not isinstance(default, list) else list(default))

    if config["optimizer"] not in ("adamw", "muon_adamw"):
        raise ValueError("optimizer must be adamw or muon_adamw")
    if config["mode"] not in ("formal", "smoke"):
        raise ValueError("mode must be 'formal' or 'smoke'")
    if config["s2_skip_mode"] not in ("none", "dual"):
        raise ValueError("s2_skip_mode must be 'none' or 'dual'")
    if config["activation"] not in ("relu", "silu"):
        raise ValueError("activation must be 'relu' or 'silu'")
    if not (0.0 < float(config["bn_momentum"]) <= 1.0):
        raise ValueError("bn_momentum must lie in (0, 1]")
    for key in ("appearance_noop_prob", "ratio_tie_prob", "hdr_prob", "wb_random_prob"):
        if not (0.0 <= float(config[key]) <= 1.0):
            raise ValueError(f"{key} must lie in [0, 1]")
    if not (0.0 < float(config["student_soft_knee"]) <= 1.0):
        raise ValueError("student_soft_knee must lie in (0, 1]")
    if not (math.isfinite(float(config["hdr_glare_cap"])) and float(config["hdr_glare_cap"]) >= 0.0):
        raise ValueError("hdr_glare_cap must be finite and >= 0")
    for range_key in ("wb_red_range", "wb_blue_range"):
        rng = config[range_key]
        if not isinstance(rng, (list, tuple)) or len(rng) != 2 or not (0.0 < float(rng[0]) <= float(rng[1])):
            raise ValueError(f"{range_key} must be [low, high] with 0 < low <= high")
        config[range_key] = [float(rng[0]), float(rng[1])]

    val_lowe = config["validation_lowe_ratio"]
    if val_lowe is not None:
        if not (math.isfinite(float(val_lowe)) and 0.0 < float(val_lowe) <= 1.0):
            raise ValueError("validation_lowe_ratio must be None or lie in (0, 1]")
        config["validation_lowe_ratio"] = float(val_lowe)
    config["validation_threshold"] = float(config["validation_threshold"])

    for key in (
        "batch_pairs",
        "accumulation",
        "log_interval",
        "validation_interval",
        "validation_images",
        "checkpoint_interval",
    ):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(config["num_workers"], int) or isinstance(config["num_workers"], bool) or config["num_workers"] < 0:
        raise ValueError("num_workers must be a non-negative integer")
    if not isinstance(config["compile"], bool):
        raise ValueError("compile must be a boolean")
    if float(config["gradient_clip"]) <= 0 or float(config["weight_decay"]) < 0:
        raise ValueError("gradient_clip must be positive and weight_decay non-negative")

    schedule = config["schedule"]
    allowed_sched = REQUIRED_SCHEDULE_FIELDS | set(OPTIONAL_SCHEDULE_DEFAULTS)
    if (
        not isinstance(schedule, dict)
        or not REQUIRED_SCHEDULE_FIELDS.issubset(schedule)
        or not set(schedule).issubset(allowed_sched)
    ):
        raise ValueError("schedule fields mismatch")
    for key, default in OPTIONAL_SCHEDULE_DEFAULTS.items():
        schedule.setdefault(key, default)

    updates = schedule["updates"]
    det = schedule["detection_updates"]
    desc_warm = schedule["descriptor_warmup"]
    ramp = schedule["matching_ramp"]
    warmup = schedule["lr_warmup"]
    if not isinstance(updates, int) or updates <= 0:
        raise ValueError("schedule.updates must be a positive integer")
    if not isinstance(det, int) or not 0 <= det <= updates:
        raise ValueError("schedule.detection_updates must lie in [0, updates]")
    if not isinstance(desc_warm, int) or desc_warm < 0 or det + desc_warm > updates:
        raise ValueError("schedule.descriptor_warmup must fit within [detection_updates, updates]")
    if det + desc_warm < updates and (not isinstance(ramp, int) or ramp <= 0 or det + desc_warm + ramp > updates):
        raise ValueError("schedule.matching_ramp must fit within [detection_updates + descriptor_warmup, updates]")
    if not isinstance(warmup, int) or warmup < 2:
        raise ValueError("schedule.lr_warmup must be an integer >= 2")
    if not (0 <= schedule["ratio_start"] < schedule["ratio_end"]):
        raise ValueError("schedule.ratio_start must be < schedule.ratio_end")
    if not (0 < schedule["lr_min"] <= schedule["lr_peak"] and 0 < schedule["lr_initial"] <= schedule["lr_peak"]):
        raise ValueError("learning rates must satisfy 0 < lr_initial, lr_min <= lr_peak")
    if float(schedule["matching_weight_max"]) <= 0:
        raise ValueError("schedule.matching_weight_max must be positive")
    if float(schedule["gray_weight_initial"]) < 0 or float(schedule["gray_weight_final"]) < 0:
        raise ValueError("schedule gray weights must be non-negative")
    return config
