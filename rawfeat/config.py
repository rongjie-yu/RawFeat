"""Training configuration loading and structural validation."""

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
    "bn_momentum",
    "recalibrate_bn_pairs",
    "gray_loss_type",
    "gray_grad_weight",
    "gray_min_ratio_weight",
    "geometry_preset",
    "independent_rgb_gain",
    "appearance_noop_prob",
    "joint_high_noise_prob",
    "joint_high_noise_min",
    "ratio_tie_prob",
    "input_contract",
    "eld_black_level_fix",
    "hdr_prob",
    "hdr_glare_cap",
    "student_soft_knee",
    "wb_random_prob",
    "wb_red_range",
    "wb_blue_range",
    "s2_skip_mode",
    "validation_input_contract",
    "validation_threshold",
    "validation_lowe_ratio",
}
OPTIONAL_DEFAULTS: dict[str, Any] = {
    "validation_manifest": None,
    "validation_cache": None,
    "baseline_summary": None,
    "bn_momentum": 0.1,
    "recalibrate_bn_pairs": 0,
    "gray_loss_type": "v2",
    "gray_grad_weight": 2.0,
    "gray_min_ratio_weight": 0.2,
    "geometry_preset": "v2",
    "independent_rgb_gain": False,
    "appearance_noop_prob": 0.70,
    "joint_high_noise_prob": 0.0,
    "joint_high_noise_min": 32.0,
    "ratio_tie_prob": 0.0,
    "input_contract": "none",
    "eld_black_level_fix": False,
    "hdr_prob": 0.0,
    "hdr_glare_cap": 0.0,
    "student_soft_knee": 1.0,
    "wb_random_prob": 0.0,
    "wb_red_range": [1.10, 2.60],
    "wb_blue_range": [1.10, 4.00],
    "s2_skip_mode": "none",
    "validation_input_contract": None,
    "validation_threshold": 0.005,
    "validation_lowe_ratio": None,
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
OPTIONAL_SCHEDULE_DEFAULTS: dict[str, Any] = {
    "descriptor_warmup": 0,
    "matching_weight_max": 1.0,
    "desc_distill_weight_max": 0.0,
    "gray_weight_initial": 10.0,
    "gray_weight_final": 10.0,
    "gray_warmup": 0,
}


def load_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("configuration file must decode to a mapping")
    unknown = set(config) - (REQUIRED_FIELDS | OPTIONAL_FIELDS)
    missing = REQUIRED_FIELDS - set(config)
    if unknown or missing:
        raise ValueError(f"configuration schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
    for field, default in OPTIONAL_DEFAULTS.items():
        config.setdefault(field, default)

    if config["mode"] not in ("formal", "smoke"):
        raise ValueError("mode must be 'formal' or 'smoke'")
    if not (0.0 < float(config["bn_momentum"]) <= 1.0):
        raise ValueError("bn_momentum must lie in (0, 1]")
    if not isinstance(config["recalibrate_bn_pairs"], int) or config["recalibrate_bn_pairs"] < 0:
        raise ValueError("recalibrate_bn_pairs must be a non-negative integer")
    if config["gray_loss_type"] not in ("v2", "v3"):
        raise ValueError("gray_loss_type must be 'v2' or 'v3'")
    if config["geometry_preset"] not in ("v2", "v3b"):
        raise ValueError("geometry_preset must be 'v2' or 'v3b'")
    if not (0.0 <= float(config["appearance_noop_prob"]) <= 1.0):
        raise ValueError("appearance_noop_prob must lie in [0, 1]")
    if not (0.0 <= float(config["joint_high_noise_prob"]) <= 1.0):
        raise ValueError("joint_high_noise_prob must lie in [0, 1]")
    if not (1.0 <= float(config["joint_high_noise_min"]) < 100.0):
        raise ValueError("joint_high_noise_min must lie in [1, 100)")
    if not (0.0 <= float(config["ratio_tie_prob"]) <= 1.0):
        raise ValueError("ratio_tie_prob must lie in [0, 1]")
    if float(config["ratio_tie_prob"]) > 0.0 and float(config["joint_high_noise_prob"]) > 0.0:
        raise ValueError("ratio_tie_prob and joint_high_noise_prob are mutually exclusive")
    if config["input_contract"] not in ("none", "v1"):
        raise ValueError("input_contract must be 'none' or 'v1'")
    if not isinstance(config["eld_black_level_fix"], bool):
        raise ValueError("eld_black_level_fix must be a boolean")
    if config["eld_black_level_fix"] and config["input_contract"] != "none":
        raise ValueError("eld_black_level_fix and input_contract cannot both be active")
    if not (0.0 <= float(config["hdr_prob"]) <= 1.0):
        raise ValueError("hdr_prob must lie in [0, 1]")
    hdr_glare_cap = float(config["hdr_glare_cap"])
    if isinstance(config["hdr_glare_cap"], bool) or not (math.isfinite(hdr_glare_cap) and hdr_glare_cap >= 0.0):
        raise ValueError("hdr_glare_cap must be finite and >= 0")
    config["hdr_glare_cap"] = hdr_glare_cap
    if not (0.0 < float(config["student_soft_knee"]) <= 1.0):
        raise ValueError("student_soft_knee must lie in (0, 1]")
    if not (0.0 <= float(config["wb_random_prob"]) <= 1.0):
        raise ValueError("wb_random_prob must lie in [0, 1]")
    for range_key in ("wb_red_range", "wb_blue_range"):
        rng_val = config[range_key]
        if (
            not isinstance(rng_val, (list, tuple))
            or len(rng_val) != 2
            or not (0.0 < float(rng_val[0]) <= float(rng_val[1]))
        ):
            raise ValueError(f"{range_key} must be [low, high] with 0 < low <= high")
        config[range_key] = [float(rng_val[0]), float(rng_val[1])]
    if config["s2_skip_mode"] not in ("none", "dual"):
        raise ValueError("s2_skip_mode must be 'none' or 'dual'")
    if float(config["hdr_prob"]) > 0.0 and not config["eld_black_level_fix"]:
        raise ValueError("hdr_prob > 0 requires eld_black_level_fix=True")
    if hdr_glare_cap > 0.0 and not (
        float(config["hdr_prob"]) > 0.0
        and float(config["student_soft_knee"]) < 1.0
        and config["input_contract"] == "none"
    ):
        raise ValueError("hdr_glare_cap > 0 requires hdr_prob > 0, student_soft_knee < 1, and input_contract='none'")
    if (
        float(config["hdr_prob"]) > 0.0
        or float(config["student_soft_knee"]) < 1.0
        or float(config["wb_random_prob"]) > 0.0
    ) and config["input_contract"] != "none":
        raise ValueError("hdr_prob, student_soft_knee, and wb_random_prob require input_contract='none'")
    if config["validation_input_contract"] not in (None, "none", "v1"):
        raise ValueError("validation_input_contract must be None, 'none', or 'v1'")
    if isinstance(config["validation_threshold"], bool) or not math.isfinite(float(config["validation_threshold"])):
        raise ValueError("validation_threshold must be a finite float")
    config["validation_threshold"] = float(config["validation_threshold"])
    val_lowe = config["validation_lowe_ratio"]
    if val_lowe is not None:
        if isinstance(val_lowe, bool) or not (math.isfinite(float(val_lowe)) and 0.0 < float(val_lowe) <= 1.0):
            raise ValueError("validation_lowe_ratio must be None or lie in (0, 1]")
        config["validation_lowe_ratio"] = float(val_lowe)

    schedule = config["schedule"]
    allowed_schedule = SCHEDULE_FIELDS | set(OPTIONAL_SCHEDULE_DEFAULTS)
    if not isinstance(schedule, dict) or not SCHEDULE_FIELDS.issubset(schedule) or not set(schedule).issubset(allowed_schedule):
        raise ValueError("schedule fields mismatch")
    for field, default in OPTIONAL_SCHEDULE_DEFAULTS.items():
        schedule.setdefault(field, default)

    updates = schedule["updates"]
    det = schedule["detection_updates"]
    desc_warm = schedule["descriptor_warmup"]
    ramp = schedule["matching_ramp"]
    warmup = schedule["lr_warmup"]
    ratio_start = schedule["ratio_start"]
    ratio_end = schedule["ratio_end"]
    if not isinstance(updates, int) or updates <= 0:
        raise ValueError("schedule.updates must be a positive integer")
    if not isinstance(det, int) or not 0 <= det <= updates:
        raise ValueError("schedule.detection_updates must lie in [0, updates]")
    if not isinstance(desc_warm, int) or desc_warm < 0 or det + desc_warm > updates:
        raise ValueError("schedule.descriptor_warmup must fit within [detection_updates, updates]")
    if det + desc_warm < updates and (not isinstance(ramp, int) or ramp <= 0 or det + desc_warm + ramp > updates):
        raise ValueError("schedule.matching_ramp must fit within [detection_updates + descriptor_warmup, updates]")
    if not isinstance(warmup, int) or warmup < 2 or warmup > max(2, updates):
        raise ValueError("schedule.lr_warmup must be an integer >= 2")
    if not isinstance(ratio_start, int) or not isinstance(ratio_end, int) or not 0 <= ratio_start < ratio_end:
        raise ValueError("schedule.ratio_start must be < schedule.ratio_end")
    if not (0 < schedule["lr_min"] <= schedule["lr_peak"] and 0 < schedule["lr_initial"] <= schedule["lr_peak"]):
        raise ValueError("learning rates must satisfy 0 < lr_initial, lr_min <= lr_peak")
    if float(schedule["matching_weight_max"]) <= 0:
        raise ValueError("schedule.matching_weight_max must be positive")
    if not float(schedule["desc_distill_weight_max"]) >= 0:
        raise ValueError("schedule.desc_distill_weight_max must be non-negative")
    if float(schedule["gray_weight_initial"]) < 0 or float(schedule["gray_weight_final"]) < 0:
        raise ValueError("schedule gray weights must be non-negative")
    if not isinstance(schedule["gray_warmup"], int) or schedule["gray_warmup"] < 0:
        raise ValueError("schedule.gray_warmup must be a non-negative integer")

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
