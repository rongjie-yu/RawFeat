"""Preflight, launch, and monitor RawFeat V4 100k formal training on exclusive GPU 0."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from rawfeat.checkpoint import write_json
from rawfeat.config import load_config
from rawfeat.training import formal_preflight


PYTHON = "/homes/rongjie/software/miniconda3/envs/rawfeat/bin/python"
PREP_DIR = Path("outputs/v4_prep/formal_v4")
LAUNCH_JSON = PREP_DIR / "launch.json"
LOG_PATH = PREP_DIR / "train_formal_v4.log"
CONFIG_PATH = "configs/formal_v4.yaml"
FORMAL_OUT = Path("outputs/formal_v4_100k")
RUN_NAME = "formal_v4_100k"

REQUIRED_CUSTOM_KEYS = (
    "hdr_pair_frac",
    "hdr_sat_pixel_frac",
    "soft_knee_pixel_frac",
    "wb_randomized_frac",
    "wb_red_mean",
    "wb_blue_mean",
    "wb_blue_p90",
    "det_skip_gamma_abs_mean",
    "desc_skip_gamma_abs_mean",
)


def query_gpu(index: int = 0) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "index": int(parts[0]),
        "uuid": parts[1],
        "name": parts[2],
        "used_mib": int(parts[3]),
        "free_mib": int(parts[4]),
        "total_mib": int(parts[5]),
        "utilization": int(parts[6]),
    }


def load_launch() -> dict[str, Any]:
    if LAUNCH_JSON.is_file():
        return json.loads(LAUNCH_JSON.read_text())
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=24000)
    parser.add_argument("--resume", default=None, help="optional --resume flag (e.g. 'auto')")
    args = parser.parse_args()

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    if args.resume is None and FORMAL_OUT.exists() and any(FORMAL_OUT.iterdir()):
        print(f"ERROR: {FORMAL_OUT} is non-empty and --resume was not specified!", file=sys.stderr)
        sys.exit(2)

    pre_snap = query_gpu(args.gpu)
    if pre_snap["free_mib"] < args.min_free_mib:
        print(
            f"ERROR: GPU {args.gpu} is not idle (used={pre_snap['used_mib']} MiB, free={pre_snap['free_mib']} MiB < {args.min_free_mib} MiB).",
            file=sys.stderr,
        )
        sys.exit(3)

    launch = load_launch()
    if args.resume is None or "preflight" not in launch:
        cfg = load_config(CONFIG_PATH)
        preflight = formal_preflight(cfg)
        if not preflight.get("ready") or not preflight.get("validation_ready"):
            print(f"ERROR: preflight failed: {preflight}", file=sys.stderr)
            sys.exit(4)
        launch["preflight"] = preflight
    else:
        preflight = launch["preflight"]

    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    env_overrides = {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "1",
    }
    child_env = {**os.environ, **env_overrides}

    cmd = [PYTHON, "-m", "rawfeat.cli", "train", "--config", CONFIG_PATH]
    if args.resume:
        cmd.extend(["--resume", args.resume])

    launch["config_path"] = str(Path(CONFIG_PATH).resolve())
    if args.resume is None or "gpu0_info" not in launch:
        launch["gpu0_info"] = pre_snap
    launch["active_gpu_info"] = pre_snap
    launch["env"] = env_overrides
    launch["assignment"] = {
        RUN_NAME: {
            "index": pre_snap["index"],
            "uuid": pre_snap["uuid"],
            "name": pre_snap["name"],
        }
    }
    if args.resume:
        launch.setdefault("resume_events", []).append({
            "resumed_utc": started_utc,
            "resume_arg": args.resume,
            "gpu": pre_snap,
        })

    peak_used_mib = pre_snap["used_mib"]
    last_save = time.perf_counter()

    log_mode = "a" if args.resume else "w"
    with LOG_PATH.open(log_mode) as log_file:
        proc = subprocess.Popen(cmd, env=child_env, stdout=log_file, stderr=subprocess.STDOUT)
        print(f"Started {RUN_NAME} (PID {proc.pid}) on GPU {args.gpu} -> {FORMAL_OUT}", flush=True)
        launch["formal_training"] = {
            "started_utc": started_utc,
            "status": "running",
            "gpu_index": args.gpu,
            "gpu0_peak_used_mib": peak_used_mib,
            "gpu0_last_used_mib": pre_snap["used_mib"],
            "wall_seconds": 0.0,
            "wall_hours": 0.0,
            "pid": proc.pid,
        }
        write_json(LAUNCH_JSON, launch)
        while True:
            snap = query_gpu(args.gpu)
            if snap["used_mib"] > peak_used_mib:
                peak_used_mib = snap["used_mib"]
            alive = proc.poll() is None
            now = time.perf_counter()
            if now - last_save >= 60.0 or not alive:
                launch["formal_training"] = {
                    "started_utc": started_utc,
                    "status": "running" if alive else "finished",
                    "gpu_index": args.gpu,
                    "gpu0_peak_used_mib": peak_used_mib,
                    "gpu0_last_used_mib": snap["used_mib"],
                    "wall_seconds": now - t0,
                    "wall_hours": (now - t0) / 3600.0,
                    "pid": proc.pid,
                }
                write_json(LAUNCH_JSON, launch)
                last_save = now
            if not alive:
                break
            time.sleep(10.0)

    wall_seconds = time.perf_counter() - t0
    finished_utc = datetime.now(timezone.utc).isoformat()
    rc = proc.returncode

    scalars_path = FORMAL_OUT / "scalars.jsonl"
    rows = [json.loads(line) for line in scalars_path.read_text().splitlines() if line.strip()] if scalars_path.is_file() else []
    last_row = rows[-1] if rows else {}
    finite_ok = bool(rows) and all(
        r.get("loss_total") is not None and math.isfinite(float(r["loss_total"]))
        for r in rows
    )
    missing_keys = [k for k in REQUIRED_CUSTOM_KEYS if k not in last_row]

    mean_custom = {
        k: float(sum(float(r[k]) for r in rows) / len(rows))
        for k in REQUIRED_CUSTOM_KEYS
        if rows and all(k in r for r in rows)
    }

    run_summary = {
        "run_name": RUN_NAME,
        "output_dir": str(FORMAL_OUT.resolve()),
        "log_path": str(LOG_PATH.resolve()),
        "returncode": rc,
        "steps": len(rows),
        "finite_losses": finite_ok,
        "missing_custom_keys": missing_keys,
        "mean_custom_metrics": mean_custom,
        "last_step_summary": {
            k: last_row.get(k)
            for k in ("step", "loss_det", "loss_gray", "loss_match", "loss_total", "update_seconds", *REQUIRED_CUSTOM_KEYS)
            if k in last_row
        },
        "max_allocated_mib": max((r["max_memory_bytes"] for r in rows), default=0) / (1024 * 1024),
    }

    launch["formal_training"] = {
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "gpu_index": args.gpu,
        "wall_seconds": wall_seconds,
        "wall_hours": wall_seconds / 3600.0,
        "gpu0_peak_used_mib": peak_used_mib,
        "gpu0_peak_gib": peak_used_mib / 1024.0,
        "succeeded": (rc == 0) and finite_ok and not missing_keys and len(rows) == 100000,
        "run": run_summary,
    }
    write_json(LAUNCH_JSON, launch)
    print(json.dumps(launch["formal_training"], indent=2), flush=True)

    if not launch["formal_training"]["succeeded"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
