"""Launch and monitor 3 concurrent RawFeat V4 Step 6 runs (Exp H, Exp W, Exp M) on GPU 0."""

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


PYTHON = "/homes/rongjie/software/miniconda3/envs/rawfeat/bin/python"
STEP6_DIR = Path("outputs/v4_prep/step6")
LAUNCH_JSON = STEP6_DIR / "launch.json"

EXPERIMENTS = (
    ("expH", "ablation_v4_expH_hdr_knee_30k", "configs/ablation_v4_expH_hdr_knee_30k.yaml", "outputs/ablation_v4_expH_hdr_knee_30k"),
    ("expW", "ablation_v4_expW_wb_30k", "configs/ablation_v4_expW_wb_30k.yaml", "outputs/ablation_v4_expW_wb_30k"),
    ("expM", "ablation_v4_expM_s2skip_30k", "configs/ablation_v4_expM_s2skip_30k.yaml", "outputs/ablation_v4_expM_s2skip_30k"),
)

REQUIRED_CUSTOM_KEYS = {
    "expH": ("hdr_pair_frac", "hdr_sat_pixel_frac", "soft_knee_pixel_frac"),
    "expW": ("wb_randomized_frac", "wb_blue_mean", "wb_blue_p90"),
    "expM": ("det_skip_gamma_abs_mean", "desc_skip_gamma_abs_mean"),
}


def query_gpu0() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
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
    parser.add_argument("--phase", choices=("smoke", "formal"), required=True)
    parser.add_argument("--max-updates", type=int, default=50)
    parser.add_argument("--resume", default=None, help="optional --resume flag for formal runs (e.g. 'auto')")
    args = parser.parse_args()

    STEP6_DIR.mkdir(parents=True, exist_ok=True)
    pre_snap = query_gpu0()
    started_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    child_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }

    procs: list[tuple[str, str, Path, Path, subprocess.Popen, Any]] = []
    for short, run_name, cfg_path, formal_out in EXPERIMENTS:
        if args.phase == "smoke":
            out_dir = STEP6_DIR / f"smoke_{short}"
            log_path = STEP6_DIR / f"smoke_{short}.log"
            cmd = [
                PYTHON, "-m", "rawfeat.cli", "train",
                "--config", cfg_path,
                "--max-updates", str(args.max_updates),
                "--output", str(out_dir),
            ]
        else:
            out_dir = Path(formal_out)
            log_path = STEP6_DIR / f"train_{short}.log"
            cmd = [PYTHON, "-m", "rawfeat.cli", "train", "--config", cfg_path]
            if args.resume:
                cmd.extend(["--resume", args.resume])
        log_file = log_path.open("w")
        proc = subprocess.Popen(cmd, env=child_env, stdout=log_file, stderr=subprocess.STDOUT)
        procs.append((short, run_name, out_dir, log_path, proc, log_file))
        print(f"Started {args.phase} {short} (PID {proc.pid}) -> {out_dir}", flush=True)

    launch = load_launch()
    launch.setdefault("gpu0_info", pre_snap)
    launch["env"] = {
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }
    launch.setdefault("assignments", {})
    for _, run_name, _, _ in EXPERIMENTS:
        launch["assignments"][run_name] = {
            "index": pre_snap["index"],
            "uuid": pre_snap["uuid"],
            "name": pre_snap["name"],
        }

    peak_used_mib = pre_snap["used_mib"]
    poll_interval = 0.5 if args.phase == "smoke" else 10.0
    last_save = time.perf_counter()

    try:
        while True:
            snap = query_gpu0()
            if snap["used_mib"] > peak_used_mib:
                peak_used_mib = snap["used_mib"]
            alive = [p for _, _, _, _, p, _ in procs if p.poll() is None]
            now = time.perf_counter()
            if args.phase == "formal" and (now - last_save >= 60.0 or not alive):
                launch["formal_training"] = {
                    "started_utc": started_utc,
                    "status": "running" if alive else "finished",
                    "gpu0_peak_used_mib": peak_used_mib,
                    "gpu0_last_used_mib": snap["used_mib"],
                    "wall_seconds": now - t0,
                    "wall_hours": (now - t0) / 3600.0,
                    "pids": {short: proc.pid for short, _, _, _, proc, _ in procs},
                }
                write_json(LAUNCH_JSON, launch)
                last_save = now
            if not alive:
                break
            time.sleep(poll_interval)
    finally:
        for _, _, _, _, _, f in procs:
            f.close()

    wall_seconds = time.perf_counter() - t0
    finished_utc = datetime.now(timezone.utc).isoformat()

    per_exp: dict[str, Any] = {}
    any_failed = False
    for short, run_name, out_dir, log_path, proc, _ in procs:
        rc = proc.returncode
        if rc != 0:
            any_failed = True
        scalars_path = out_dir / "scalars.jsonl"
        rows = [json.loads(line) for line in scalars_path.read_text().splitlines() if line.strip()] if scalars_path.is_file() else []
        last_row = rows[-1] if rows else {}
        finite_ok = bool(rows) and all(
            r.get("loss_total") is not None and math.isfinite(float(r["loss_total"]))
            for r in rows
        )
        missing_keys = [k for k in REQUIRED_CUSTOM_KEYS[short] if k not in last_row]
        per_exp[short] = {
            "run_name": run_name,
            "output_dir": str(out_dir.resolve()),
            "log_path": str(log_path.resolve()),
            "returncode": rc,
            "steps": len(rows),
            "finite_losses": finite_ok,
            "missing_custom_keys": missing_keys,
            "last_step_summary": {
                k: last_row.get(k)
                for k in ("step", "loss_det", "loss_gray", "loss_match", "loss_total", "update_seconds", *REQUIRED_CUSTOM_KEYS[short])
                if k in last_row
            },
            "max_allocated_mib": max((r["max_memory_bytes"] for r in rows), default=0) / (1024 * 1024),
        }

    section_key = "smoke_test" if args.phase == "smoke" else "formal_training"
    launch[section_key] = {
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wall_seconds": wall_seconds,
        "wall_hours": wall_seconds / 3600.0,
        "gpu0_peak_used_mib": peak_used_mib,
        "gpu0_peak_gib": peak_used_mib / 1024.0,
        "vram_under_24gib": peak_used_mib < 24 * 1024,
        "all_succeeded": (not any_failed) and all(e["finite_losses"] and not e["missing_custom_keys"] for e in per_exp.values()),
        "experiments": per_exp,
    }
    write_json(LAUNCH_JSON, launch)
    print(json.dumps(launch[section_key], indent=2), flush=True)

    if any_failed or not launch[section_key]["all_succeeded"]:
        sys.exit(1)
    if args.phase == "smoke" and not launch[section_key]["vram_under_24gib"]:
        print(f"ERROR: smoke GPU 0 peak VRAM {peak_used_mib} MiB >= 24576 MiB!", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
