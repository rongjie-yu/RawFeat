#!/usr/bin/env python3
"""Download the MID (Matching in the Dark) dataset (~460 GB) with gdown resume support."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


MID_FOLDER_URL = "https://drive.google.com/drive/folders/1yDZnCLGbJVFN_Q_5de9jlHJCJj33c8kN?usp=drive_link"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the MID dataset with gdown (--continue resume enabled).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination directory")
    parser.add_argument("--attempts", type=int, default=3, help="Max gdown attempts")
    parser.add_argument("--retry-delay", type=float, default=15.0, help="Seconds between retries")
    parser.add_argument("--gdown", default="gdown", help="gdown executable")
    parser.add_argument("--dry-run", action="store_true", help="Print command without downloading")
    args = parser.parse_args(argv)

    if args.attempts < 1 or args.retry_delay < 0:
        parser.error("--attempts must be >= 1 and --retry-delay >= 0")
    output = args.output.expanduser().resolve()
    if output.exists() and not output.is_dir():
        parser.error(f"--output exists and is not a directory: {output}")

    executable = shutil.which(args.gdown)
    if executable is None:
        parser.error(f"gdown executable not found: {args.gdown!r} (install via `pip install gdown`)")

    cmd = [executable, MID_FOLDER_URL, "--folder", "--continue", "--output", str(output)]
    if args.dry_run:
        print(f"[MID] dry-run: {shlex.join(cmd)}", flush=True)
        return 0

    output.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.attempts + 1):
        print(f"[MID] attempt {attempt}/{args.attempts}: {shlex.join(cmd)}", flush=True)
        try:
            res = subprocess.run(cmd, check=False)
        except KeyboardInterrupt:
            return 130
        if res.returncode == 0:
            return 0
        if res.returncode in (130, -2):
            return 130
        if attempt < args.attempts:
            time.sleep(args.retry_delay)
    return 1


if __name__ == "__main__":
    sys.exit(main())
