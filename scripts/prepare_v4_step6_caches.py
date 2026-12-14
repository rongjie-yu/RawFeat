"""Build and summarize Step 6 cross-camera high-blue-gain validation cache COCO-V4N-HighWB."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from rawfeat.checkpoint import write_json
from rawfeat.contract import (
    CONTRACT_V1,
    apply_contract,
    estimate_gain,
    normalize_packed,
    pack_bayer_dn,
)
from rawfeat.data import PairGenerator, prepare_pair_images
from rawfeat.noise import CanonELD
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import BLACK_LEVEL, WHITE_LEVEL
from rawfeat.validation import (
    PROTOCOL,
    RATIOS,
    V3_RGB_GAIN,
    cache_path,
    case_request,
    read_manifest,
)


COCO_ROOT = Path("/homes/rongjie/datasets/coco")
ELD_CAL = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")
SYM_MANIFEST = Path("manifests/coco_val2017_seed2027_sym.json")
HIGHWB_CACHE = Path("outputs/validation_cache_v4n_highwb")
STEP6_OUT = Path("outputs/v4_prep/step6")

WB_RED_LOGU = (1.15, 2.30)
WB_BLUE_LOGU = (2.50, 4.00)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_highwb(base_seed: int) -> tuple[float, float]:
    """Deterministically sample shared pair high-blue camera WB from SeedSequence([base_seed, 202607])."""
    rng = np.random.default_rng(np.random.SeedSequence([int(base_seed), 202607]))
    wb_r = _log_uniform(rng, WB_RED_LOGU[0], WB_RED_LOGU[1])
    wb_b = _log_uniform(rng, WB_BLUE_LOGU[0], WB_BLUE_LOGU[1])
    return wb_r, wb_b


def _save_entry(stored: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(stored, tmp)
    tmp.replace(path)


def _dist_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


@torch.no_grad()
def build_highwb_cache(
    manifest_path: Path,
    coco_root: Path,
    cache_root: Path,
    device: torch.device,
    *,
    eld_calibration: Path = ELD_CAL,
    max_images: int = 256,
    workers: int = 16,
) -> dict[str, Any]:
    """Generate COCO-V4N-HighWB validation cache (§1.2) and collect Contract V1 statistics."""
    manifest, digest = read_manifest(manifest_path)
    total_images = len(manifest["images"])
    limit = min(max_images, total_images)
    if limit <= 0:
        raise ValueError("max_images must be positive")
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    metadata = {
        "protocol": f"{PROTOCOL}.sym.highwb",
        "raw_synthesis": "unprocessing.canon5d4.highwb",
        "manifest_sha256": digest,
        "eld_calibration": str(eld_calibration),
        "geometry_preset": "v3b",
        "appearance_noop_prob": 0.40,
        "independent_rgb_gain": True,
        "noise_mode": "dark_raw_v4n_highwb",
        "rgb_gain_distribution": V3_RGB_GAIN,
        "highwb_spec": {
            "seed_salt": 202607,
            "wb_R_logU": list(WB_RED_LOGU),
            "wb_B_logU": list(WB_BLUE_LOGU),
            "white_balance_g_norm": "(wb_R, 1.0, 1.0, wb_B)",
        },
    }
    metadata_path = cache_root / "metadata.json"
    if any(cache_root.glob("*.pt")):
        existing = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        if existing != metadata:
            raise ValueError(f"existing HighWB cache in {cache_root} has mismatched metadata")
    else:
        tmp = metadata_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2) + "\n")
        tmp.replace(metadata_path)

    eld = CanonELD(eld_calibration)
    generator = PairGenerator(
        eld,
        device,
        geometry_preset="v3b",
        appearance_noop_prob=0.40,
        dark_raw=True,
    )

    bucket_names = ("clean", *map(str, RATIOS))
    wb_r_list: list[float] = []
    wb_b_list: list[float] = []
    g0_vals: dict[str, list[float]] = {b: [] for b in bucket_names}
    g_sig_vals: dict[str, list[float]] = {b: [] for b in bucket_names}
    g_noise_vals: dict[str, list[float]] = {b: [] for b in bucket_names}
    g0_over_r: dict[str, list[float]] = {b: [] for b in bucket_names}
    noise_cap_flags: dict[str, list[float]] = {b: [] for b in bucket_names}
    g_min_flags: dict[str, list[float]] = {b: [] for b in bucket_names}
    knee_frac: dict[str, list[float]] = {b: [] for b in bucket_names}

    started = perf_counter()
    requests_per_image = [
        [case_request(image, case, coco_root, independent_rgb_gain=True) for case in image["cases"]]
        for image in manifest["images"][:limit]
    ]

    num_workers = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=num_workers) as prep_pool, ThreadPoolExecutor(max_workers=num_workers) as save_pool:
        prep_futures = [
            prep_pool.submit(
                prepare_pair_images,
                reqs[0],
                fixed_crop=True,
                appearance_noop_prob=0.40,
            )
            for reqs in requests_per_image
        ]
        save_futures = []
        for pos, (image, reqs, prep_fut) in enumerate(
            zip(manifest["images"][:limit], requests_per_image, prep_futures, strict=True)
        ):
            wb_r, wb_b = sample_highwb(int(image["base_seed"]))
            wb_g_norm = (float(wb_r), 1.0, 1.0, float(wb_b))
            wb_r_list.append(wb_r)
            wb_b_list.append(wb_b)

            all_cached = all(cache_path(cache_root, pos, case["bucket"]).is_file() for case in image["cases"])
            base = None
            if not all_cached:
                prepared = prep_fut.result()
                base = generator.generate_base(
                    reqs[0],
                    fixed_crop=True,
                    prepared_images=prepared,
                    red_gain=wb_r,
                    blue_gain=wb_b,
                )

            for case, req in zip(image["cases"], reqs, strict=True):
                bkt = case["bucket"]
                r_a = 1.0 if req.clean else float(req.ratio_a)
                out_path = cache_path(cache_root, pos, bkt)
                if out_path.is_file():
                    pair_disk = torch.load(out_path, map_location="cpu", weights_only=True)
                    noisy = pair_disk["noisy_bayer_dn"].to(device)
                    if tuple(pair_disk.get("white_balance_g_norm", ())) != wb_g_norm:
                        raise RuntimeError(f"cached white_balance_g_norm mismatch in {out_path}")
                else:
                    assert base is not None
                    result = generator.apply_noise(base, req)
                    noisy = result["noisy_bayer_dn"]
                    stored = {
                        name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                        for name, value in result.items()
                        if name not in ("clean_bayer_dn", "packed")
                    }
                    stored["white_balance_g_norm"] = wb_g_norm
                    save_futures.append(save_pool.submit(_save_entry, stored, out_path))

                p_norm = normalize_packed(pack_bayer_dn(noisy), black_level=BLACK_LEVEL, white_level=WHITE_LEVEL)
                g_info = estimate_gain(p_norm[0:1], wb_g_norm)
                g0_val = float(g_info["g0"].item())
                g_sig_val = float(g_info["g_sig"].item())
                g_noise_val = float(g_info["g_noise"].item())
                _, k_stats = apply_contract(p_norm, wb_g_norm, g_info["g0"].expand(2), return_stats=True)
                g0_vals[bkt].append(g0_val)
                g_sig_vals[bkt].append(g_sig_val)
                g_noise_vals[bkt].append(g_noise_val)
                g0_over_r[bkt].append(g0_val / r_a)
                noise_cap_flags[bkt].append(1.0 if g_noise_val < g_sig_val else 0.0)
                g_min_flags[bkt].append(1.0 if g0_val <= float(CONTRACT_V1["g_min"]) + 1e-6 else 0.0)
                knee_frac[bkt].append(float(k_stats["knee_active_fraction"].item()))

        for fut in save_futures:
            fut.result()

    elapsed = perf_counter() - started
    buckets_summary: dict[str, Any] = {}
    for bkt in bucket_names:
        buckets_summary[bkt] = {
            "g0": _dist_stats(g0_vals[bkt]),
            "g_sig": _dist_stats(g_sig_vals[bkt]),
            "g_noise": _dist_stats(g_noise_vals[bkt]),
            "g0_over_r": _dist_stats(g0_over_r[bkt]),
            "noise_cap_frac": float(np.mean(noise_cap_flags[bkt])),
            "g_min_frac": float(np.mean(g_min_flags[bkt])),
            "knee_active_pixel_frac": _dist_stats(knee_frac[bkt]),
        }

    return {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_root.resolve()),
        "images": limit,
        "cases": limit * len(bucket_names),
        "elapsed_seconds": elapsed,
        "wb_R": _dist_stats(wb_r_list),
        "wb_B": _dist_stats(wb_b_list),
        "buckets": buckets_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=256)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 6 HighWB cache generation")
    if not SYM_MANIFEST.is_file():
        raise FileNotFoundError(f"missing symmetric manifest: {SYM_MANIFEST}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    STEP6_OUT.mkdir(parents=True, exist_ok=True)

    report = build_highwb_cache(
        SYM_MANIFEST,
        COCO_ROOT,
        HIGHWB_CACHE,
        device,
        max_images=args.max_images,
        workers=args.workers,
    )
    write_json(STEP6_OUT / "highwb_cache_stats.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
