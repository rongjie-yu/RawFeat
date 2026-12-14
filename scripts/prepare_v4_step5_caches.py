"""Build and verify Step 5 symmetric V4N cache and nighttime HDR V4N cache."""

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
    CANON_WB_G_NORM,
    CONTRACT_V1,
    apply_contract,
    estimate_gain,
    normalize_packed,
    pack_bayer_dn,
)
from rawfeat.data import HEIGHT, WIDTH, PairGenerator, prepare_pair_images
from rawfeat.noise import CanonELD
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import BLACK_LEVEL, SIGNAL_RANGE, WHITE_LEVEL
from rawfeat.validation import (
    PROTOCOL,
    RATIOS,
    V3_RGB_GAIN,
    cache_path,
    cache_validation,
    case_request,
    create_symmetric_manifest,
    file_digest,
    read_manifest,
)


COCO_ROOT = Path("/homes/rongjie/datasets/coco")
ELD_CAL = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")
SRC_MANIFEST = Path("manifests/coco_val2017_seed2027.json")
SYM_MANIFEST = Path("manifests/coco_val2017_seed2027_sym.json")
V4N_CACHE = Path("outputs/validation_cache_v4n")
SYM_CACHE = Path("outputs/validation_cache_v4n_sym")
HDR_CACHE = Path("outputs/validation_cache_v4n_hdr")
STEP5_OUT = Path("outputs/v4_prep/step5")


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_hdr_params(
    base_seed: int,
    homography: np.ndarray,
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> dict[str, Any]:
    """Deterministically sample nighttime HDR illumination parameters for view A and view B."""
    rng = np.random.default_rng(np.random.SeedSequence([int(base_seed), 202605]))
    short_side = float(min(height, width))

    a_base = _log_uniform(rng, 0.15, 0.60)
    a_a = a_base * _log_uniform(rng, 0.80, 1.25)
    a_b = a_base * _log_uniform(rng, 0.80, 1.25)

    num_lights = int(rng.integers(1, 5))  # U{1, 2, 3, 4}
    lights_a: list[dict[str, float]] = []
    for _ in range(num_lights):
        lights_a.append({
            "x": float(rng.uniform(0.0, float(width))),
            "y": float(rng.uniform(0.0, float(height))),
            "s": _log_uniform(rng, 0.015, 0.08) * short_side,
            "A": _log_uniform(rng, 10.0, 300.0),
        })

    h_mat = np.asarray(homography, dtype=np.float64)
    lights_b: list[dict[str, float]] = []
    for light in lights_a:
        vec = h_mat @ np.array([light["x"], light["y"], 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-8 else 1e-8
        lights_b.append({
            "x": float(vec[0] / w),
            "y": float(vec[1] / w),
            "s": light["s"],
            "A": light["A"] * _log_uniform(rng, 0.70, 1.40),
        })

    b_event = "none"
    if float(rng.random()) < 0.30:
        if float(rng.random()) < 0.50:
            lights_b.append({
                "x": float(rng.uniform(0.0, float(width))),
                "y": float(rng.uniform(0.0, float(height))),
                "s": _log_uniform(rng, 0.015, 0.08) * short_side,
                "A": _log_uniform(rng, 10.0, 300.0),
            })
            b_event = "add"
        else:
            drop_idx = int(rng.integers(0, len(lights_b)))
            lights_b.pop(drop_idx)
            b_event = "remove"

    return {
        "a_base": a_base,
        "a_a": a_a,
        "a_b": a_b,
        "lights_a": lights_a,
        "lights_b": lights_b,
        "b_event": b_event,
    }


def render_lmap(
    ambient: float,
    lights: list[dict[str, float]],
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Render Lmap = a * (1 + sum_k A_k * (0.5 * exp(-0.5*(d/s)^2) + 0.5 / (1 + (d/s)^2)))."""
    ys = torch.arange(height, device=device, dtype=dtype).view(height, 1)
    xs = torch.arange(width, device=device, dtype=dtype).view(1, width)
    acc = torch.ones((height, width), device=device, dtype=dtype)
    for light in lights:
        dx = xs - float(light["x"])
        dy = ys - float(light["y"])
        u2 = (dx * dx + dy * dy) / (float(light["s"]) ** 2)
        profile = 0.5 * torch.exp(-0.5 * u2) + 0.5 / (1.0 + u2)
        acc = acc + float(light["A"]) * profile
    return acc * float(ambient)


def _compare_pair_files(args: tuple[Path, Path]) -> dict[str, Any]:
    path_old, path_new = args
    old = torch.load(path_old, map_location="cpu", weights_only=True)
    new = torch.load(path_new, map_location="cpu", weights_only=True)
    if set(old.keys()) != set(new.keys()):
        return {
            "path": path_new.name,
            "tensor_equal": False,
            "file_sha256_equal": False,
            "reason": f"key mismatch: {sorted(old.keys())} vs {sorted(new.keys())}",
        }
    for key in old:
        v_old, v_new = old[key], new[key]
        if isinstance(v_old, torch.Tensor):
            if not (
                isinstance(v_new, torch.Tensor)
                and v_old.dtype == v_new.dtype
                and v_old.shape == v_new.shape
                and v_old.contiguous().numpy().tobytes() == v_new.contiguous().numpy().tobytes()
            ):
                return {
                    "path": path_new.name,
                    "tensor_equal": False,
                    "file_sha256_equal": False,
                    "reason": f"tensor bitwise mismatch on key {key}",
                }
        elif v_old != v_new:
            return {
                "path": path_new.name,
                "tensor_equal": False,
                "file_sha256_equal": False,
                "reason": f"value mismatch on key {key}: {v_old!r} vs {v_new!r}",
            }
    sha_equal = file_digest(path_old) == file_digest(path_new)
    return {"path": path_new.name, "tensor_equal": True, "file_sha256_equal": sha_equal}


def verify_sym_cache(
    sym_manifest_path: Path,
    old_cache: Path,
    sym_cache: Path,
    *,
    workers: int = 12,
) -> dict[str, Any]:
    """Verify §1.3 bitwise equivalence: position < 128 all cases + all 256 clean cases."""
    manifest, digest = read_manifest(sym_manifest_path)
    targets_pos_lt128: list[tuple[Path, Path]] = []
    targets_clean_ge128: list[tuple[Path, Path]] = []
    for pos, image in enumerate(manifest["images"]):
        for case in image["cases"]:
            bkt = case["bucket"]
            p_old = cache_path(old_cache, pos, bkt)
            p_new = cache_path(sym_cache, pos, bkt)
            if pos < 128:
                targets_pos_lt128.append((p_old, p_new))
            elif case["clean"]:
                targets_clean_ge128.append((p_old, p_new))

    all_targets = targets_pos_lt128 + targets_clean_ge128
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_compare_pair_files, all_targets))

    n_lt128 = len(targets_pos_lt128)
    res_lt128 = results[:n_lt128]
    res_clean_ge128 = results[n_lt128:]
    failures = [r for r in results if not r["tensor_equal"]]
    return {
        "sym_manifest": str(sym_manifest_path.resolve()),
        "sym_manifest_sha256": digest,
        "old_cache": str(old_cache.resolve()),
        "sym_cache": str(sym_cache.resolve()),
        "pos_lt128_checked": len(res_lt128),
        "pos_lt128_bitwise_equal": sum(r["tensor_equal"] for r in res_lt128),
        "pos_lt128_file_sha256_equal": sum(r["file_sha256_equal"] for r in res_lt128),
        "clean_ge128_checked": len(res_clean_ge128),
        "clean_ge128_bitwise_equal": sum(r["tensor_equal"] for r in res_clean_ge128),
        "clean_all256_bitwise_equal": sum(
            r["tensor_equal"]
            for r in ([r for r in res_lt128 if r["path"].endswith("_clean.pt")] + res_clean_ge128)
        ),
        "all_passed": len(failures) == 0,
        "failures": failures[:20],
    }


def _save_entry(stored: dict, path: Path) -> None:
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
def build_hdr_cache(
    manifest_path: Path,
    coco_root: Path,
    cache_root: Path,
    device: torch.device,
    *,
    eld_calibration: Path = ELD_CAL,
    max_images: int = 256,
    workers: int = 12,
) -> dict[str, Any]:
    """Generate nighttime HDR validation cache (§3.1) and collect exact per-bucket stats (§3.2)."""
    manifest, digest = read_manifest(manifest_path)
    total_images = len(manifest["images"])
    limit = min(max_images, total_images)
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    metadata = {
        "protocol": PROTOCOL,
        "raw_synthesis": "unprocessing.canon5d4",
        "manifest_sha256": digest,
        "eld_calibration": str(eld_calibration),
        "geometry_preset": "v3b",
        "appearance_noop_prob": 0.40,
        "independent_rgb_gain": True,
        "noise_mode": "dark_raw_v4n_hdr",
        "rgb_gain_distribution": V3_RGB_GAIN,
        "hdr_spec": {
            "a_logU": [0.15, 0.60],
            "a_ab_mult_logU": [0.80, 1.25],
            "K_uniform_int": [1, 4],
            "s_frac_short_logU": [0.015, 0.08],
            "A_logU": [10.0, 300.0],
            "profile": "0.5 * exp(-0.5*(d/s)^2) + 0.5 / (1 + (d/s)^2)",
            "b_peak_mult_logU": [0.70, 1.40],
            "b_add_or_drop_prob": 0.30,
            "saturation": "clamp(sig * Lmap / r, max=W-B) before noise",
        },
    }
    metadata_path = cache_root / "metadata.json"
    if any(cache_root.glob("*.pt")):
        existing = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        if existing != metadata:
            raise ValueError(f"existing HDR cache in {cache_root} has mismatched metadata")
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
    dr_sat: dict[str, list[float]] = {b: [] for b in bucket_names}
    dr_pre_sat: dict[str, list[float]] = {b: [] for b in bucket_names}
    sat_frac: dict[str, list[float]] = {b: [] for b in bucket_names}
    knee_frac: dict[str, list[float]] = {b: [] for b in bucket_names}
    g0_vals: dict[str, list[float]] = {b: [] for b in bucket_names}
    g0_over_r: dict[str, list[float]] = {b: [] for b in bucket_names}
    noise_cap_flags: dict[str, list[float]] = {b: [] for b in bucket_names}
    b_events: dict[str, int] = {"none": 0, "add": 0, "remove": 0}

    started = perf_counter()
    requests_per_image = [
        [case_request(image, case, coco_root, independent_rgb_gain=True) for case in image["cases"]]
        for image in manifest["images"][:limit]
    ]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as prep_pool, ThreadPoolExecutor(max_workers=max(1, workers)) as save_pool:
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
        for pos, (image, reqs, prep_fut) in enumerate(zip(manifest["images"][:limit], requests_per_image, prep_futures, strict=True)):
            prepared = prep_fut.result()
            base = generator.generate_base(reqs[0], fixed_crop=True, prepared_images=prepared)
            h_np = base["homography"].detach().cpu().numpy()
            hdr_params = sample_hdr_params(image["base_seed"], h_np, height=HEIGHT, width=WIDTH)
            b_events[hdr_params["b_event"]] += 1

            lmap_a = render_lmap(hdr_params["a_a"], hdr_params["lights_a"], device=device)
            lmap_b = render_lmap(hdr_params["a_b"], hdr_params["lights_b"], device=device)
            lmap = torch.stack((lmap_a, lmap_b), dim=0)  # [2, H, W]

            sig_clean = (base["clean_bayer_dn"] - BLACK_LEVEL).clamp_min(0.0)
            valid_a = base["valid_pixels"][0, 0]
            valid_b = base["valid_pixels"][1, 0]
            valid_both = torch.stack((valid_a, valid_b), dim=0)

            for case, req in zip(image["cases"], reqs, strict=True):
                bkt = case["bucket"]
                r_a = 1.0 if req.clean else float(req.ratio_a)
                r_b = 1.0 if req.clean else float(req.ratio_b)
                r_vec = torch.tensor([r_a, r_b], device=device, dtype=sig_clean.dtype).view(2, 1, 1)

                sig_exposed = sig_clean * lmap / r_vec
                sat_mask = sig_exposed >= SIGNAL_RANGE
                sig_sat = sig_exposed.clamp_max(SIGNAL_RANGE)

                # Dynamic range P99/P50 on valid pixels (linear HDR signal after full-well saturation, and before)
                for v_idx, v_mask in ((0, valid_a), (1, valid_b)):
                    vals_sat = sig_sat[v_idx][v_mask]
                    q_sat = torch.quantile(vals_sat, vals_sat.new_tensor([0.50, 0.99]))
                    dr_sat[bkt].append(float(q_sat[1] / q_sat[0].clamp_min(1e-4)))

                    vals_pre = sig_exposed[v_idx][v_mask]
                    q_pre = torch.quantile(vals_pre, vals_pre.new_tensor([0.50, 0.99]))
                    dr_pre_sat[bkt].append(float(q_pre[1] / q_pre[0].clamp_min(1e-4)))

                sat_frac[bkt].append(float(sat_mask[valid_both].float().mean()))

                out_path = cache_path(cache_root, pos, bkt)
                if out_path.is_file():
                    pair_disk = torch.load(out_path, map_location="cpu", weights_only=True)
                    noisy = pair_disk["noisy_bayer_dn"].to(device)
                else:
                    if req.clean:
                        noisy = sig_sat + BLACK_LEVEL
                    else:
                        noisy = torch.stack((
                            eld.apply(sig_sat[0] + BLACK_LEVEL, 1.0, req.noise_a_seed, black_level=BLACK_LEVEL, rescale=False),
                            eld.apply(sig_sat[1] + BLACK_LEVEL, 1.0, req.noise_b_seed, black_level=BLACK_LEVEL, rescale=False),
                        ))
                    stored = {
                        name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                        for name, value in base.items()
                        if name not in ("clean_bayer_dn", "packed")
                    }
                    stored["noisy_bayer_dn"] = noisy.detach().cpu()
                    stored["ratios"] = (req.ratio_a, req.ratio_b)
                    save_futures.append(save_pool.submit(_save_entry, stored, out_path))

                # Contract V1 stats (locked on view A)
                p_norm = normalize_packed(pack_bayer_dn(noisy), black_level=BLACK_LEVEL, white_level=WHITE_LEVEL)
                g_info = estimate_gain(p_norm[0:1], CANON_WB_G_NORM)
                g0_val = float(g_info["g0"].item())
                g_sig_val = float(g_info["g_sig"].item())
                g_noise_val = float(g_info["g_noise"].item())
                _, k_stats = apply_contract(p_norm, CANON_WB_G_NORM, g_info["g0"].expand(2), return_stats=True)
                g0_vals[bkt].append(g0_val)
                g0_over_r[bkt].append(g0_val / r_a)
                noise_cap_flags[bkt].append(1.0 if g_noise_val < g_sig_val else 0.0)
                knee_frac[bkt].append(float(k_stats["knee_active_fraction"].item()))

        for fut in save_futures:
            fut.result()

    elapsed = perf_counter() - started
    buckets_summary: dict[str, Any] = {}
    for bkt in bucket_names:
        buckets_summary[bkt] = {
            "dr_p99_over_p50_sat": _dist_stats(dr_sat[bkt]),
            "dr_p99_over_p50_pre_sat": _dist_stats(dr_pre_sat[bkt]),
            "saturation_pixel_frac": _dist_stats(sat_frac[bkt]),
            "knee_active_pixel_frac": _dist_stats(knee_frac[bkt]),
            "g0": _dist_stats(g0_vals[bkt]),
            "g0_over_r": _dist_stats(g0_over_r[bkt]),
            "noise_cap_frac": float(np.mean(noise_cap_flags[bkt])),
        }

    return {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_root.resolve()),
        "images": limit,
        "cases": limit * len(bucket_names),
        "elapsed_seconds": elapsed,
        "b_light_events": b_events,
        "buckets": buckets_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sym", "hdr", "both"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=256)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Step 5 cache generation")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    STEP5_OUT.mkdir(parents=True, exist_ok=True)

    if args.mode in ("sym", "both"):
        t0 = perf_counter()
        if not SYM_MANIFEST.is_file():
            create_symmetric_manifest(SRC_MANIFEST, SYM_MANIFEST)
        eld = CanonELD(ELD_CAL)
        gen = PairGenerator(
            eld,
            device,
            geometry_preset="v3b",
            appearance_noop_prob=0.40,
            dark_raw=True,
        )
        cache_report = cache_validation(
            SYM_MANIFEST,
            COCO_ROOT,
            SYM_CACHE,
            gen,
            max_images=args.max_images,
            independent_rgb_gain=True,
            dark_raw=True,
            workers=args.workers,
        )
        build_seconds = perf_counter() - t0
        t1 = perf_counter()
        verify_report = verify_sym_cache(SYM_MANIFEST, V4N_CACHE, SYM_CACHE, workers=args.workers)
        verify_seconds = perf_counter() - t1
        out = {
            "cache_report": cache_report,
            "build_seconds": build_seconds,
            "verify_seconds": verify_seconds,
            "verification": verify_report,
        }
        write_json(STEP5_OUT / "sym_cache_check.json", out)
        print(json.dumps(out, indent=2), flush=True)
        if not verify_report["all_passed"]:
            raise RuntimeError("Symmetric cache bitwise verification FAILED")

    if args.mode in ("hdr", "both"):
        if not SYM_MANIFEST.is_file():
            raise FileNotFoundError(f"missing symmetric manifest: {SYM_MANIFEST}")
        hdr_report = build_hdr_cache(
            SYM_MANIFEST,
            COCO_ROOT,
            HDR_CACHE,
            device,
            max_images=args.max_images,
            workers=args.workers,
        )
        write_json(STEP5_OUT / "hdr_cache_stats.json", hdr_report)
        print(json.dumps(hdr_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
