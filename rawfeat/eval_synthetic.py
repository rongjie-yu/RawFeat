"""Zero-cache on-the-fly GPU evaluation for COCO-V4N-(sym/HDR/HighWB) and HPatches-V4N."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from .contract import CANON_WB_G_NORM, apply_contract, contract_from_bayer, estimate_gain, normalize_packed, pack_bayer_dn
from .data import (
    HEIGHT,
    V3_RGB_GAIN,
    WIDTH,
    PairGenerator,
    PairRequest,
    image_paths,
    prepare_pair_images,
)
from .features import extract_features
from .metrics import pair_metrics
from .model import configure_cpu_threads, configure_fp32, load_model
from .noise import CanonELD
from .sensor import BLACK_LEVEL, SIGNAL_RANGE, sample_bayer, sample_rgb_gain, unprocess_to_sensor_rgb


RATIOS = (1, 4, 16, 64, 100)
COCO_NOISY = tuple(map(str, RATIOS))
COCO_BUCKETS = ("clean", *COCO_NOISY)
HP_CONDITIONS = ("clean", "ratio1", "ratio4", "ratio16", "ratio64", "ratio100")
HP_NOISY = ("ratio1", "ratio4", "ratio16", "ratio64", "ratio100")
HP_SEED = 2027
HP_PROTOCOL = "rawfeat.hpatches.synthetic_raw.v1"
COCO_PROTOCOL = "rawfeat.coco.unprocessing.v1.sym"

PROTOCOLS: dict[str, dict[str, Any]] = {
    "deploy": {"threshold": 0.0005, "max_points": 1024, "lowe_ratio": 0.9},
    "top1024": {"threshold": -float("inf"), "max_points": 1024, "lowe_ratio": None},
    "default": {"threshold": 0.005, "max_points": 1024, "lowe_ratio": None},
}

PERCENT_METRICS = ("h_auc_1", "h_auc_3", "h_auc_5", "repeatability", "match_precision")
PIXEL_METRICS = ("corner_error", "localization_error")
COUNT_METRICS = ("correct_matches", "detected_a", "detected_b", "matches")
WB_RED_LOGU = (1.15, 2.30)
WB_BLUE_LOGU = (2.50, 4.00)
VALID_HP = np.ones((HEIGHT, WIDTH), dtype=bool)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def manifest_digest(manifest: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _serialize(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Manifest builders (COCO symmetric + HPatches)
# ---------------------------------------------------------------------------


def create_coco_manifest(coco_root: str | Path, output: str | Path, *, image_count: int = 256) -> dict[str, Any]:
    """Create the deterministic symmetric COCO validation manifest (seed=2027)."""
    paths = image_paths(coco_root, "val2017")
    if len(paths) < image_count:
        raise ValueError(f"validation manifest requires at least {image_count} images, found {len(paths)}")
    root = Path(coco_root)
    rng = np.random.default_rng(2027)
    selected = rng.choice(len(paths), size=image_count, replace=False)
    images = []
    for index in selected:
        chosen = paths[int(index)]
        relative = str(chosen.relative_to(root)) if chosen.is_relative_to(root) else chosen.name
        seeds = rng.integers(0, 2**31 - 1, size=5).tolist()
        cases = []
        for bucket in COCO_BUCKETS:
            clean = bucket == "clean"
            ratio = 1.0 if clean else float(bucket)
            noise_seed = rng.integers(0, 2**31 - 1, size=2).tolist()
            cases.append({
                "bucket": bucket,
                "ratio_a": ratio,
                "ratio_b": ratio,
                "noise_a_seed": noise_seed[0],
                "noise_b_seed": noise_seed[1],
                "clean": clean,
            })
        images.append({
            "image": relative,
            "crop_seed": seeds[0],
            "appearance_a_seed": seeds[1],
            "appearance_b_seed": seeds[2],
            "geometry_seed": seeds[3],
            "base_seed": seeds[4],
            "cases": cases,
        })
    manifest = {
        "protocol": COCO_PROTOCOL,
        "seed": 2027,
        "image_count": image_count,
        "case_count": image_count * len(COCO_BUCKETS),
        "images": images,
    }
    _write_json(Path(output), manifest)
    return manifest


def _hp_resize_transform(width: int, height: int) -> dict[str, Any]:
    scale = max(WIDTH / width, HEIGHT / height)
    resized_width = max(WIDTH, int(round(width * scale)))
    resized_height = max(HEIGHT, int(round(height * scale)))
    crop_left = (resized_width - WIDTH) // 2
    crop_top = (resized_height - HEIGHT) // 2
    scale_x = resized_width / width
    scale_y = resized_height / height
    matrix = np.array(
        [
            [scale_x, 0.0, (scale_x - 1.0) / 2.0 - crop_left],
            [0.0, scale_y, (scale_y - 1.0) / 2.0 - crop_top],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return {
        "source_width": int(width),
        "source_height": int(height),
        "resized_width": resized_width,
        "resized_height": resized_height,
        "scale": float(scale),
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "crop_left": int(crop_left),
        "crop_top": int(crop_top),
        "output_width": WIDTH,
        "output_height": HEIGHT,
        "T": matrix.tolist(),
    }


def _hp_stable_seed(global_seed: int, seq_pos: int, image_idx: int, ratio: int) -> int:
    state = np.random.SeedSequence([global_seed, seq_pos, image_idx, ratio, 0x4850]).generate_state(1, dtype=np.uint32)
    return int(state[0])


def create_hpatches_manifest(
    dataset_root: str | Path,
    output: str | Path,
    *,
    integrity_path: str | Path | None = None,
    seed: int = HP_SEED,
) -> dict[str, Any]:
    """Create the deterministic full-image HPatches synthetic-Raw manifest."""
    root = Path(dataset_root).resolve()
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name[:2] in ("i_", "v_"))
    if len(dirs) != 116:
        raise ValueError(f"expected 116 HPatches sequences in {root}, found {len(dirs)}")
    sequences = []
    for pos, d in enumerate(dirs):
        seq_type = "illumination" if d.name.startswith("i_") else "viewpoint"
        img_records, transforms = [], {}
        for idx in range(1, 7):
            img_path = d / f"{idx}.ppm"
            decoded = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if decoded is None:
                raise RuntimeError(f"cannot decode HPatches image: {img_path}")
            h, w = decoded.shape[:2]
            tf = _hp_resize_transform(w, h)
            transforms[idx] = tf
            noise_seeds: dict[str, int | None] = {"clean": None}
            for r in RATIOS:
                noise_seeds[f"ratio{r}"] = _hp_stable_seed(seed, pos, idx, r)
            img_records.append({
                "id": f"{d.name}/{idx}",
                "index": idx,
                "path": f"{d.name}/{idx}.ppm",
                "width": w,
                "height": h,
                "transform": tf,
                "noise_seeds": noise_seeds,
            })
        pairs = []
        ref_t = np.asarray(transforms[1]["T"], dtype=np.float64)
        inv_ref_t = np.linalg.inv(ref_t)
        for target in range(2, 7):
            h_raw = np.loadtxt(d / f"H_1_{target}", dtype=np.float64).reshape(3, 3)
            h_raw /= h_raw[2, 2]
            h_proc = np.asarray(transforms[target]["T"], dtype=np.float64) @ h_raw @ inv_ref_t
            h_proc /= h_proc[2, 2]
            pairs.append({
                "id": f"{d.name}/1->{target}",
                "reference_index": 1,
                "target_index": target,
                "reference_image_id": f"{d.name}/1",
                "target_image_id": f"{d.name}/{target}",
                "H_raw": h_raw.tolist(),
                "H_processed": h_proc.tolist(),
            })
        sequences.append({"name": d.name, "type": seq_type, "position": pos, "images": img_records, "pairs": pairs})

    conditions = [{"name": "clean", "clean": True, "ratio": None, "ratio_a": None, "ratio_b": None}] + [
        {"name": f"ratio{r}", "clean": False, "ratio": r, "ratio_a": r, "ratio_b": r} for r in RATIOS
    ]
    manifest = {
        "protocol": HP_PROTOCOL,
        "seed": int(seed),
        "dataset_root": str(root),
        "integrity_path": str(Path(integrity_path).resolve()) if integrity_path else None,
        "target_size": {"height": HEIGHT, "width": WIDTH},
        "conditions": conditions,
        "sequences": sequences,
        "sequence_count": len(sequences),
        "illumination_count": sum(s["type"] == "illumination" for s in sequences),
        "viewpoint_count": sum(s["type"] == "viewpoint" for s in sequences),
        "image_count": 6 * len(sequences),
        "pair_count": 5 * len(sequences),
        "condition_pair_count": 5 * len(sequences) * len(conditions),
    }
    _write_json(Path(output), manifest)
    return manifest


# ---------------------------------------------------------------------------
# Benchmark-specific deterministic synthesizers (exact Step 5/6/HPatches formulas)
# ---------------------------------------------------------------------------


def coco_case_request(image: dict[str, Any], case: dict[str, Any], coco_root: str | Path) -> PairRequest:
    seeds = np.random.SeedSequence([image["base_seed"], 1]).generate_state(2, dtype=np.uint32)
    gain_a, gain_b = (sample_rgb_gain(int(seed), **V3_RGB_GAIN) for seed in seeds)
    return PairRequest(
        image=str(Path(coco_root) / image["image"]),
        crop_seed=image["crop_seed"],
        appearance_a_seed=image["appearance_a_seed"],
        appearance_b_seed=image["appearance_b_seed"],
        geometry_seed=image["geometry_seed"],
        noise_a_seed=case["noise_a_seed"],
        noise_b_seed=case["noise_b_seed"],
        ratio_a=case["ratio_a"],
        ratio_b=case["ratio_b"],
        clean=case["clean"],
        rgb_gain=gain_a,
        rgb_gain_b=gain_b,
    )


def sample_eval_hdr_params(
    base_seed: int,
    homography: np.ndarray,
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> dict[str, Any]:
    """Exact Step 5 COCO-V4N-HDR Gaussian+Lorentzian light source parameters (salt=202605)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(base_seed), 202605]))
    short_side = float(min(height, width))
    a_base = _log_uniform(rng, 0.15, 0.60)
    a_a = a_base * _log_uniform(rng, 0.80, 1.25)
    a_b = a_base * _log_uniform(rng, 0.80, 1.25)
    num_lights = int(rng.integers(1, 5))  # U{1, 2, 3, 4}

    def _light() -> dict[str, float]:
        return {
            "x": float(rng.uniform(0.0, float(width))),
            "y": float(rng.uniform(0.0, float(height))),
            "s": _log_uniform(rng, 0.015, 0.08) * short_side,
            "A": _log_uniform(rng, 10.0, 300.0),
        }

    lights_a = [_light() for _ in range(num_lights)]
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

    if float(rng.random()) < 0.30:
        if float(rng.random()) < 0.50:
            lights_b.append(_light())
        else:
            lights_b.pop(int(rng.integers(0, len(lights_b))))
    return {"a_a": a_a, "a_b": a_b, "lights_a": lights_a, "lights_b": lights_b}


def render_eval_hdr_lmap(
    ambient: float,
    lights: list[dict[str, float]],
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact Step 5 Gaussian+Lorentzian profile: a * (1 + sum A * (0.5*exp(-0.5*u^2) + 0.5/(1+u^2)))."""
    ys = torch.arange(height, device=device, dtype=dtype).view(height, 1)
    xs = torch.arange(width, device=device, dtype=dtype).view(1, width)
    acc = torch.ones((height, width), device=device, dtype=dtype)
    for light in lights:
        dx = xs - float(light["x"])
        dy = ys - float(light["y"])
        u2 = (dx * dx + dy * dy) / (float(light["s"]) ** 2)
        acc = acc + float(light["A"]) * (0.5 * torch.exp(-0.5 * u2) + 0.5 / (1.0 + u2))
    return acc * float(ambient)


def sample_highwb(base_seed: int) -> tuple[float, float]:
    """Exact Step 6 COCO-V4N-HighWB camera WB (salt=202607)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(base_seed), 202607]))
    return _log_uniform(rng, WB_RED_LOGU[0], WB_RED_LOGU[1]), _log_uniform(rng, WB_BLUE_LOGU[0], WB_BLUE_LOGU[1])


def _prepare_hpatches_image(path: Path, transform: dict[str, Any]) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cannot decode HPatches image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if transform["scale"] < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (transform["resized_width"], transform["resized_height"]), interpolation=interp)
    top, left = transform["crop_top"], transform["crop_left"]
    cropped = resized[top : top + HEIGHT, left : left + WIDTH]
    return np.ascontiguousarray(cropped).astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# On-the-fly COCO evaluator (coco-sym, coco-hdr, coco-highwb)
# ---------------------------------------------------------------------------


def _summarize_coco_buckets(by_bucket: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for bucket, samples in by_bucket.items():
        vals: dict[str, Any] = {}
        for name in (*PERCENT_METRICS, *PIXEL_METRICS, *COUNT_METRICS):
            finite = [float(s[name]) for s in samples if s[name] is not None and math.isfinite(float(s[name]))]
            vals[name] = float(np.mean(finite)) if finite else None
        vals["cases"] = len(samples)
        vals["homography_failures"] = sum(
            s["corner_error"] is None or not math.isfinite(float(s["corner_error"])) for s in samples
        )
        buckets[bucket] = vals
    return buckets


def _eval_coco_pair_cpu(
    feat_a: dict[str, np.ndarray],
    feat_b: dict[str, np.ndarray],
    homography: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    meta: dict[str, Any],
    lowe_ratio: float | None,
) -> dict[str, Any]:
    m = pair_metrics(feat_a, feat_b, homography, valid_a, valid_b, ransac_seed=2027, lowe_ratio=lowe_ratio)
    return {**meta, **{k: _serialize(v) for k, v in m.items()}}


@torch.inference_mode()
def evaluate_coco(
    model: torch.nn.Module,
    *,
    mode: str = "sym",
    protocol: str = "deploy",
    manifest_path: str | Path = "manifests/coco_val2017_seed2027_sym.json",
    coco_root: str | Path = "/homes/rongjie/datasets/coco",
    eld_calibration: str | Path = "third_party/ELD/camera_params/release/CanonEOS5D4_params.npy",
    max_images: int = 256,
    threshold: float | None = None,
    max_points: int | None = None,
    lowe_ratio: float | None = ...,  # type: ignore[assignment]
    subpixel: str = "none",
    workers: int = 8,
    output: str | Path | None = None,
    save_per_pair: bool = False,
) -> dict[str, Any]:
    """Evaluate model on COCO-V4N-(sym | hdr | highwb) with 0 disk cache."""
    if mode not in ("sym", "hdr", "highwb"):
        raise ValueError(f"unsupported COCO mode: {mode!r}")
    if protocol not in PROTOCOLS:
        raise ValueError(f"unsupported protocol: {protocol!r}")
    if model.training:
        raise ValueError("evaluation requires model.eval()")

    sel = PROTOCOLS[protocol]
    eff_thresh = float(sel["threshold"] if threshold is None else threshold)
    eff_max_pts = int(sel["max_points"] if max_points is None else max_points)
    eff_lowe = sel["lowe_ratio"] if lowe_ratio is ... else lowe_ratio

    device = next(model.parameters()).device
    configure_cpu_threads()
    configure_fp32()
    manifest = json.loads(Path(manifest_path).read_text())
    digest = manifest_digest(manifest)
    images = manifest["images"][: min(max_images, len(manifest["images"]))]
    eld = CanonELD(eld_calibration)
    generator = PairGenerator(eld, device, appearance_noop_prob=0.40)

    started = perf_counter()
    requests_per_image = [
        [coco_case_request(img, case, coco_root) for case in img["cases"]]
        for img in images
    ]

    num_workers = max(1, int(workers))
    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    rows: list[dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as prep_pool, ThreadPoolExecutor(
            max_workers=num_workers
        ) as metric_pool:
            prep_futures = [
                prep_pool.submit(prepare_pair_images, reqs[0], fixed_crop=True, appearance_noop_prob=0.40)
                for reqs in requests_per_image
            ]
            metric_futures = []
            for pos, (img, reqs, prep_fut) in enumerate(zip(images, requests_per_image, prep_futures, strict=True)):
                prepared = prep_fut.result()
                if mode == "highwb":
                    wb_r, wb_b = sample_highwb(int(img["base_seed"]))
                    wb_g_norm: tuple[float, float, float, float] = (wb_r, 1.0, 1.0, wb_b)
                    base = generator.generate_base(
                        reqs[0], fixed_crop=True, prepared_images=prepared, red_gain=wb_r, blue_gain=wb_b
                    )
                else:
                    wb_g_norm = CANON_WB_G_NORM
                    base = generator.generate_base(reqs[0], fixed_crop=True, prepared_images=prepared)

                valid_gpu = base["valid_pixels"][:, 0]
                valid_np = valid_gpu.detach().cpu().numpy()
                homography_np = base["homography"].detach().cpu().numpy()

                lmap: torch.Tensor | None = None
                sig_clean: torch.Tensor | None = None
                if mode == "hdr":
                    hdr_p = sample_eval_hdr_params(int(img["base_seed"]), homography_np, height=HEIGHT, width=WIDTH)
                    lmap_a = render_eval_hdr_lmap(hdr_p["a_a"], hdr_p["lights_a"], device=device)
                    lmap_b = render_eval_hdr_lmap(hdr_p["a_b"], hdr_p["lights_b"], device=device)
                    lmap = torch.stack((lmap_a, lmap_b), dim=0)
                    sig_clean = (base["clean_bayer_dn"] - BLACK_LEVEL).clamp_min(0.0)

                noisy_cases: list[torch.Tensor] = []
                for req in reqs:
                    if mode == "hdr":
                        assert lmap is not None and sig_clean is not None
                        r_a = 1.0 if req.clean else float(req.ratio_a)
                        r_b = 1.0 if req.clean else float(req.ratio_b)
                        r_vec = torch.tensor([r_a, r_b], device=device, dtype=sig_clean.dtype).view(2, 1, 1)
                        sig_sat = (sig_clean * lmap / r_vec).clamp_max(SIGNAL_RANGE)
                        if req.clean:
                            noisy = sig_sat + BLACK_LEVEL
                        else:
                            noisy = torch.stack((
                                eld.apply(sig_sat[0] + BLACK_LEVEL, 1.0, req.noise_a_seed, black_level=BLACK_LEVEL, rescale=False),
                                eld.apply(sig_sat[1] + BLACK_LEVEL, 1.0, req.noise_b_seed, black_level=BLACK_LEVEL, rescale=False),
                            ))
                    else:
                        noisy = generator.apply_dark_noise(base["clean_bayer_dn"], req)
                    noisy_cases.append(noisy)

                noisy_all = torch.cat(noisy_cases, dim=0)
                p_all = normalize_packed(pack_bayer_dn(noisy_all))
                g0_cases = estimate_gain(p_all[0::2], wb_g_norm)["g0"]
                packed_all = apply_contract(p_all, wb_g_norm, g0_cases.repeat_interleave(2))
                dense = model(packed_all)
                feats = extract_features(
                    dense["logits"],
                    dense["descriptors"],
                    valid=valid_gpu.repeat(len(reqs), 1, 1),
                    threshold=eff_thresh,
                    max_points=eff_max_pts,
                    subpixel=subpixel,
                )
                for c_idx, case in enumerate(img["cases"]):
                    fa, fb = feats[2 * c_idx], feats[2 * c_idx + 1]
                    np_a = {"points": fa["points"].detach().cpu().numpy(), "descriptors": fa["descriptors"].detach().cpu().numpy()}
                    np_b = {"points": fb["points"].detach().cpu().numpy(), "descriptors": fb["descriptors"].detach().cpu().numpy()}
                    meta = {
                        "image_position": pos,
                        "source": img["image"],
                        "bucket": case["bucket"],
                        "ratio_a": case["ratio_a"],
                        "ratio_b": case["ratio_b"],
                    }
                    metric_futures.append(
                        metric_pool.submit(
                            _eval_coco_pair_cpu,
                            np_a,
                            np_b,
                            homography_np,
                            valid_np[0],
                            valid_np[1],
                            meta,
                            eff_lowe,
                        )
                    )
            for fut in metric_futures:
                rows.append(fut.result())
    finally:
        cv2.setNumThreads(prev_cv_threads)

    by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in COCO_BUCKETS}
    for r in rows:
        by_bucket[r["bucket"]].append(r)
    buckets = _summarize_coco_buckets(by_bucket)
    score = float(np.mean([buckets[b]["h_auc_5"] for b in COCO_NOISY]))
    summary = {
        "benchmark": f"coco-{mode}",
        "protocol": protocol,
        "manifest_sha256": digest,
        "preprocessing": "rawfeat.contract.v1",
        "threshold": None if math.isinf(eff_thresh) else eff_thresh,
        "max_points": eff_max_pts,
        "lowe_ratio": eff_lowe,
        "images": len(images),
        "cases": len(rows),
        "score": score,
        "clean_h_auc_5": buckets["clean"]["h_auc_5"],
        "buckets": buckets,
        "elapsed_seconds": perf_counter() - started,
    }
    if output is not None:
        out_dir = Path(output)
        _write_json(out_dir / "summary.json", summary)
        if save_per_pair:
            tmp = out_dir / "per_pair.jsonl.tmp"
            tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            tmp.replace(out_dir / "per_pair.jsonl")
    return summary


# ---------------------------------------------------------------------------
# On-the-fly HPatches-V4N evaluator
# ---------------------------------------------------------------------------


def _eval_hp_seq_cpu(
    seq_name: str,
    seq_type: str,
    cond: str,
    feats: dict[str, dict[str, np.ndarray]],
    pairs: list[dict[str, Any]],
    lowe_ratio: float | None,
) -> list[dict[str, Any]]:
    out = []
    for pair in pairs:
        homography = np.asarray(pair["H_processed"], dtype=np.float64)
        m = pair_metrics(
            feats[pair["reference_image_id"]],
            feats[pair["target_image_id"]],
            homography,
            VALID_HP,
            VALID_HP,
            ransac_seed=HP_SEED,
            lowe_ratio=lowe_ratio,
        )
        out.append({
            "sequence": seq_name,
            "type": seq_type,
            "condition": cond,
            "target_index": pair["target_index"],
            **{k: _serialize(v) for k, v in m.items()},
        })
    return out


def _summarize_hp_group(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    selected = rows if group == "all" else [r for r in rows if r["type"] == group]
    by_seq_cond: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in selected:
        by_seq_cond[(r["sequence"], r["condition"])].append(r)

    fields = (*PERCENT_METRICS, *PIXEL_METRICS, *COUNT_METRICS)
    buckets: dict[str, dict[str, Any]] = {}
    for cond in HP_CONDITIONS:
        seq_means: list[dict[str, float | None]] = []
        for (seq, c), items in sorted(by_seq_cond.items()):
            if c != cond:
                continue
            sm: dict[str, float | None] = {}
            for f in fields:
                vals = [float(x[f]) for x in items if x[f] is not None and math.isfinite(float(x[f]))]
                sm[f] = float(np.mean(vals)) if vals else None
            seq_means.append(sm)
        agg: dict[str, Any] = {"sequences": len(seq_means)}
        for f in fields:
            vals = [float(x[f]) for x in seq_means if x[f] is not None]
            agg[f] = float(np.mean(vals)) if vals else None
        buckets[cond] = agg

    noisy_mean = {}
    for f in fields:
        vals = [float(buckets[c][f]) for c in HP_NOISY if buckets[c][f] is not None]
        noisy_mean[f] = float(np.mean(vals)) if vals else None
    return {
        "sequences": len({r["sequence"] for r in selected}),
        "pairs": len(selected),
        "score": noisy_mean["h_auc_5"],
        "clean_h_auc_5": buckets["clean"]["h_auc_5"],
        "noisy_mean": noisy_mean,
        "buckets": buckets,
    }


@torch.inference_mode()
def evaluate_hpatches(
    model: torch.nn.Module,
    *,
    protocol: str = "deploy",
    manifest_path: str | Path = "manifests/hpatches_synthetic_raw_v1.json",
    eld_calibration: str | Path = "third_party/ELD/camera_params/release/CanonEOS5D4_params.npy",
    sequences: Iterable[str] | None = None,
    subpixel: str = "none",
    workers: int = 8,
    output: str | Path | None = None,
    save_per_pair: bool = False,
) -> dict[str, Any]:
    """Evaluate model on HPatches-V4N with 0 disk cache (Contract V1 locked on image 1)."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unsupported protocol: {protocol!r}")
    if model.training:
        raise ValueError("evaluation requires model.eval()")

    sel = PROTOCOLS[protocol]
    eff_thresh = float(sel["threshold"])
    eff_max_pts = int(sel["max_points"])
    eff_lowe = sel["lowe_ratio"]

    device = next(model.parameters()).device
    configure_cpu_threads()
    configure_fp32()
    manifest = json.loads(Path(manifest_path).read_text())
    digest = manifest_digest(manifest)
    dataset_root = Path(manifest["dataset_root"])
    seq_filter = set(sequences) if sequences is not None else None
    seq_list = [s for s in manifest["sequences"] if seq_filter is None or s["name"] in seq_filter]
    if not seq_list:
        raise ValueError("no HPatches sequences matched selection")
    eld = CanonELD(eld_calibration)

    started = perf_counter()
    num_workers = max(1, int(workers))
    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    rows: list[dict[str, Any]] = []

    def _load_seq_images(seq: dict[str, Any]) -> list[np.ndarray]:
        return [_prepare_hpatches_image(dataset_root / img["path"], img["transform"]) for img in seq["images"]]

    try:
        with ThreadPoolExecutor(max_workers=num_workers) as prep_pool, ThreadPoolExecutor(
            max_workers=num_workers
        ) as metric_pool:
            prep_futures = [prep_pool.submit(_load_seq_images, seq) for seq in seq_list]
            metric_futures = []
            for seq, prep_fut in zip(seq_list, prep_futures, strict=True):
                rgb_list = prep_fut.result()
                rgb_batch = torch.from_numpy(np.stack(rgb_list, axis=0)).permute(0, 3, 1, 2).to(device)
                clean_bayers = sample_bayer(unprocess_to_sensor_rgb(rgb_batch, rgb_gain=1.0))

                for cond in HP_CONDITIONS:
                    if cond == "clean":
                        noisy_batch = clean_bayers
                    else:
                        ratio = int(cond.removeprefix("ratio"))
                        noisy_batch = torch.stack(
                            [
                                eld.apply(
                                    clean_bayers[i], ratio, int(img["noise_seeds"][cond]), black_level=BLACK_LEVEL, rescale=False
                                )
                                for i, img in enumerate(seq["images"])
                            ],
                            dim=0,
                        )
                    packed, _ = contract_from_bayer(noisy_batch, ref_bayer_dn=noisy_batch[0:1])
                    dense = model(packed)
                    outs = extract_features(
                        dense["logits"],
                        dense["descriptors"],
                        threshold=eff_thresh,
                        max_points=eff_max_pts,
                        subpixel=subpixel,
                    )
                    feats: dict[str, dict[str, np.ndarray]] = {
                        img["id"]: {
                            "points": out["points"].detach().cpu().numpy(),
                            "descriptors": out["descriptors"].detach().cpu().numpy(),
                        }
                        for img, out in zip(seq["images"], outs, strict=True)
                    }
                    metric_futures.append(
                        metric_pool.submit(_eval_hp_seq_cpu, seq["name"], seq["type"], cond, feats, seq["pairs"], eff_lowe)
                    )
            for fut in metric_futures:
                rows.extend(fut.result())
    finally:
        cv2.setNumThreads(prev_cv_threads)

    groups = {g: _summarize_hp_group(rows, g) for g in ("all", "viewpoint", "illumination")}
    summary = {
        "benchmark": "hpatches",
        "protocol": protocol,
        "manifest_sha256": digest,
        "preprocessing": "rawfeat.contract.v1",
        "threshold": None if math.isinf(eff_thresh) else eff_thresh,
        "max_points": eff_max_pts,
        "lowe_ratio": eff_lowe,
        "score": groups["all"]["score"],
        "clean_h_auc_5": groups["all"]["clean_h_auc_5"],
        "groups": groups,
        "elapsed_seconds": perf_counter() - started,
    }
    if output is not None:
        out_dir = Path(output)
        _write_json(out_dir / "summary.json", summary)
        if save_per_pair:
            tmp = out_dir / "per_pair.jsonl.tmp"
            tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            tmp.replace(out_dir / "per_pair.jsonl")
    return summary


def run_synthetic_eval(
    checkpoint: str | Path,
    *,
    benchmark: str = "all",
    protocol: str = "deploy",
    output: str | Path | None = None,
    coco_root: str | Path = "/homes/rongjie/datasets/coco",
    coco_manifest: str | Path = "manifests/coco_val2017_seed2027_sym.json",
    hpatches_manifest: str | Path = "manifests/hpatches_synthetic_raw_v1.json",
    eld_calibration: str | Path = "third_party/ELD/camera_params/release/CanonEOS5D4_params.npy",
    max_images: int = 256,
    sequences: Iterable[str] | None = None,
    device: str = "cuda:0",
    workers: int = 8,
    save_per_pair: bool = False,
) -> dict[str, Any]:
    """Run one or all 4 synthetic benchmarks on-the-fly with 0 GB disk cache."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for synthetic Raw evaluation")
    target = torch.device(device)
    torch.cuda.set_device(target)
    configure_fp32()
    model = load_model(checkpoint, target)

    targets = ["coco-sym", "coco-hdr", "coco-highwb", "hpatches"] if benchmark == "all" else [benchmark]
    results: dict[str, Any] = {}
    for name in targets:
        sub_out = (Path(output) / name) if (output is not None and len(targets) > 1) else output
        if name.startswith("coco-"):
            results[name] = evaluate_coco(
                model,
                mode=name.removeprefix("coco-"),
                protocol=protocol,
                manifest_path=coco_manifest,
                coco_root=coco_root,
                eld_calibration=eld_calibration,
                max_images=max_images,
                workers=workers,
                output=sub_out,
                save_per_pair=save_per_pair,
            )
        elif name == "hpatches":
            results[name] = evaluate_hpatches(
                model,
                protocol=protocol,
                manifest_path=hpatches_manifest,
                eld_calibration=eld_calibration,
                sequences=sequences,
                workers=workers,
                output=sub_out,
                save_per_pair=save_per_pair,
            )
        else:
            raise ValueError(f"unknown benchmark: {name!r}")

    if len(targets) == 1:
        return results[targets[0]]

    combined = {
        "checkpoint": str(Path(checkpoint).resolve()),
        "protocol": protocol,
        "scores": {k: v["score"] for k, v in results.items()},
        "benchmarks": results,
    }
    if output is not None:
        _write_json(Path(output) / "summary.json", combined)
    return combined
