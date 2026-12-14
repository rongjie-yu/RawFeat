"""Fixed COCO synthetic Raw validation cache and student/baseline evaluation."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .baseline import baseline_features
from .contract import contract_from_bayer
from .data import PairGenerator, PairRequest, image_paths, prepare_pair_images
from .features import extract_features
from .metrics import mutual_nearest, pair_metrics
from .sensor import BLACK_LEVEL, WB_ANCHOR, pack_student, sample_rgb_gain


RATIOS = (1, 4, 16, 64, 100)
PROTOCOL = "rawfeat.coco.unprocessing.v1"
BASELINE_PREPROCESSING = "rawslam.meanad.uint16.v1"
PERCENT_METRICS = ("h_auc_1", "h_auc_3", "h_auc_5", "repeatability", "match_precision")
COUNT_METRICS = ("correct_matches", "detected_a", "detected_b", "matches", "homography_failures")
PIXEL_METRICS = ("corner_error", "localization_error")
V3_RGB_GAIN = {"mean": 0.75, "std": 0.25, "min_inv_gain": 0.15, "max_inv_gain": 1.25}


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity_digest(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create_manifest(coco_root: str | Path, output: str | Path, *, image_count: int = 256) -> dict:
    paths = image_paths(coco_root, "val2017")
    if len(paths) < image_count:
        raise ValueError(f"validation manifest requires at least {image_count} images, found {len(paths)}")
    root = Path(coco_root)
    rng = np.random.default_rng(2027)
    selected = rng.choice(len(paths), size=image_count, replace=False)
    images = []
    half = image_count // 2
    three_quarters = (image_count * 3) // 4
    for position, index in enumerate(selected):
        chosen = paths[int(index)]
        relative = str(chosen.relative_to(root)) if chosen.is_relative_to(root) else chosen.name
        seeds = rng.integers(0, 2**31 - 1, size=5).tolist()
        base = {
            "image": relative,
            "crop_seed": seeds[0],
            "appearance_a_seed": seeds[1],
            "appearance_b_seed": seeds[2],
            "geometry_seed": seeds[3],
            "base_seed": seeds[4],
        }
        cases = []
        for bucket in ("clean", *map(str, RATIOS)):
            if bucket == "clean":
                ratio_a = ratio_b = 1.0
                clean = True
            else:
                ratio = float(bucket)
                if position < half:
                    ratio_a = ratio_b = ratio
                elif position < three_quarters:
                    ratio_a, ratio_b = 1.0, ratio
                else:
                    ratio_a, ratio_b = ratio, 1.0
                clean = False
            noise_seed = rng.integers(0, 2**31 - 1, size=2).tolist()
            cases.append({
                "bucket": bucket,
                "ratio_a": ratio_a,
                "ratio_b": ratio_b,
                "noise_a_seed": noise_seed[0],
                "noise_b_seed": noise_seed[1],
                "clean": clean,
            })
        images.append({**base, "cases": cases})
    manifest = {
        "protocol": PROTOCOL,
        "seed": 2027,
        "image_count": image_count,
        "case_count": image_count * (1 + len(RATIOS)),
        "images": images,
    }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def create_symmetric_manifest(source_path: str | Path, output_path: str | Path) -> dict:
    """Create a symmetric validation manifest where every non-clean case has ratio_a == ratio_b == float(bucket)."""
    source, _ = read_manifest(source_path)
    protocol = str(source.get("protocol", PROTOCOL))
    if not protocol.endswith(".sym"):
        protocol = f"{protocol}.sym"
    images = []
    for image in source["images"]:
        cases = []
        for case in image["cases"]:
            updated = dict(case)
            if not updated["clean"]:
                ratio = float(updated["bucket"])
                updated["ratio_a"] = ratio
                updated["ratio_b"] = ratio
            cases.append(updated)
        images.append({**image, "cases": cases})
    manifest = {**source, "protocol": protocol, "images": images}
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(path: str | Path) -> tuple[dict, str]:
    manifest = json.loads(Path(path).read_text())
    images = manifest.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("manifest must contain a non-empty images list")
    return manifest, manifest_digest(manifest)


def case_request(
    image: dict, case: dict, coco_root: str | Path, *, independent_rgb_gain: bool = False
) -> PairRequest:
    gain_a, gain_b = 1.0, None
    if independent_rgb_gain:
        # Gains depend on the source image only, so all noise buckets share the clean target.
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


def cache_path(root: str | Path, image_position: int, bucket: str) -> Path:
    return Path(root) / f"{image_position:03d}_{bucket}.pt"


def _save_cache_entry(stored: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(stored, temporary)
    temporary.replace(path)


@torch.no_grad()
def cache_validation(
    manifest_path: str | Path,
    coco_root: str | Path,
    cache_root: str | Path,
    generator: PairGenerator,
    *,
    max_images: int = 256,
    independent_rgb_gain: bool = False,
    dark_raw: bool = False,
    workers: int = 8,
) -> dict:
    if dark_raw and not generator.dark_raw:
        raise ValueError("dark_raw cache_validation requires a PairGenerator initialized with dark_raw=True")
    manifest, digest = read_manifest(manifest_path)
    total_images = len(manifest["images"])
    limit = min(max_images, total_images)
    if limit <= 0:
        raise ValueError("max_images must be positive")
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "protocol": PROTOCOL,
        "raw_synthesis": "unprocessing.canon5d4",
        "manifest_sha256": digest,
        "eld_calibration": str(generator.eld.calibration),
        "geometry_preset": generator.geometry_preset,
        "appearance_noop_prob": generator.appearance_noop_prob,
        "independent_rgb_gain": independent_rgb_gain,
    }
    if dark_raw:
        metadata["noise_mode"] = "dark_raw_v4n"
    if independent_rgb_gain:
        metadata["rgb_gain_distribution"] = V3_RGB_GAIN
    else:
        metadata["rgb_gain"] = 1.0
    metadata_path = cache_root / "metadata.json"
    stored_metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    if any(cache_root.glob("*.pt")):
        existing = {
            "geometry_preset": "v2", "appearance_noop_prob": 0.70, "independent_rgb_gain": False,
            **stored_metadata,
        }
        if any(existing.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"existing validation cases in {cache_root} have different cache metadata")
    elif stored_metadata != metadata:
        temporary = metadata_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary.replace(metadata_path)
    completed = 0
    pending: list[tuple[int, dict, list[PairRequest], list[Path]]] = []
    for position, image in enumerate(manifest["images"][:limit]):
        paths = [cache_path(cache_root, position, case["bucket"]) for case in image["cases"]]
        if all(path.is_file() for path in paths):
            completed += len(paths)
            continue
        requests = [
            case_request(image, case, coco_root, independent_rgb_gain=independent_rgb_gain)
            for case in image["cases"]
        ]
        pending.append((position, image, requests, paths))

    skip_keys = ("clean_bayer_dn", "packed") if dark_raw else ("clean_bayer_dn",)
    if pending:
        num_workers = max(1, int(workers))
        with ThreadPoolExecutor(max_workers=num_workers) as prep_pool, ThreadPoolExecutor(max_workers=num_workers) as save_pool:
            prep_futures = [
                prep_pool.submit(
                    prepare_pair_images,
                    requests[0],
                    fixed_crop=True,
                    appearance_noop_prob=generator.appearance_noop_prob,
                )
                for _, _, requests, _ in pending
            ]
            save_futures = []
            for (_, _, requests, paths), prep_fut in zip(pending, prep_futures, strict=True):
                prepared_images = prep_fut.result()
                base = generator.generate_base(requests[0], fixed_crop=True, prepared_images=prepared_images)
                for request, path in zip(requests, paths, strict=True):
                    if path.is_file():
                        completed += 1
                        continue
                    result = generator.apply_noise(base, request)
                    stored = {
                        name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                        for name, value in result.items()
                        if name not in skip_keys
                    }
                    save_futures.append(save_pool.submit(_save_cache_entry, stored, path))
                    completed += 1
            for fut in save_futures:
                fut.result()
    expected = total_images * (1 + len(RATIOS))
    return {
        "manifest_sha256": digest,
        "cached_cases": completed,
        "expected_cases": expected,
        "full_protocol": completed == expected,
    }


def _numpy_features(features: list[dict[str, torch.Tensor]]) -> list[dict[str, np.ndarray]]:
    return [{name: tensor.detach().cpu().numpy() for name, tensor in view.items()} for view in features]


def _serialize_metric(value: float | int) -> float | int | None:
    return value if np.isfinite(value) else None


def baseline_comparison(student_buckets: dict, baseline_buckets: dict) -> dict:
    """Per-bucket baseline values and signed student-minus-baseline differences."""
    differences = {}
    for bucket, student in student_buckets.items():
        baseline = baseline_buckets[bucket]
        difference = {}
        for name in PERCENT_METRICS:
            difference[f"{name}_percentage_points"] = 100 * (student[name] - baseline[name])
        for name in COUNT_METRICS + PIXEL_METRICS:
            left, right = student[name], baseline[name]
            difference[name] = left - right if left is not None and right is not None else None
        differences[bucket] = difference
    return differences


def summarize_buckets(metrics_by_bucket: dict[str, list[dict]]) -> dict:
    buckets = {}
    for bucket, samples in metrics_by_bucket.items():
        values = {}
        for name in (*PERCENT_METRICS, *PIXEL_METRICS, *COUNT_METRICS[:-1]):
            finite = [
                float(sample[name])
                for sample in samples
                if sample[name] is not None and np.isfinite(sample[name])
            ]
            values[name] = float(np.mean(finite)) if finite else None
        values["cases"] = len(samples)
        values["homography_failures"] = sum(
            sample["corner_error"] is None or not np.isfinite(sample["corner_error"])
            for sample in samples
        )
        buckets[bucket] = values
    return buckets


def baseline_subset(summary_path: str | Path, max_images: int) -> dict:
    rows_path = Path(summary_path).parent / "per_pair.jsonl"
    samples = {bucket: [] for bucket in ("clean", *map(str, RATIOS))}
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    selected = [row for row in rows if 0 <= row["image_position"] < max_images]
    identities = {(row["image_position"], row["bucket"]) for row in selected}
    expected = {(position, bucket) for position in range(max_images) for bucket in samples}
    if identities != expected or len(selected) != len(expected):
        raise RuntimeError("baseline per-pair results do not cover the requested validation subset")
    for row in selected:
        samples[row["bucket"]].append(row)
    return summarize_buckets(samples)


def _visualize(
    pair: dict,
    features: list[dict[str, np.ndarray]],
    path: Path,
    *,
    lowe_ratio: float | None = None,
) -> None:
    gray = pair["srgb_gray"][:, 0].numpy()
    canvas = np.concatenate([np.clip(frame * 255, 0, 255).astype(np.uint8) for frame in gray], axis=1)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    pts_a, pts_b = features[0]["points"], features[1]["points"]
    ia, ib = mutual_nearest(features[0]["descriptors"], features[1]["descriptors"], lowe_ratio=lowe_ratio)
    for left, right in zip(pts_a[ia[:100]], pts_b[ib[:100]]):
        cv2.line(canvas, tuple(np.rint(left).astype(int)), tuple(np.rint(right + [640, 0]).astype(int)), (0, 160, 0), 1)
    for view, offset in zip(features, (0, 640)):
        for point in view["points"][:1024]:
            cv2.circle(canvas, (round(float(point[0])) + offset, round(float(point[1]))), 1, (0, 0, 255), -1)
    cv2.imwrite(str(path), canvas)


def _evaluate_pair_cpu(
    numpy_features: list[dict[str, np.ndarray]],
    homography: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    meta: dict,
    save_predictions: bool,
    pred_path: Path | None,
    viz_path: Path | None,
    srgb_gray: np.ndarray | None,
    *,
    lowe_ratio: float | None = None,
) -> tuple[str, dict, dict]:
    metrics = pair_metrics(
        numpy_features[0],
        numpy_features[1],
        homography,
        valid_a,
        valid_b,
        lowe_ratio=lowe_ratio,
    )
    row = {
        **meta,
        **{key: _serialize_metric(value) for key, value in metrics.items()},
    }
    if save_predictions and pred_path is not None:
        match_a, match_b = mutual_nearest(
            numpy_features[0]["descriptors"],
            numpy_features[1]["descriptors"],
            lowe_ratio=lowe_ratio,
        )
        np.savez_compressed(
            pred_path,
            points_a=numpy_features[0]["points"],
            scores_a=numpy_features[0]["scores"],
            descriptors_a=numpy_features[0]["descriptors"],
            points_b=numpy_features[1]["points"],
            scores_b=numpy_features[1]["scores"],
            descriptors_b=numpy_features[1]["descriptors"],
            match_indices_a=match_a,
            match_indices_b=match_b,
        )
        if viz_path is not None and srgb_gray is not None:
            _visualize({"srgb_gray": torch.from_numpy(srgb_gray)}, numpy_features, viz_path, lowe_ratio=lowe_ratio)
    return meta["bucket"], metrics, row


@torch.no_grad()
def evaluate(
    manifest_path: str | Path,
    cache_root: str | Path,
    output: str | Path,
    *,
    model: torch.nn.Module | None = None,
    teacher: torch.nn.Module | None = None,
    baseline_summary: str | Path | None = None,
    max_images: int = 256,
    subpixel: str = "none",
    save_predictions: bool = True,
    input_contract: str = "none",
    oracle_rescale: bool = False,
    threshold: float = 0.005,
    max_points: int = 1024,
    lowe_ratio: float | None = None,
    metric_workers: int = 8,
    executor: Executor | None = None,
) -> dict:
    if (model is None) == (teacher is None):
        raise ValueError("pass exactly one of student model or baseline teacher")
    if model is not None and model.training:
        raise ValueError("validation requires student eval mode")
    if input_contract not in ("none", "v1"):
        raise ValueError(f"unsupported input_contract: {input_contract!r}")
    if input_contract != "none" and oracle_rescale:
        raise ValueError("input_contract and oracle_rescale are mutually exclusive")
    if lowe_ratio is not None and not (np.isfinite(float(lowe_ratio)) and 0.0 < float(lowe_ratio) <= 1.0):
        raise ValueError(f"lowe_ratio must lie in (0, 1], got {lowe_ratio!r}")
    manifest, digest = read_manifest(manifest_path)
    total_images = len(manifest["images"])
    limit = min(max_images, total_images)
    if limit <= 0:
        raise ValueError("max_images must be positive")
    cache_root = Path(cache_root)
    baseline_data = json.loads(Path(baseline_summary).read_text()) if baseline_summary is not None else None

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "predictions"
    visualizations = output / "visualizations"
    if save_predictions:
        predictions.mkdir(exist_ok=True)
        visualizations.mkdir(exist_ok=True)
    device = next((model or teacher).parameters()).device
    metrics_by_bucket: dict[str, list[dict]] = {name: [] for name in ("clean", *map(str, RATIOS))}
    rows = []

    own_executor = executor is None and metric_workers > 1
    active_executor = ThreadPoolExecutor(max_workers=int(metric_workers)) if own_executor else executor
    prev_cv_threads = cv2.getNumThreads()
    if active_executor is not None:
        cv2.setNumThreads(1)
    futures = []
    try:
        for position, image in enumerate(manifest["images"][:limit]):
            for case in image["cases"]:
                bucket = case["bucket"]
                path = cache_path(cache_root, position, bucket)
                if not path.is_file():
                    raise FileNotFoundError(f"missing validation case: {path}")
                pair = torch.load(path, map_location="cpu", weights_only=True)
                valid = pair["valid_pixels"][:, 0].to(device)
                contract_info: dict[str, float] = {}
                if model is not None:
                    wb_g_norm = pair.get("white_balance_g_norm")
                    if input_contract == "v1":
                        noisy_bayer = pair["noisy_bayer_dn"].to(device)
                        if wb_g_norm is not None:
                            packed_in, gain_info = contract_from_bayer(
                                noisy_bayer, ref_bayer_dn=noisy_bayer[0:1], white_balance=wb_g_norm
                            )
                        else:
                            packed_in, gain_info = contract_from_bayer(noisy_bayer, ref_bayer_dn=noisy_bayer[0:1])
                        contract_info = {
                            "contract_g0": float(gain_info["g0"].item()),
                            "contract_g_sig": float(gain_info["g_sig"].item()),
                            "contract_g_noise": float(gain_info["g_noise"].item()),
                        }
                    elif oracle_rescale:
                        noisy_bayer = pair["noisy_bayer_dn"].to(device).clone()
                        if not case["clean"]:
                            noisy_bayer[0] = (noisy_bayer[0] - BLACK_LEVEL) * float(case["ratio_a"]) + BLACK_LEVEL
                            noisy_bayer[1] = (noisy_bayer[1] - BLACK_LEVEL) * float(case["ratio_b"]) + BLACK_LEVEL
                        if wb_g_norm is not None:
                            wb_oracle = tuple(WB_ANCHOR * float(x) for x in wb_g_norm)
                            packed_in = pack_student(noisy_bayer, white_balance=wb_oracle)
                        else:
                            packed_in = pack_student(noisy_bayer)
                    else:
                        packed_in = pair["packed"].to(device)
                    result = model(packed_in)
                    features = extract_features(
                        result["logits"],
                        result["descriptors"],
                        valid=valid,
                        threshold=threshold,
                        max_points=max_points,
                        subpixel=subpixel,
                    )
                else:
                    features = baseline_features(teacher, pair["noisy_bayer_dn"], valid=valid)
                numpy_features = _numpy_features(features)
                valid_np = pair["valid_pixels"][:, 0].numpy()
                homography_np = pair["homography"].numpy()
                meta = {
                    "image_position": position,
                    "source": image["image"],
                    "bucket": bucket,
                    "ratio_a": case["ratio_a"],
                    "ratio_b": case["ratio_b"],
                    **contract_info,
                }
                pred_path = predictions / f"{position:03d}_{bucket}.npz" if save_predictions else None
                need_viz = save_predictions and model is not None and bucket == str(RATIOS[-1]) and position < 16
                viz_path = visualizations / f"{position:03d}.png" if need_viz else None
                srgb_gray = pair["srgb_gray"].numpy() if need_viz else None
                if active_executor is not None:
                    futures.append(active_executor.submit(
                        _evaluate_pair_cpu,
                        numpy_features,
                        homography_np,
                        valid_np[0],
                        valid_np[1],
                        meta,
                        save_predictions,
                        pred_path,
                        viz_path,
                        srgb_gray,
                        lowe_ratio=lowe_ratio,
                    ))
                else:
                    bkt, metrics, row = _evaluate_pair_cpu(
                        numpy_features,
                        homography_np,
                        valid_np[0],
                        valid_np[1],
                        meta,
                        save_predictions,
                        pred_path,
                        viz_path,
                        srgb_gray,
                        lowe_ratio=lowe_ratio,
                    )
                    metrics_by_bucket[bkt].append(metrics)
                    rows.append(row)
        for fut in futures:
            bkt, metrics, row = fut.result()
            metrics_by_bucket[bkt].append(metrics)
            rows.append(row)
    finally:
        if own_executor and active_executor is not None:
            active_executor.shutdown(wait=True)
        if active_executor is not None:
            cv2.setNumThreads(prev_cv_threads)
    (output / "per_pair.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    buckets = summarize_buckets(metrics_by_bucket)
    score = float(np.mean([buckets[str(ratio)]["h_auc_5"] for ratio in RATIOS]))
    preprocessing = (
        BASELINE_PREPROCESSING
        if teacher is not None
        else ("rawfeat.contract.v1" if input_contract == "v1" else "rawfeat.student.v1")
    )
    summary = {
        "protocol": PROTOCOL,
        "manifest_sha256": digest,
        "preprocessing": preprocessing,
        "full_protocol": limit == total_images and len(rows) == total_images * (1 + len(RATIOS)),
        "score": score,
        "buckets": buckets,
        "cases": len(rows),
    }
    if subpixel != "none":
        summary["subpixel"] = subpixel
    if lowe_ratio is not None:
        summary["lowe_ratio"] = float(lowe_ratio)
        summary["threshold"] = float(threshold)
    if baseline_data is not None:
        baseline_buckets = (
            baseline_data["buckets"]
            if limit == total_images
            else baseline_subset(baseline_summary, limit)
        )
        baseline_score = float(np.mean([baseline_buckets[str(ratio)]["h_auc_5"] for ratio in RATIOS]))
        summary["baseline_images"] = limit
        summary["baseline_score"] = baseline_score
        summary["score_delta_percentage_points"] = 100 * (score - baseline_score)
        summary["baseline_buckets"] = baseline_buckets
        summary["bucket_deltas"] = baseline_comparison(buckets, baseline_buckets)
        summary["bucket_deltas_percentage_points"] = {
            key: 100 * (buckets[key]["h_auc_5"] - baseline_buckets[key]["h_auc_5"])
            for key in map(str, RATIOS)
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
