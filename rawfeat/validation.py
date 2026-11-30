"""Fixed COCO synthetic Raw validation cache and student/baseline evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .baseline import baseline_features
from .data import PairGenerator, PairRequest, image_paths
from .features import extract_features
from .metrics import mutual_nearest, pair_metrics


RATIOS = (1, 4, 16, 64, 100)
PROTOCOL = "rawfeat.coco.unprocessing.v1"
BASELINE_PREPROCESSING = "rawslam.meanad.uint16.v1"
PERCENT_METRICS = ("h_auc_1", "h_auc_3", "h_auc_5", "repeatability", "match_precision")
COUNT_METRICS = ("correct_matches", "detected_a", "detected_b", "matches", "homography_failures")
PIXEL_METRICS = ("corner_error", "localization_error")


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


def read_manifest(path: str | Path) -> tuple[dict, str]:
    manifest = json.loads(Path(path).read_text())
    images = manifest.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("manifest must contain a non-empty images list")
    return manifest, manifest_digest(manifest)


def case_request(image: dict, case: dict, coco_root: str | Path) -> PairRequest:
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
        rgb_gain=1.0,
    )


def cache_path(root: str | Path, image_position: int, bucket: str) -> Path:
    return Path(root) / f"{image_position:03d}_{bucket}.pt"


@torch.no_grad()
def cache_validation(
    manifest_path: str | Path,
    coco_root: str | Path,
    cache_root: str | Path,
    generator: PairGenerator,
    *,
    max_images: int = 256,
) -> dict:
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
        "rgb_gain": 1.0,
        "manifest_sha256": digest,
        "eld_calibration": str(generator.eld.calibration),
    }
    (cache_root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    completed = 0
    for position, image in enumerate(manifest["images"][:limit]):
        paths = [cache_path(cache_root, position, case["bucket"]) for case in image["cases"]]
        if all(path.is_file() for path in paths):
            completed += len(paths)
            continue
        first = case_request(image, image["cases"][0], coco_root)
        base = generator.generate_base(first, fixed_crop=True)
        for case, path in zip(image["cases"], paths):
            if path.is_file():
                completed += 1
                continue
            result = generator.apply_noise(base, case_request(image, case, coco_root))
            stored = {
                name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                for name, value in result.items()
                if name != "clean_bayer_dn"
            }
            temporary = path.with_suffix(".tmp")
            torch.save(stored, temporary)
            temporary.replace(path)
            completed += 1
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


def _visualize(pair: dict, features: list[dict[str, np.ndarray]], path: Path) -> None:
    gray = pair["srgb_gray"][:, 0].numpy()
    canvas = np.concatenate([np.clip(frame * 255, 0, 255).astype(np.uint8) for frame in gray], axis=1)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    pts_a, pts_b = features[0]["points"], features[1]["points"]
    ia, ib = mutual_nearest(features[0]["descriptors"], features[1]["descriptors"])
    for left, right in zip(pts_a[ia[:100]], pts_b[ib[:100]]):
        cv2.line(canvas, tuple(np.rint(left).astype(int)), tuple(np.rint(right + [640, 0]).astype(int)), (0, 160, 0), 1)
    for view, offset in zip(features, (0, 640)):
        for point in view["points"][:1024]:
            cv2.circle(canvas, (round(float(point[0])) + offset, round(float(point[1]))), 1, (0, 0, 255), -1)
    cv2.imwrite(str(path), canvas)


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
) -> dict:
    if (model is None) == (teacher is None):
        raise ValueError("pass exactly one of student model or baseline teacher")
    if model is not None and model.training:
        raise ValueError("validation requires student eval mode")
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
    predictions.mkdir(exist_ok=True)
    visualizations = output / "visualizations"
    visualizations.mkdir(exist_ok=True)
    device = next((model or teacher).parameters()).device
    metrics_by_bucket: dict[str, list[dict]] = {name: [] for name in ("clean", *map(str, RATIOS))}
    rows = []
    for position, image in enumerate(manifest["images"][:limit]):
        for case in image["cases"]:
            bucket = case["bucket"]
            path = cache_path(cache_root, position, bucket)
            if not path.is_file():
                raise FileNotFoundError(f"missing validation case: {path}")
            pair = torch.load(path, map_location="cpu", weights_only=True)
            valid = pair["valid_pixels"][:, 0].to(device)
            if model is not None:
                result = model(pair["packed"].to(device))
                features = extract_features(result["logits"], result["descriptors"], valid=valid)
            else:
                features = baseline_features(teacher, pair["noisy_bayer_dn"], valid=valid)
            numpy_features = _numpy_features(features)
            valid_np = pair["valid_pixels"][:, 0].numpy()
            metrics = pair_metrics(
                numpy_features[0],
                numpy_features[1],
                pair["homography"].numpy(),
                valid_np[0],
                valid_np[1],
            )
            metrics_by_bucket[bucket].append(metrics)
            row = {
                "image_position": position,
                "source": image["image"],
                "bucket": bucket,
                "ratio_a": case["ratio_a"],
                "ratio_b": case["ratio_b"],
                **{key: _serialize_metric(value) for key, value in metrics.items()},
            }
            rows.append(row)
            match_a, match_b = mutual_nearest(numpy_features[0]["descriptors"], numpy_features[1]["descriptors"])
            np.savez_compressed(
                predictions / f"{position:03d}_{bucket}.npz",
                points_a=numpy_features[0]["points"],
                scores_a=numpy_features[0]["scores"],
                descriptors_a=numpy_features[0]["descriptors"],
                points_b=numpy_features[1]["points"],
                scores_b=numpy_features[1]["scores"],
                descriptors_b=numpy_features[1]["descriptors"],
                match_indices_a=match_a,
                match_indices_b=match_b,
            )
            if model is not None and bucket == str(RATIOS[-1]) and position < 16:
                _visualize(pair, numpy_features, visualizations / f"{position:03d}.png")
    (output / "per_pair.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    buckets = summarize_buckets(metrics_by_bucket)
    score = float(np.mean([buckets[str(ratio)]["h_auc_5"] for ratio in RATIOS]))
    summary = {
        "protocol": PROTOCOL,
        "manifest_sha256": digest,
        "preprocessing": BASELINE_PREPROCESSING if teacher is not None else "rawfeat.student.v1",
        "full_protocol": limit == total_images and len(rows) == total_images * (1 + len(RATIOS)),
        "score": score,
        "buckets": buckets,
        "cases": len(rows),
    }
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
