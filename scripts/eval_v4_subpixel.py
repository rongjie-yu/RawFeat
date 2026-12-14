"""Run the zero-training RawFeat V4 subpixel protocol from the repository root."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from rawfeat import hpatches, validation
from rawfeat.checkpoint import load_training_checkpoint, write_json
from rawfeat.features import SUBPIXEL_METHODS, _refine_subpixel, extract_features, score_map
from rawfeat.metrics import pair_metrics
from rawfeat.model import RawFeatureExtractor
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import pack_student

CHECKPOINT = Path("weights/v3/checkpoint_step_100000_bnrecal.pt")
HP_CACHE = Path("outputs/hpatches_synthetic_raw_v2/cache_full")
HP_MANIFEST = Path("outputs/hpatches_synthetic_raw_v2/full_step076000_single_image/manifest.json")
COCO_CACHE = Path("outputs/validation_cache_v3")
COCO_MANIFEST = Path("manifests/coco_val2017_seed2027.json")
COCO_BASELINE = Path("outputs/baseline_v3/summary.json")
COCO_NONE = Path("outputs/v4_prep/coco_v3_eval/v3_100k_rc")
OUTPUT = Path("outputs/v4_prep/subpixel_eval")
BOOTSTRAP_REPEATS = 5_000
GROUPS = ("all", "viewpoint", "illumination")
HP_FIELDS = {
    "m1": "h_auc_1", "m3": "h_auc_3", "m5": "h_auc_5", "ce": "corner_error",
    "prec": "match_precision", "repeatability": "repeatability",
    "localization_error": "localization_error", "cm": "correct_matches",
    "matches": "matches", "det_a": "detected_a", "det_b": "detected_b",
}
COCO_FIELDS = ("h_auc_1", "h_auc_3", "h_auc_5", "localization_error", "repeatability", "match_precision")
VALID = np.ones((hpatches.HPATCHES_HEIGHT, hpatches.HPATCHES_WIDTH), dtype=bool)


def get_rows(path: Path) -> list[dict]:
    with path.open() as file:
        return [json.loads(line) for line in file]


def average_buckets(buckets: dict, names: tuple[str, ...], fields: tuple[str, ...]) -> dict:
    averaged = {}
    for field in fields:
        values = [buckets[bucket][field] for bucket in names if buckets[bucket][field] is not None]
        averaged[field] = float(np.mean(values)) if values else None
    return averaged


def paired_intervals(rows: list[dict], reference: list[dict], *, unit: str, bucket: str,
                     conditions: tuple[str, ...], fields: tuple[str, ...]) -> dict:
    """Resample whole sequences/sources, keeping both methods and all selected conditions paired."""
    units = sorted({row[unit] for row in reference})
    index = {label: i for i, label in enumerate(units)}
    condition_index = {label: i for i, label in enumerate(conditions)}
    rng = np.random.default_rng(hpatches.BOOTSTRAP_SEED)
    draws = rng.integers(len(units), size=(BOOTSTRAP_REPEATS, len(units)))
    output = {}
    for field in fields:
        sums = np.zeros((len(units), len(conditions)))
        counts = np.zeros(sums.shape, dtype=np.int32)
        for row, base in zip(rows, reference, strict=True):
            condition = base[bucket]
            if condition in condition_index and row[field] is not None and base[field] is not None:
                coordinate = (index[base[unit]], condition_index[condition])
                sums[coordinate] += row[field] - base[field]
                counts[coordinate] += 1
        values = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        present = counts > 0
        # Average targets within the sequence, then sources/sequences within each condition.
        drawn_sums = values[draws].sum(axis=1)
        drawn_counts = present[draws].sum(axis=1)
        complete = (drawn_counts > 0).all(axis=1)
        samples = (drawn_sums[complete] / drawn_counts[complete]).mean(axis=1)
        output[field] = {
            "delta": float((values.sum(axis=0) / present.sum(axis=0)).mean()) if present.any(axis=0).all() else None,
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) else [None, None],
            "units_with_paired_values": present.sum(axis=0).tolist(),
            "valid_resamples": len(samples),
        }
    return output


def row_for_hpatches(pair: dict, features: dict, condition: str) -> list[dict]:
    homography = np.asarray(pair["H_processed"], dtype=np.float64)
    rows = []
    for mode, views in features.items():
        metrics = pair_metrics(views[pair["reference_image_id"]], views[pair["target_image_id"]],
                               homography, VALID, VALID, ransac_seed=hpatches.HPATCHES_SEED)
        rows.append({
            "method": mode, "sequence": pair["sequence"], "type": pair["type"],
            "target_index": pair["target_index"], "condition": condition,
            **{key: validation._serialize_metric(metrics[source]) for key, source in HP_FIELDS.items()},
        })
    return rows


@torch.inference_mode()
def hpatches_pass(model: RawFeatureExtractor, device: torch.device, manifest: dict,
                  methods: dict[str, tuple[str, bool]], rows_file, workers: int) -> dict:
    point_stats = {mode: Counter() for mode in methods if mode != "none"}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for condition in hpatches.CONDITIONS:
            pending = deque()
            started = perf_counter_ns()
            for sequence in manifest["sequences"]:
                features = {mode: {} for mode in methods}
                for image in sequence["images"]:
                    path = hpatches.cache_path(HP_CACHE, image["id"], condition)
                    noisy = hpatches.load_cache_entry(path)["noisy_bayer_dn"]
                    dense = model(pack_student(noisy[None].to(device)))
                    integer_points = None
                    for mode, (method, points_only) in methods.items():
                        output = extract_features(dense["logits"], dense["descriptors"],
                                                  subpixel=method, points_only=points_only)[0]
                        view = {key: output[key].cpu().numpy() for key in ("points", "descriptors")}
                        features[mode][image["id"]] = view
                        if mode == "none":
                            integer_points = view["points"]
                        elif integer_points is not None:
                            if view["points"].shape != integer_points.shape:
                                raise RuntimeError(f"subpixel candidate count differs for {mode}, {image['id']}")
                            delta = view["points"] - integer_points
                            if np.any(np.abs(delta) > 0.5):
                                raise RuntimeError(f"invalid subpixel candidates for {mode}, {image['id']}")
                            point_stats[mode].update(
                                candidates=len(delta), unchanged=int((delta == 0).all(axis=1).sum()))
                pairs = [{**pair, "sequence": sequence["name"], "type": sequence["type"]}
                         for pair in sequence["pairs"]]
                pending.append(executor.map(partial(row_for_hpatches, features=features, condition=condition), pairs))
                if len(pending) >= workers:
                    append_rows(rows_file, pending.popleft())
            while pending:
                append_rows(rows_file, pending.popleft())
            rows_file.flush()
            print(f"HPatches {condition} ({', '.join(methods)}): {(perf_counter_ns() - started) / 1e9:.1f}s",
                  flush=True)
    return {mode: {**counts, "unchanged_fraction": counts["unchanged"] / counts["candidates"]}
            for mode, counts in point_stats.items() if counts["candidates"]}


def append_rows(file, batches) -> None:
    for rows in batches:
        file.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)


def hpatches_summary(rows: list[dict], modes: tuple[str, ...]) -> dict:
    by_method = {mode: [row for row in rows if row["method"] == mode] for mode in modes}
    pair_keys = lambda group: [(row["sequence"], row["target_index"], row["condition"]) for row in group]
    keys = pair_keys(by_method["none"])
    if len(keys) != 3480 or len(set(keys)) != 3480 or any(pair_keys(group) != keys for group in by_method.values()):
        raise RuntimeError("HPatches methods must cover the same 3480 pairs")
    for mode, group in by_method.items():
        if any((row["det_a"], row["det_b"]) != (base["det_a"], base["det_b"])
               for row, base in zip(group, by_method["none"], strict=True)):
            raise RuntimeError(f"HPatches candidate counts differ for {mode}")
    result = {}
    for mode, mode_rows in by_method.items():
        result[mode] = {}
        for group in GROUPS:
            selected = [row for row in mode_rows if group == "all" or row["type"] == group]
            buckets = {}
            for condition in hpatches.CONDITIONS:
                samples = [row for row in selected if row["condition"] == condition]
                buckets[condition] = {
                    "pairs": len(samples),
                    **{key: hpatches._mean_finite(samples, key) for key in HP_FIELDS},
                    "homography_failures": sum(row["ce"] is None for row in samples),
                }
            result[mode][group] = {
                "sequences": len({row["sequence"] for row in selected}),
                "buckets": buckets,
                "noisy_mean": average_buckets(buckets, hpatches.NOISY_CONDITIONS, tuple(HP_FIELDS)),
            }
            if mode != "none":
                reference = [row for row in by_method["none"] if group == "all" or row["type"] == group]
                result[mode][group]["paired_vs_none"] = {
                    key: paired_intervals(selected, reference, unit="sequence", bucket="condition",
                                          conditions=conditions, fields=("m1", "m3", "m5"))
                    for key, conditions in (("clean", ("clean",)), ("noisy_mean", hpatches.NOISY_CONDITIONS))
                }
    return result


def run_hpatches(model: RawFeatureExtractor, device: torch.device, workers: int) -> None:
    manifest, digest = hpatches.read_manifest(HP_MANIFEST)
    target = OUTPUT / "hpatches_per_pair.jsonl"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w") as file:
        point_stats = hpatches_pass(model, device, manifest,
                                    {mode: (mode, False) for mode in SUBPIXEL_METHODS}, file, workers)
    results = hpatches_summary(get_rows(temporary), SUBPIXEL_METHODS)
    ranking = sorted(SUBPIXEL_METHODS[1:],
                     key=lambda mode: tuple(results[mode]["all"]["noisy_mean"][key] for key in ("m5", "m3", "m1")),
                     reverse=True)
    print(f"HPatches noisy M@5 ranking: {ranking}", flush=True)
    best = ranking[0]
    ablation = f"{best}_points_only"
    with temporary.open("a") as file:
        hpatches_pass(model, device, manifest, {ablation: (best, True)}, file, workers)
    results = hpatches_summary(get_rows(temporary), (*SUBPIXEL_METHODS, ablation))
    for group in GROUPS:
        for condition in hpatches.CONDITIONS:
            for field in ("repeatability", "localization_error"):
                if results[best][group]["buckets"][condition][field] != results[ablation][group]["buckets"][condition][field]:
                    raise RuntimeError(f"points-only refinement changed localization: {group}, {condition}, {field}")
    temporary.replace(target)
    write_json(OUTPUT / "hpatches_summary.json", {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": validation.file_digest(CHECKPOINT),
        "manifest": str(HP_MANIFEST), "manifest_sha256": digest, "cache": str(HP_CACHE),
        "inference_dtype": "float32", "tf32": False, "batch_size": 1,
        "homography": {"method": "USAC_MAGSAC", "ransacReprojThreshold": 3.0, "maxIters": 10000,
                       "confidence": 0.999, "seed": hpatches.HPATCHES_SEED},
        "bootstrap": {"resamples": BOOTSTRAP_REPEATS, "unit": "sequence", "seed": hpatches.BOOTSTRAP_SEED},
        "ranking_rule": "All five-ratio noisy M@5, then M@3, then M@1",
        "softargmax_log_temperature": 1.0,
        "ranked_methods": ranking, "points_only_method": ablation, "point_stats": point_stats,
        "methods": results,
    })


def run_coco(model: RawFeatureExtractor) -> None:
    best = json.loads((OUTPUT / "hpatches_summary.json").read_text())["ranked_methods"][:2]
    noisy = tuple(map(str, validation.RATIOS))
    conditions = ("clean", *noisy)
    _, digest = validation.read_manifest(COCO_MANIFEST)
    summary = json.loads((COCO_NONE / "summary.json").read_text())
    reference = get_rows(COCO_NONE / "per_pair.jsonl")
    keys = [(row["image_position"], row["bucket"]) for row in reference]
    if summary["manifest_sha256"] != digest or len(keys) != 1536 or len(set(keys)) != 1536:
        raise RuntimeError("COCO reference must cover the full matching manifest")
    results = {}
    for mode in ("none", *best):
        result_path = COCO_NONE if mode == "none" else OUTPUT / "coco_v3" / mode
        if mode != "none":
            summary = validation.evaluate(COCO_MANIFEST, COCO_CACHE, result_path, model=model,
                                          baseline_summary=COCO_BASELINE, subpixel=mode, save_predictions=False)
        buckets = summary["buckets"]
        results[mode] = {"buckets": buckets, "noisy_mean": average_buckets(buckets, noisy, COCO_FIELDS),
                         "results_path": str(result_path)}
        if mode != "none":
            rows = get_rows(result_path / "per_pair.jsonl")
            actual = [(row["image_position"], row["bucket"]) for row in rows]
            if actual != keys or any((row["detected_a"], row["detected_b"]) != (base["detected_a"], base["detected_b"])
                                     for row, base in zip(rows, reference, strict=True)):
                raise RuntimeError(f"COCO cases or candidate counts differ for {mode}")
            subsets = {name: (name,) for name in conditions}
            subsets["noisy_mean"] = noisy
            results[mode]["paired_vs_none"] = {
                key: paired_intervals(rows, reference, unit="image_position", bucket="bucket",
                                      conditions=subset, fields=COCO_FIELDS)
                for key, subset in subsets.items()
            }
            print(f"COCO-V3 {mode}: {summary['cases']} cases", flush=True)
    write_json(OUTPUT / "coco_v3_summary.json", {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": validation.file_digest(CHECKPOINT),
        "manifest": str(COCO_MANIFEST), "manifest_sha256": digest, "cache": str(COCO_CACHE),
        "inference_dtype": "float32", "tf32": False,
        "bootstrap": {"resamples": BOOTSTRAP_REPEATS, "unit": "source_image", "seed": hpatches.BOOTSTRAP_SEED},
        "methods": results,
    })


@torch.inference_mode()
def run_latency(model: RawFeatureExtractor, device: torch.device) -> None:
    image = hpatches.iter_manifest_images(hpatches.read_manifest(HP_MANIFEST)[0])[0]
    noisy = hpatches.load_cache_entry(hpatches.cache_path(HP_CACHE, image["id"], "clean"))["noisy_bayer_dn"]
    packed = pack_student(noisy[None].to(device))
    assert packed.shape == (1, 4, 240, 320)
    dense = model(packed)
    best = json.loads((OUTPUT / "hpatches_summary.json").read_text())["ranked_methods"][0]
    modes = {mode: (mode, False) for mode in SUBPIXEL_METHODS}
    modes[f"{best}_points_only"] = (best, True)
    representatives = list(modes)

    def extract(mode: str):
        method, points_only = modes[mode]
        return extract_features(dense["logits"], dense["descriptors"], subpixel=method, points_only=points_only)

    for _ in range(20):
        for mode in modes:
            extract(mode)
    milliseconds = {mode: [] for mode in modes}
    for repeat in range(100):
        rotate = repeat % len(modes)
        for mode in representatives[rotate:] + representatives[:rotate]:
            torch.cuda.synchronize(device)
            start = perf_counter_ns()
            extract(mode)
            torch.cuda.synchronize(device)
            milliseconds[mode].append((perf_counter_ns() - start) / 1e6)

    results = {}
    for mode, samples in milliseconds.items():
        delta = np.asarray(samples) - milliseconds["none"]
        results[mode] = {
            "mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples)),
            "extra_mean_ms": float(delta.mean()), "extra_median_ms": float(np.median(delta)),
            "samples_ms": samples,
        }
    # Time the host-side fit separately from GPU contention and tensor transfers.
    cpu_scores = score_map(dense["logits"])[0].cpu().numpy()
    cpu_points = extract("none")[0]["points"].cpu().numpy()
    fit_only = {}
    for mode in SUBPIXEL_METHODS[1:]:
        for _ in range(20):
            _refine_subpixel(cpu_scores, cpu_points, mode)
        samples = []
        for _ in range(100):
            start = perf_counter_ns()
            _refine_subpixel(cpu_scores, cpu_points, mode)
            samples.append((perf_counter_ns() - start) / 1e6)
        fit_only[mode] = {"mean_ms": float(np.mean(samples)), "median_ms": float(np.median(samples))}
    write_json(OUTPUT / "latency.json", {
        "device": torch.cuda.get_device_name(device), "input_shape": list(packed.shape),
        "image": image["id"], "condition": "clean", "warmup_per_method": 20, "repeats": 100,
        "scope": "feature extraction with CUDA synchronization; common model forward reused",
        "extra_definition": "difference to none within each rotated timing round",
        "methods": results,
        "host_fit_only": {"candidates": len(cpu_points), "methods": fit_only},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("hpatches", "coco", "latency"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = RawFeatureExtractor().to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(load_training_checkpoint(CHECKPOINT)["student"], strict=True)
    if args.stage == "hpatches":
        run_hpatches(model, device, args.metric_workers)
    elif args.stage == "coco":
        run_coco(model)
    else:
        run_latency(model, device)


if __name__ == "__main__":
    main()
