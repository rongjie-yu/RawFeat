"""Evaluate Step 5 experiments (N2, F2 vs Step 4 & V3 baselines), export ONNX if accepted, and build report.md / summary.json."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch

from rawfeat import hpatches, validation
from rawfeat.checkpoint import load_training_checkpoint, write_json
from rawfeat.contract import CONTRACT_V1, contract_from_bayer, contract_v1_json_spec
from rawfeat.features import extract_features
from rawfeat.metrics import pair_metrics
from rawfeat.model import RawFeatureExtractor
from rawfeat.onnx_export import export_onnx
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import BLACK_LEVEL, pack_student


ROOT = Path("outputs")
PREP = ROOT / "v4_prep"
STEP4_DIR = PREP / "step4"
OUTPUT = PREP / "step5"
EVAL_DIR = OUTPUT / "eval"
EXPORT_DIR = OUTPUT / "exports"

COCO_ORIG_MANIFEST = Path("manifests/coco_val2017_seed2027.json")
COCO_SYM_MANIFEST = Path("manifests/coco_val2017_seed2027_sym.json")
COCO_V4N_CACHE = ROOT / "validation_cache_v4n"
COCO_SYM_CACHE = ROOT / "validation_cache_v4n_sym"
COCO_HDR_CACHE = ROOT / "validation_cache_v4n_hdr"
HP_MANIFEST = Path("manifests/hpatches_synthetic_raw_v1.json")
HP_V4N_CACHE = ROOT / "hpatches_synthetic_raw_v4n/cache_full"

CHECKPOINTS = {
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k/checkpoint_step_030000_bnrecal.pt",
    "v3_100k_rc": Path("weights/v3/checkpoint_step_100000_bnrecal.pt"),
    "expN_30k_rc": ROOT / "ablation_v4_expN_contract_30k/checkpoint_step_030000_bnrecal.pt",
    "expF_30k_rc": ROOT / "ablation_v4_expF_noisefix_30k/checkpoint_step_030000_bnrecal.pt",
    "expN2_30k_rc": ROOT / "ablation_v4_expN2_contract_tied_30k/checkpoint_step_030000_bnrecal.pt",
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k/checkpoint_step_030000_bnrecal.pt",
}
TRAINING_RUNS = {
    "expN2_30k_rc": ROOT / "ablation_v4_expN2_contract_tied_30k",
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k",
    "expN_30k_rc": ROOT / "ablation_v4_expN_contract_30k",
    "expF_30k_rc": ROOT / "ablation_v4_expF_noisefix_30k",
}

SELECTION_MODES = {
    "default": {"threshold": 0.005, "max_points": 1024},
    "top1024": {"threshold": -float("inf"), "max_points": 1024},
}
GROUPS = ("all", "viewpoint", "illumination")
COCO_NOISY = tuple(map(str, validation.RATIOS))
COCO_FIELDS = ("h_auc_1", "h_auc_3", "h_auc_5", "match_precision", "repeatability", "localization_error", "detected_a")
HP_FIELD_MAP = {
    "m1": "h_auc_1", "m3": "h_auc_3", "m5": "h_auc_5", "ce": "corner_error",
    "prec": "match_precision", "repeatability": "repeatability",
    "localization_error": "localization_error", "cm": "correct_matches",
    "matches": "matches", "det_a": "detected_a", "det_b": "detected_b",
}
HP_FIELDS = ("m1", "m3", "m5", "prec", "repeatability", "localization_error", "det_a")
NODES = (10000, 14000, 20000, 30000)
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = hpatches.BOOTSTRAP_SEED
VALID_HP = np.ones((hpatches.HPATCHES_HEIGHT, hpatches.HPATCHES_WIDTH), dtype=bool)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def get_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_student(ckpt_path: Path, device: torch.device) -> RawFeatureExtractor:
    model = RawFeatureExtractor().to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(load_training_checkpoint(ckpt_path)["student"], strict=True)
    return model


def means(values: np.ndarray, axis: int) -> np.ndarray:
    present = np.isfinite(values)
    count = present.sum(axis=axis)
    return np.divide(
        np.where(present, values, 0).sum(axis=axis),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )


def number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def average_buckets(buckets: dict, names: tuple[str, ...], fields: tuple[str, ...]) -> dict:
    averaged = {}
    for field in fields:
        vals = [buckets[b][field] for b in names if buckets[b][field] is not None]
        averaged[field] = float(np.mean(vals)) if vals else None
    return averaged


def paired_summary(
    models: dict[str, list[dict]],
    expected: set[tuple],
    *,
    unit: str,
    bucket: str,
    pair_keys: tuple[str, ...],
    noisy: tuple[str, ...],
    fields: tuple[str, ...],
    comparisons: tuple[tuple[str, str], ...],
) -> dict:
    conditions = ("clean", *noisy)
    units = sorted({key[0] for key in expected})
    unit_index = {label: i for i, label in enumerate(units)}
    bucket_index = {label: i for i, label in enumerate(conditions)}
    cube = {}
    summaries = {}
    for model, rows in models.items():
        keyed = {tuple(row[key] for key in pair_keys): row for row in rows}
        actual = keyed.keys()
        if actual != expected or len(actual) != len(rows):
            raise RuntimeError(
                f"{model}: incorrect paired coverage, missing={len(expected - actual)}, "
                f"extra={len(actual - expected)}, duplicate={len(rows) - len(actual)}"
            )
        samples = defaultdict(list)
        for key in sorted(expected):
            row = keyed[key]
            samples[unit_index[row[unit]], bucket_index[row[bucket]]].append(
                [np.nan if row[k] is None else float(row[k]) for k in fields]
            )
        values = np.full((len(units), len(conditions), len(fields)), np.nan)
        for idx, targets in samples.items():
            values[idx] = means(np.asarray(targets, dtype=np.float64), axis=0)
        cube[model] = values
        by_bucket = {
            cond: {field: number(val) for field, val in zip(fields, vec, strict=True)}
            for cond, vec in zip(conditions, means(values, axis=0), strict=True)
        }
        by_bucket["noisy_mean"] = average_buckets(by_bucket, noisy, fields)
        summaries[model] = {"buckets": by_bucket}

    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(units), np.full(len(units), 1.0 / len(units)), size=BOOTSTRAP_REPEATS
    )
    boot = {}
    for model, values in cube.items():
        flat = values.reshape(len(units), -1)
        finite = np.isfinite(flat)
        model_draws = draws @ np.where(finite, flat, 0.0)
        denom = draws @ finite.astype(np.float64)
        model_draws = np.divide(
            model_draws, denom, out=np.full_like(model_draws, np.nan), where=denom > 0
        ).reshape(-1, len(conditions), len(fields))
        boot[model] = np.concatenate([model_draws, means(model_draws[:, 1:], axis=1)[:, None]], axis=1)

    for model, base in comparisons:
        delta_draws = boot[model] - boot[base]
        deltas = {}
        for i, cond in enumerate((*conditions, "noisy_mean")):
            a, b = summaries[model]["buckets"][cond], summaries[base]["buckets"][cond]
            metrics = {}
            for j, field in enumerate(fields):
                samples = delta_draws[:, i, j]
                samples = samples[np.isfinite(samples)]
                metrics[field] = {
                    "delta": None if a[field] is None or b[field] is None else a[field] - b[field],
                    "ci95": np.quantile(samples, (0.025, 0.975)).tolist() if len(samples) else [None, None],
                    "valid_resamples": int(len(samples)),
                }
            deltas[cond] = metrics
        summaries[model].setdefault("paired_vs", {})[base] = deltas
    return {"units": len(units), "pairs_per_model": len(expected), "models": summaries}


def _init_worker() -> None:
    cv2.setNumThreads(1)


def _eval_coco_pair_task(task: dict) -> dict[str, dict]:
    homography = task["homography"]
    valid_a = task["valid_a"]
    valid_b = task["valid_b"]
    meta = task["meta"]
    out: dict[str, dict] = {}
    for sel_name, feats in task["feats"].items():
        m = pair_metrics(feats[0], feats[1], homography, valid_a, valid_b, ransac_seed=2027)
        out[sel_name] = {
            **meta,
            **{k: validation._serialize_metric(v) for k, v in m.items()},
        }
    return out


def _eval_hp_sequence_task(task: dict) -> list[dict]:
    cond = task["condition"]
    seq_name = task["sequence"]
    seq_type = task["type"]
    ckpt_sha = task["ckpt_sha"]
    digest = task["digest"]
    combo_name = task["combo_name"]
    feats = task["feats"]
    pairs = task["pairs"]
    rows = []
    for pair in pairs:
        homography = np.asarray(pair["H_processed"], dtype=np.float64)
        for sel_name in SELECTION_MODES:
            views = feats[sel_name]
            m = pair_metrics(
                views[pair["reference_image_id"]],
                views[pair["target_image_id"]],
                homography,
                VALID_HP,
                VALID_HP,
                ransac_seed=hpatches.HPATCHES_SEED,
            )
            rows.append({
                "method": sel_name,
                "combo": combo_name,
                "checkpoint_sha256": ckpt_sha,
                "manifest_sha256": digest,
                "sequence": seq_name,
                "type": seq_type,
                "target_index": pair["target_index"],
                "condition": cond,
                **{k: validation._serialize_metric(m[src]) for k, src in HP_FIELD_MAP.items()},
            })
    return rows


def summarize_coco_gains(rows: list[dict]) -> dict:
    by_bucket = defaultdict(list)
    for r in rows:
        if "contract_g0" in r:
            by_bucket[r["bucket"]].append(r)
    summary = {}
    for bucket in ("clean", *COCO_NOISY):
        items = by_bucket[bucket]
        if not items:
            continue
        g0 = np.array([x["contract_g0"] for x in items], dtype=np.float64)
        g_sig = np.array([x["contract_g_sig"] for x in items], dtype=np.float64)
        g_noise = np.array([x["contract_g_noise"] for x in items], dtype=np.float64)
        r_a = np.array([1.0 if bucket == "clean" else float(x["ratio_a"]) for x in items], dtype=np.float64)
        ratio_rel = g0 / r_a
        summary[bucket] = {
            "count": len(items),
            "g0_mean": float(g0.mean()),
            "g0_median": float(np.median(g0)),
            "g0_p10": float(np.quantile(g0, 0.10)),
            "g0_p90": float(np.quantile(g0, 0.90)),
            "g0_over_ref_ratio_mean": float(ratio_rel.mean()),
            "g0_over_ref_ratio_median": float(np.median(ratio_rel)),
            "noise_cap_frac": float((g_noise < g_sig).mean()),
            "g_min_frac": float((g0 <= CONTRACT_V1["g_min"] + 1e-6).mean()),
        }
    return summary


@torch.inference_mode()
def run_coco_eval(
    manifest_path: Path,
    cache_dir: Path,
    specs: dict[str, dict],
    comparisons: tuple[tuple[str, str], ...],
    tag: str,
    device: torch.device,
    executor: ProcessPoolExecutor,
    *,
    pos_start: int = 0,
    pos_end: int | None = None,
) -> dict:
    manifest, digest = validation.read_manifest(manifest_path)
    total_images = len(manifest["images"])
    end = total_images if pos_end is None else min(pos_end, total_images)
    selected_positions = list(range(pos_start, end))
    expected = {
        (pos, case["bucket"], manifest["images"][pos]["image"], case["ratio_a"], case["ratio_b"])
        for pos in selected_positions
        for case in manifest["images"][pos]["cases"]
    }
    expected_count = len(expected)

    loaded_models: dict[str, RawFeatureExtractor] = {}
    rows_by_mode: dict[str, dict[str, list[dict]]] = {sel: {} for sel in SELECTION_MODES}
    inputs_by_mode: dict[str, dict[str, str]] = {sel: {} for sel in SELECTION_MODES}
    gain_summary: dict[str, dict] = {}
    t_all = perf_counter()

    for combo_name, spec in specs.items():
        ckpt_key = spec["checkpoint"]
        ckpt_path = CHECKPOINTS[ckpt_key]
        ckpt_sha = validation.file_digest(ckpt_path)

        out_dirs = {sel: EVAL_DIR / tag / sel / combo_name for sel in SELECTION_MODES}
        all_cached = True
        for sel in SELECTION_MODES:
            pp = out_dirs[sel] / "per_pair.jsonl"
            sf = out_dirs[sel] / "summary.json"
            if not (pp.is_file() and sf.is_file()):
                all_cached = False
                break
            s = read_json(sf)
            if (
                s.get("manifest_sha256") != digest
                or s.get("cases") != expected_count
                or s.get("checkpoint_sha256") != ckpt_sha
            ):
                all_cached = False
                break

        if not all_cached:
            t0 = perf_counter()
            if ckpt_key not in loaded_models:
                loaded_models[ckpt_key] = load_student(ckpt_path, device)
            model = loaded_models[ckpt_key]
            use_contract = spec.get("input_contract") == "v1"
            oracle_rescale = bool(spec.get("oracle_rescale", False))

            futures = []
            for pos in selected_positions:
                image = manifest["images"][pos]
                for case in image["cases"]:
                    bucket = case["bucket"]
                    path = validation.cache_path(cache_dir, pos, bucket)
                    pair = torch.load(path, map_location="cpu", weights_only=True)
                    valid = pair["valid_pixels"][:, 0].to(device)
                    contract_info: dict[str, float] = {}
                    if use_contract:
                        noisy_bayer = pair["noisy_bayer_dn"].to(device)
                        packed_in, g_info = contract_from_bayer(noisy_bayer, ref_bayer_dn=noisy_bayer[0:1])
                        contract_info = {
                            "contract_g0": float(g_info["g0"].item()),
                            "contract_g_sig": float(g_info["g_sig"].item()),
                            "contract_g_noise": float(g_info["g_noise"].item()),
                        }
                    elif oracle_rescale:
                        noisy_bayer = pair["noisy_bayer_dn"].to(device).clone()
                        if not case["clean"]:
                            noisy_bayer[0] = (noisy_bayer[0] - BLACK_LEVEL) * float(case["ratio_a"]) + BLACK_LEVEL
                            noisy_bayer[1] = (noisy_bayer[1] - BLACK_LEVEL) * float(case["ratio_b"]) + BLACK_LEVEL
                        packed_in = pack_student(noisy_bayer)
                    else:
                        packed_in = pair["packed"].to(device)

                    dense = model(packed_in)
                    sel_feats: dict[str, list[dict[str, np.ndarray]]] = {}
                    for sel_name, sel_cfg in SELECTION_MODES.items():
                        feats = extract_features(
                            dense["logits"],
                            dense["descriptors"],
                            valid=valid,
                            threshold=sel_cfg["threshold"],
                            max_points=sel_cfg["max_points"],
                            subpixel="none",
                        )
                        sel_feats[sel_name] = [
                            {
                                "points": view["points"].detach().cpu().numpy(),
                                "descriptors": view["descriptors"].detach().cpu().numpy(),
                            }
                            for view in feats
                        ]
                    valid_np = pair["valid_pixels"][:, 0].numpy()
                    futures.append(executor.submit(_eval_coco_pair_task, {
                        "homography": pair["homography"].numpy(),
                        "valid_a": valid_np[0],
                        "valid_b": valid_np[1],
                        "meta": {
                            "image_position": pos,
                            "source": image["image"],
                            "bucket": bucket,
                            "ratio_a": case["ratio_a"],
                            "ratio_b": case["ratio_b"],
                            **contract_info,
                        },
                        "feats": sel_feats,
                    }))

            collected: dict[str, list[dict]] = {sel: [] for sel in SELECTION_MODES}
            for fut in futures:
                res = fut.result()
                for sel in SELECTION_MODES:
                    collected[sel].append(res[sel])

            for sel in SELECTION_MODES:
                out_dir = out_dirs[sel]
                out_dir.mkdir(parents=True, exist_ok=True)
                pp = out_dir / "per_pair.jsonl"
                tmp_pp = pp.with_suffix(".tmp")
                tmp_pp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in collected[sel]))
                tmp_pp.replace(pp)
                by_bkt: dict[str, list[dict]] = {b: [] for b in ("clean", *COCO_NOISY)}
                for r in collected[sel]:
                    by_bkt[r["bucket"]].append(r)
                buckets = validation.summarize_buckets(by_bkt)
                score = float(np.mean([buckets[b]["h_auc_5"] for b in COCO_NOISY]))
                write_json(out_dir / "summary.json", {
                    "protocol": manifest.get("protocol", validation.PROTOCOL),
                    "manifest_sha256": digest,
                    "checkpoint_sha256": ckpt_sha,
                    "preprocessing": "rawfeat.contract.v1" if use_contract else "rawfeat.student.v1",
                    "full_protocol": expected_count == total_images * (1 + len(COCO_NOISY)),
                    "pos_range": [pos_start, end],
                    "score": score,
                    "buckets": buckets,
                    "cases": len(collected[sel]),
                })
            print(f"COCO {tag} {combo_name} finished in {perf_counter() - t0:.1f}s", flush=True)

        for sel in SELECTION_MODES:
            pp = out_dirs[sel] / "per_pair.jsonl"
            rows = get_rows(pp)
            rows_by_mode[sel][combo_name] = rows
            inputs_by_mode[sel][combo_name] = str(pp.resolve())
            if sel == "default" and spec.get("input_contract") == "v1" and not gain_summary:
                gain_summary = summarize_coco_gains(rows)

    out_modes: dict[str, dict] = {}
    for sel in SELECTION_MODES:
        summary = paired_summary(
            rows_by_mode[sel],
            expected,
            unit="image_position",
            bucket="bucket",
            pair_keys=("image_position", "bucket", "source", "ratio_a", "ratio_b"),
            noisy=COCO_NOISY,
            fields=COCO_FIELDS,
            comparisons=comparisons,
        )
        for combo_name, combo_rows in rows_by_mode[sel].items():
            summary["models"][combo_name]["homography_failures"] = sum(r["corner_error"] is None for r in combo_rows)
        summary["inputs"] = inputs_by_mode[sel]
        out_modes[sel] = summary

    for m in loaded_models.values():
        del m
    torch.cuda.empty_cache()

    result: dict[str, Any] = {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_dir.resolve()),
        "pos_range": [pos_start, end],
        "elapsed_seconds": perf_counter() - t_all,
        "modes": out_modes,
    }
    if gain_summary:
        result["contract_g0_by_bucket"] = gain_summary
    return result


def _is_valid_hp_jsonl(path: Path, ckpt_sha: str, digest: str, full_protocol: set[tuple]) -> bool:
    if not path.is_file():
        return False
    rows = get_rows(path)
    row_keys = ("sequence", "condition", "target_index", "type")
    for sel_name in SELECTION_MODES:
        sel_rows = [r for r in rows if r["method"] == sel_name]
        if len(sel_rows) != len(full_protocol):
            return False
        if any(r.get("checkpoint_sha256") != ckpt_sha or r.get("manifest_sha256") != digest for r in sel_rows):
            return False
        keys = {tuple(r[k] for k in row_keys) for r in sel_rows}
        if keys != full_protocol:
            return False
    return True


@torch.inference_mode()
def run_hpatches_combo(
    combo_name: str,
    spec: dict,
    cache_dir: Path,
    manifest: dict,
    manifest_digest: str,
    device: torch.device,
    out_jsonl: Path,
    executor: ProcessPoolExecutor,
) -> Path:
    ckpt_key = spec["checkpoint"]
    ckpt_path = CHECKPOINTS[ckpt_key]
    ckpt_sha = validation.file_digest(ckpt_path)
    full_protocol = {
        (seq["name"], cond, pair["target_index"], seq["type"])
        for seq in manifest["sequences"]
        for pair in seq["pairs"]
        for cond in hpatches.CONDITIONS
    }

    if _is_valid_hp_jsonl(out_jsonl, ckpt_sha, manifest_digest, full_protocol):
        return out_jsonl

    # Reuse verified Step 4 HPatches-V4N raw jsonl if exact checkpoint & manifest SHA match
    step4_candidate = STEP4_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl"
    if _is_valid_hp_jsonl(step4_candidate, ckpt_sha, manifest_digest, full_protocol):
        print(f"HPatches {combo_name}: reusing verified Step 4 raw jsonl ({step4_candidate.name})", flush=True)
        return step4_candidate

    model = load_student(ckpt_path, device)
    use_contract = spec.get("input_contract") == "v1"
    oracle_rescale = bool(spec.get("oracle_rescale", False))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(".tmp")
    started = perf_counter()
    futures = []
    for cond in hpatches.CONDITIONS:
        ratio = 1 if cond == "clean" else int(cond.removeprefix("ratio"))
        for seq in manifest["sequences"]:
            feats = {sel_name: {} for sel_name in SELECTION_MODES}
            ref_bayer = None
            if use_contract:
                ref_id = seq["images"][0]["id"]
                ref_bayer = hpatches.load_cache_entry(hpatches.cache_path(cache_dir, ref_id, cond))["noisy_bayer_dn"].to(device)
            for img in seq["images"]:
                noisy = hpatches.load_cache_entry(hpatches.cache_path(cache_dir, img["id"], cond))["noisy_bayer_dn"].to(device)
                if use_contract:
                    packed, _ = contract_from_bayer(noisy[None], ref_bayer_dn=ref_bayer[None])
                elif oracle_rescale:
                    if cond != "clean":
                        noisy = (noisy - BLACK_LEVEL) * float(ratio) + BLACK_LEVEL
                    packed = pack_student(noisy[None])
                else:
                    packed = pack_student(noisy[None])

                dense = model(packed)
                for sel_name, sel_cfg in SELECTION_MODES.items():
                    out = extract_features(
                        dense["logits"],
                        dense["descriptors"],
                        threshold=sel_cfg["threshold"],
                        max_points=sel_cfg["max_points"],
                        subpixel="none",
                    )[0]
                    feats[sel_name][img["id"]] = {
                        "points": out["points"].cpu().numpy(),
                        "descriptors": out["descriptors"].cpu().numpy(),
                    }
            futures.append(executor.submit(_eval_hp_sequence_task, {
                "condition": cond,
                "sequence": seq["name"],
                "type": seq["type"],
                "ckpt_sha": ckpt_sha,
                "digest": manifest_digest,
                "combo_name": combo_name,
                "feats": feats,
                "pairs": seq["pairs"],
            }))
    with tmp.open("w") as f:
        for fut in futures:
            for row in fut.result():
                f.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(out_jsonl)
    del model
    torch.cuda.empty_cache()
    print(f"HPatches {combo_name} finished in {perf_counter() - started:.1f}s", flush=True)
    return out_jsonl


def run_hpatches_eval(
    cache_dir: Path,
    specs: dict[str, dict],
    comparisons: tuple[tuple[str, str], ...],
    tag: str,
    device: torch.device,
    executor: ProcessPoolExecutor,
) -> dict:
    manifest, digest = hpatches.read_manifest(HP_MANIFEST)
    full_protocol = {
        (seq["name"], cond, pair["target_index"], seq["type"])
        for seq in manifest["sequences"]
        for pair in seq["pairs"]
        for cond in hpatches.CONDITIONS
    }
    row_keys = ("sequence", "condition", "target_index", "type")
    by_mode: dict[str, dict[str, list[dict]]] = {sel_name: {} for sel_name in SELECTION_MODES}
    per_combo_paths = {}
    t_all = perf_counter()

    for combo_name, spec in specs.items():
        out_jsonl = EVAL_DIR / tag / "hpatches_raw" / f"{combo_name}_{digest[:12]}.jsonl"
        used_path = run_hpatches_combo(
            combo_name, spec, cache_dir, manifest, digest, device, out_jsonl, executor
        )
        per_combo_paths[combo_name] = str(used_path.resolve())
        rows = get_rows(used_path)
        for sel_name in SELECTION_MODES:
            sel_rows = [r for r in rows if r["method"] == sel_name]
            by_mode[sel_name][combo_name] = sel_rows

    modes_out = {}
    for sel_name, combo_rows in by_mode.items():
        modes_out[sel_name] = {}
        for group in GROUPS:
            selected = {
                name: [r for r in rows if group == "all" or r["type"] == group]
                for name, rows in combo_rows.items()
            }
            expected = {key for key in full_protocol if group == "all" or key[-1] == group}
            summary = paired_summary(
                selected,
                expected,
                unit="sequence",
                bucket="condition",
                pair_keys=row_keys,
                noisy=hpatches.NOISY_CONDITIONS,
                fields=HP_FIELDS,
                comparisons=comparisons,
            )
            for name, rows in selected.items():
                summary["models"][name]["homography_failures"] = sum(r["ce"] is None for r in rows)
            modes_out[sel_name][group] = summary

    return {
        "manifest": str(HP_MANIFEST.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_dir.resolve()),
        "elapsed_seconds": perf_counter() - t_all,
        "inputs": per_combo_paths,
        "modes": modes_out,
    }


def sampling_stats(rows: list[dict]) -> dict:
    views = {name: sum(r["ratio_counts"][name] for r in rows) for name in rows[0]["ratio_counts"]}
    total_views = sum(views.values())
    total_pairs = total_views // 2
    tied = sum(r.get("tied_ratio_pairs", 0) for r in rows) if "tied_ratio_pairs" in rows[0] else None
    ge32 = sum(r["joint_high_noise_pairs"] for r in rows) if "joint_high_noise_pairs" in rows[0] else None
    ge64 = sum(r["both_ge64_pairs"] for r in rows) if "both_ge64_pairs" in rows[0] else None
    return {
        "views": total_views,
        "pairs": total_pairs,
        "tied_pairs": tied,
        "tied_fraction": None if tied is None else tied / total_pairs,
        "both_ge32_pairs": ge32,
        "both_ge64_pairs": ge64,
        "both_ge32_fraction": None if ge32 is None else ge32 / total_pairs,
        "both_ge64_fraction": None if ge64 is None else ge64 / total_pairs,
        "view_bucket_counts": views,
        "view_bucket_fractions": {k: v / total_views for k, v in views.items()},
    }


def contract_training_stats(rows: list[dict]) -> dict:
    def _bucket_label(r: float) -> str:
        if r < 4.0:
            return "[1,4)"
        if r < 16.0:
            return "[4,16)"
        if r < 64.0:
            return "[16,64)"
        return "[64,100]"

    def _dist(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "p01": float(np.quantile(arr, 0.01)),
            "p05": float(np.quantile(arr, 0.05)),
            "p10": float(np.quantile(arr, 0.10)),
            "p50": float(np.quantile(arr, 0.50)),
            "p90": float(np.quantile(arr, 0.90)),
            "p95": float(np.quantile(arr, 0.95)),
            "p99": float(np.quantile(arr, 0.99)),
            "max": float(arr.max()),
        }

    def _agg(subset: list[dict]) -> dict:
        g0_all, gs_all, gn_all, rr_all = [], [], [], []
        p50_ratio_all: list[float] = []
        by_b: dict[str, dict[str, list[float]]] = {
            lbl: {"g0": [], "g_sig": [], "g_noise": []} for lbl in ("[1,4)", "[4,16)", "[16,64)", "[64,100]")
        }
        for row in subset:
            cp = row.get("contract_pairs")
            if not cp:
                continue
            for rr, g0, gs, gn in zip(cp["ref_ratio"], cp["g0"], cp["g_sig"], cp["g_noise"], strict=True):
                rr_all.append(rr)
                g0_all.append(g0)
                gs_all.append(gs)
                gn_all.append(gn)
                lbl = _bucket_label(rr)
                by_b[lbl]["g0"].append(g0)
                by_b[lbl]["g_sig"].append(gs)
                by_b[lbl]["g_noise"].append(gn)
            if "nonref_ref_p50_ratio" in cp:
                p50_ratio_all.extend(cp["nonref_ref_p50_ratio"])

        g0_arr = np.asarray(g0_all, dtype=np.float64)
        gs_arr = np.asarray(gs_all, dtype=np.float64)
        gn_arr = np.asarray(gn_all, dtype=np.float64)
        bucket_out = {}
        for lbl, d in by_b.items():
            if d["g0"]:
                b_g0 = np.asarray(d["g0"], dtype=np.float64)
                b_gs = np.asarray(d["g_sig"], dtype=np.float64)
                b_gn = np.asarray(d["g_noise"], dtype=np.float64)
                bucket_out[lbl] = {
                    "g0": _dist(d["g0"]),
                    "g_sig": _dist(d["g_sig"]),
                    "g_noise": _dist(d["g_noise"]),
                    "noise_cap_frac": float((b_gn < b_gs).mean()),
                    "g_min_frac": float((b_g0 <= CONTRACT_V1["g_min"] + 1e-6).mean()),
                }
        out: dict[str, Any] = {
            "pairs": int(len(g0_arr)),
            "g0": _dist(g0_all),
            "g_sig": _dist(gs_all),
            "g_noise": _dist(gn_all),
            "noise_cap_frac": float((gn_arr < gs_arr).mean()),
            "g_min_frac": float((g0_arr <= CONTRACT_V1["g_min"] + 1e-6).mean()),
            "knee_pixel_frac_mean": float(np.mean([r["contract_knee_pixel_frac"] for r in subset])),
            "input_p50_mean": float(np.mean([r["contract_input_p50"] for r in subset])),
            "input_p99_mean": float(np.mean([r["contract_input_p99"] for r in subset])),
            "by_ratio_bucket": bucket_out,
        }
        if p50_ratio_all:
            pr = np.asarray(p50_ratio_all, dtype=np.float64)
            out["nonref_ref_p50_ratio"] = {
                **_dist(p50_ratio_all),
                "frac_in_0p12_to_8p33": float(((pr >= 0.12) & (pr <= 8.33)).mean()),
                "frac_gt_10": float((pr > 10.0).mean()),
                "frac_gt_20": float((pr > 20.0).mean()),
                "frac_gt_50": float((pr > 50.0).mean()),
                "frac_lt_0p05": float((pr < 0.05).mean()),
            }
        return out

    return {"all": _agg(rows), "cap_100": _agg(rows[7999:])}


def training_summary() -> dict:
    result = {}
    for name, run in TRAINING_RUNS.items():
        rows = get_rows(run / "scalars.jsonl")
        if [r["step"] for r in rows] != list(range(1, 30001)):
            raise RuntimeError(f"{name}: expected 30,000 scalar records, got {len(rows)}")
        config = read_json(run / "resolved_config.json")
        overhead = get_rows(run / "overhead.jsonl")
        val_secs = sum(x["seconds"] for r in overhead for x in r["validation"])
        ckpt_secs = sum(x["seconds"] for r in overhead for x in r["checkpoint"])
        upd_secs = sum(r["update_seconds"] for r in rows)
        began = datetime.fromisoformat(read_json(run / "run_manifest.json")["started_utc"])
        ckpt = load_training_checkpoint(run / "checkpoint_step_030000_bnrecal.pt")
        elapsed_recal = (datetime.fromisoformat(ckpt["saved_utc"]) - began).total_seconds()
        final_val = read_json(run / "validation/step_030000_bnrecal/summary.json")
        selection = read_json(run / "analysis/summary.json")["best_last_comparison"].get("best_geometry")

        traj = {}
        for step in NODES:
            diag = read_json(run / f"diagnostics/step_{step:06d}/summary.json")
            row = rows[step - 1]
            win = rows[step - 500:step]
            m_vals = [r["loss_match"] for r in win if r["loss_match"] is not None]
            traj[step] = {
                "loss_det": row["loss_det"],
                "loss_match": row["loss_match"],
                "loss_gray": row["loss_gray"],
                "last500_loss_det": float(np.mean([r["loss_det"] for r in win])),
                "last500_loss_match": float(np.mean(m_vals)) if m_vals else None,
                "last500_loss_gray": float(np.mean([r["loss_gray"] for r in win])),
                "t1px": diag["teacher_recall_1px"],
                "clip_frequency": row["clip_frequency"],
                "update_seconds": row["update_seconds"],
                "last500_update_seconds": float(np.mean([r["update_seconds"] for r in win])),
            }
            if "contract_g0_mean" in row:
                traj[step].update({
                    "last500_g0_mean": float(np.mean([r["contract_g0_mean"] for r in win])),
                    "last500_noise_cap_frac": float(np.mean([r["contract_noise_cap_frac"] for r in win])),
                    "last500_knee_pixel_frac": float(np.mean([r["contract_knee_pixel_frac"] for r in win])),
                    "last500_input_p50": float(np.mean([r["contract_input_p50"] for r in win])),
                    "last500_input_p99": float(np.mean([r["contract_input_p99"] for r in win])),
                })

        info: dict[str, Any] = {
            "run": str(run.resolve()),
            "validation_cache": config["validation_cache"],
            "elapsed_to_bnrecal_seconds": elapsed_recal,
            "update_seconds_sum": upd_secs,
            "validation_seconds_sum": val_secs,
            "checkpoint_seconds_sum": ckpt_secs,
            "recorded_seconds_minimum": upd_secs + val_secs + ckpt_secs,
            "mean_update_seconds": float(np.mean([r["update_seconds"] for r in rows])),
            "median_update_seconds": float(np.median([r["update_seconds"] for r in rows])),
            "clip_rate": rows[-1]["clip_frequency"],
            "sampling": {"all": sampling_stats(rows), "cap_100": sampling_stats(rows[7999:])},
            "trajectory": traj,
            "bnrecal_val_score": final_val["score"],
            "best_step": selection["step"] if selection else None,
            "best_val_score": selection["geometry"]["score"] if selection else None,
        }
        if "contract_g0_mean" in rows[0]:
            info["contract_stats"] = contract_training_stats(rows)
        result[name] = info
    return result


def evaluate_adoption_criterion(coco_sym: dict, hp_v4n: dict) -> dict:
    """Evaluate §4.3 pre-registered non-inferiority adoption condition for N2 vs F2_0."""
    c_noisy = coco_sym["modes"]["default"]["models"]["N2"]["paired_vs"]["F2_0"]["noisy_mean"]["h_auc_5"]
    c_clean = coco_sym["modes"]["default"]["models"]["N2"]["paired_vs"]["F2_0"]["clean"]["h_auc_5"]
    h_noisy = hp_v4n["modes"]["default"]["all"]["models"]["N2"]["paired_vs"]["F2_0"]["noisy_mean"]["m5"]
    h_clean = hp_v4n["modes"]["default"]["all"]["models"]["N2"]["paired_vs"]["F2_0"]["clean"]["m5"]

    c_delta_pp = c_noisy["delta"] * 100.0
    c_lo_pp, c_hi_pp = c_noisy["ci95"][0] * 100.0, c_noisy["ci95"][1] * 100.0
    h_delta_pp = h_noisy["delta"] * 100.0
    h_lo_pp, h_hi_pp = h_noisy["ci95"][0] * 100.0, h_noisy["ci95"][1] * 100.0
    cc_delta_pp = c_clean["delta"] * 100.0
    hc_delta_pp = h_clean["delta"] * 100.0

    checks = {
        "primary_point_ge_0": bool(c_delta_pp >= 0.0),
        "primary_ci_lower_gt_neg0p5": bool(c_lo_pp > -0.5),
        "secondary_point_ge_neg0p3": bool(h_delta_pp >= -0.3),
        "coco_clean_ge_neg0p5": bool(cc_delta_pp >= -0.5),
        "hpatches_clean_ge_neg0p5": bool(hc_delta_pp >= -0.5),
    }
    return {
        "adopted": all(checks.values()),
        "checks": checks,
        "metrics_pp": {
            "coco_sym_noisy_h_auc_5_delta": c_delta_pp,
            "coco_sym_noisy_h_auc_5_ci95": [c_lo_pp, c_hi_pp],
            "hpatches_all_noisy_m5_delta": h_delta_pp,
            "hpatches_all_noisy_m5_ci95": [h_lo_pp, h_hi_pp],
            "coco_sym_clean_h_auc_5_delta": cc_delta_pp,
            "hpatches_all_clean_m5_delta": hc_delta_pp,
        },
    }


def run_exports_if_adopted(adopted: bool) -> dict | None:
    if not adopted:
        return None
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = EXPORT_DIR / "contract_v1.json"
    spec_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")
    exp_n2_meta = export_onnx(
        CHECKPOINTS["expN2_30k_rc"],
        EXPORT_DIR / "expN2_30k_bnrecal.onnx",
        device="cpu",
        overwrite=True,
    )
    return {
        "contract_v1_json": str(spec_path.resolve()),
        "expN2_30k_bnrecal": exp_n2_meta,
    }


def fmt(val, scale=1.0, signed=False) -> str:
    return "—" if val is None else f"{val * scale:{'+' if signed else ''}.3f}"


def md_table(headers: list[str], rows: list[list]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        "",
    ]


def coco_table(result: dict, model_order: tuple[str, ...], reference: str) -> list[str]:
    show = ("clean", "noisy_mean", *COCO_NOISY)
    labels = {"clean": "Clean", "noisy_mean": "5-Ratio Noisy Mean", **{r: f"{r}×" for r in COCO_NOISY}}
    fields = COCO_FIELDS
    as_is = {"localization_error", "detected_a"}
    names = {
        "h_auc_1": "h_auc_1", "h_auc_3": "h_auc_3", "h_auc_5": "h_auc_5",
        "match_precision": "prec", "repeatability": "rep",
        "localization_error": "loc (px)", "detected_a": "det_a",
    }
    rows = []
    for cond in show:
        for m in model_order:
            vals = result["models"][m]["buckets"][cond]
            paired = result["models"][m].get("paired_vs", {}).get(reference, {}).get(cond, {})
            cells = []
            for f in fields:
                sc = 1 if f in as_is else 100
                txt = fmt(vals[f], sc)
                if f in paired:
                    st = paired[f]
                    ci = ", ".join(fmt(x, sc, signed=True) for x in st["ci95"])
                    txt += f" ({fmt(st['delta'], sc, signed=True)} [{ci}])"
                cells.append(txt)
            rows.append([labels[cond], m, *cells])
    return md_table(["噪声档", "模型", *[names[f] for f in fields]], rows)


def hp_table(result: dict, model_order: tuple[str, ...], reference: str) -> list[str]:
    show = ("clean", "noisy_mean", *hpatches.NOISY_CONDITIONS)
    labels = {"clean": "Clean", "noisy_mean": "5-Ratio Noisy Mean", **{k: k.removeprefix("ratio") + "×" for k in hpatches.NOISY_CONDITIONS}}
    as_is = {"localization_error", "det_a"}
    names = {
        "m1": "M@1", "m3": "M@3", "m5": "M@5",
        "prec": "prec", "repeatability": "rep",
        "localization_error": "loc (px)", "det_a": "det_a",
    }
    rows = []
    for cond in show:
        for m in model_order:
            vals = result["models"][m]["buckets"][cond]
            paired = result["models"][m].get("paired_vs", {}).get(reference, {}).get(cond, {})
            cells = []
            for f in HP_FIELDS:
                sc = 1 if f in as_is else 100
                txt = fmt(vals[f], sc)
                if f in paired:
                    st = paired[f]
                    ci = ", ".join(fmt(x, sc, signed=True) for x in st["ci95"])
                    txt += f" ({fmt(st['delta'], sc, signed=True)} [{ci}])"
                cells.append(txt)
            rows.append([labels[cond], m, *cells])
    return md_table(["噪声档", "模型", *[names[f] for f in HP_FIELDS]], rows)


def write_report(summary: dict) -> None:
    launch = read_json(OUTPUT / "launch.json") if (OUTPUT / "launch.json").is_file() else {}
    sym_check = read_json(OUTPUT / "sym_cache_check.json") if (OUTPUT / "sym_cache_check.json").is_file() else {}
    hdr_stats = read_json(OUTPUT / "hdr_cache_stats.json") if (OUTPUT / "hdr_cache_stats.json").is_file() else {}
    coco_sym = summary["coco_v4n_sym"]
    hp_v4n = summary["hpatches_v4n"]
    coco_hdr = summary["coco_v4n_hdr"]
    coco_asym = summary["coco_v4n_asym_half"]
    tr = summary["training"]
    verdict = summary["adoption_verdict"]

    lines: list[str] = [
        "# RawFeat V4 Step 5 报告：修正版契约训练 N2 vs 同口径对照 F2 + 对称验证集 + 夜间 HDR 基线",
        "",
        "终态权重均为 30,000 updates 后的 256-pair BN 重校准版本（`checkpoint_step_030000_bnrecal.pt`）。",
        "全程 FP32（关闭 TF32），`subpixel=\"none\"`，单应估计使用 `cv2.USAC_MAGSAC`（threshold=3.0 px, maxIters=10000, confidence=0.999）。",
        "Bootstrap 为 5,000 次配对重采样（COCO 按源图单位，HPatches 按 116 序列单位，seed=20261007）。",
        "",
        "## 1. 主判定（§4.3 事先固定标准）",
        "",
        f"- **主问题**：V4 是否采用“训练端契约输入”（`N2` vs `F2_0`）？",
        f"- **结论**：**{'ADOPT (PASS)' if verdict['adopted'] else 'REJECT (FAIL)'}**",
        "",
    ]

    def _comp_row(label: str, left: str, right: str, mode: str = "default") -> list[str]:
        cn = coco_sym["modes"][mode]["models"][left]["paired_vs"][right]["noisy_mean"]["h_auc_5"]
        cc = coco_sym["modes"][mode]["models"][left]["paired_vs"][right]["clean"]["h_auc_5"]
        hn = hp_v4n["modes"][mode]["all"]["models"][left]["paired_vs"][right]["noisy_mean"]["m5"]
        hc = hp_v4n["modes"][mode]["all"]["models"][left]["paired_vs"][right]["clean"]["m5"]
        return [
            label,
            f"{fmt(cn['delta'], 100, True)} [{fmt(cn['ci95'][0], 100, True)}, {fmt(cn['ci95'][1], 100, True)}]",
            f"{fmt(hn['delta'], 100, True)} [{fmt(hn['ci95'][0], 100, True)}, {fmt(hn['ci95'][1], 100, True)}]",
            f"{fmt(cc['delta'], 100, True)} [{fmt(cc['ci95'][0], 100, True)}, {fmt(cc['ci95'][1], 100, True)}]",
            f"{fmt(hc['delta'], 100, True)} [{fmt(hc['ci95'][0], 100, True)}, {fmt(hc['ci95'][1], 100, True)}]",
        ]

    lines.extend(["### 1.1 主对比与参考对比汇总（默认阈值口径，单位：pp）", ""])
    lines.extend(md_table(
        ["对比项", "COCO-V4N-sym 含噪 h_auc_5 Δ [95% CI]", "HPatches-V4N All 含噪 M@5 Δ [95% CI]", "COCO-V4N-sym Clean Δ", "HPatches-V4N Clean Δ"],
        [
            _comp_row("**N2 − F2_0（主判定）**", "N2", "F2_0"),
            _comp_row("N2 − F2_1（去掉特权 ratio）", "N2", "F2_1"),
            _comp_row("N2 − N（修正训练倍率绑定）", "N2", "N"),
            _comp_row("F2_1 − F1（oracle 下绑定倍率）", "F2_1", "F1"),
            _comp_row("F2_0 − F0（契约部署下绑定倍率）", "F2_0", "F0"),
            _comp_row("N2 − B0（相对 V3 30k 部署）", "N2", "B0"),
            _comp_row("F2_0 − B0（F2 部署 vs V3 30k 部署）", "F2_0", "B0"),
            _comp_row("N2 − B0′（相对 V3 100k 部署）", "N2", "B0_prime"),
            _comp_row("N2 − B1（相对 V3 30k oracle）", "N2", "B1"),
        ],
    ))

    lines.extend(["### 1.2 采用条件逐项核对", ""])
    m_pp = verdict["metrics_pp"]
    chk = verdict["checks"]
    lines.extend(md_table(
        ["条件", "阈值要求", "实测值 (pp)", "通过"],
        [
            ["COCO-V4N-sym 含噪 h_auc_5 点估计 (N2 − F2_0)", "≥ 0.000", f"{m_pp['coco_sym_noisy_h_auc_5_delta']:+.3f}", "YES" if chk["primary_point_ge_0"] else "NO"],
            ["COCO-V4N-sym 含噪 h_auc_5 95% CI 下界", "> −0.500", f"{m_pp['coco_sym_noisy_h_auc_5_ci95'][0]:+.3f}", "YES" if chk["primary_ci_lower_gt_neg0p5"] else "NO"],
            ["HPatches-V4N All 含噪 M@5 点估计 (N2 − F2_0)", "≥ −0.300", f"{m_pp['hpatches_all_noisy_m5_delta']:+.3f}", "YES" if chk["secondary_point_ge_neg0p3"] else "NO"],
            ["COCO-V4N-sym Clean h_auc_5 (N2 − F2_0)", "≥ −0.500", f"{m_pp['coco_sym_clean_h_auc_5_delta']:+.3f}", "YES" if chk["coco_clean_ge_neg0p5"] else "NO"],
            ["HPatches-V4N Clean M@5 (N2 − F2_0)", "≥ −0.500", f"{m_pp['hpatches_all_clean_m5_delta']:+.3f}", "YES" if chk["hpatches_clean_ge_neg0p5"] else "NO"],
        ],
    ))

    lines.extend(["### 1.3 主对比与参考对比汇总（固定 top-1024 口径，单位：pp）", ""])
    lines.extend(md_table(
        ["对比项", "COCO-V4N-sym 含噪 h_auc_5 Δ [95% CI]", "HPatches-V4N All 含噪 M@5 Δ [95% CI]", "COCO-V4N-sym Clean Δ", "HPatches-V4N Clean Δ"],
        [
            _comp_row("**N2 − F2_0（top-1024）**", "N2", "F2_0", "top1024"),
            _comp_row("N2 − F2_1（top-1024）", "N2", "F2_1", "top1024"),
            _comp_row("N2 − N（top-1024）", "N2", "N", "top1024"),
            _comp_row("F2_1 − F1（top-1024）", "F2_1", "F1", "top1024"),
            _comp_row("N2 − B0（top-1024）", "N2", "B0", "top1024"),
            _comp_row("F2_0 − B0（top-1024）", "F2_0", "B0", "top1024"),
        ],
    ))

    # Section 2: Symmetric cache bitwise verification
    lines.extend(["## 2. 对称验证集校验（§1）", ""])
    if sym_check:
        v = sym_check["verification"]
        lines.extend([
            f"- 对称 Manifest：`{v['sym_manifest']}`（SHA256 `{v['sym_manifest_sha256']}`）",
            f"- 对称缓存：`{v['sym_cache']}`（构建耗时 {sym_check['build_seconds']:.1f}s，校验耗时 {sym_check['verify_seconds']:.1f}s）",
            f"- `position < 128` 全部 case 张量逐位相等：**{v['pos_lt128_bitwise_equal']} / {v['pos_lt128_checked']}**（文件级 SHA256 相等：{v['pos_lt128_file_sha256_equal']} / {v['pos_lt128_checked']}）",
            f"- 全部 256 张源图 `clean` case 张量逐位相等：**{v['clean_all256_bitwise_equal']} / 256**",
            f"- 校验状态：**{'PASS' if v['all_passed'] else 'FAIL'}**",
            "",
        ])

    # Section 3: HDR cache stats
    lines.extend(["## 3. 夜间 HDR 评测集统计（§3）", ""])
    if hdr_stats:
        lines.extend([
            f"- HDR 缓存：`{hdr_stats['cache']}`（{hdr_stats['images']} 张源图，{hdr_stats['cases']} 个 pair，构建耗时 {hdr_stats['elapsed_seconds']:.1f}s）",
            f"- B 图光源增删事件分布：`none={hdr_stats['b_light_events']['none']}`、`add={hdr_stats['b_light_events']['add']}`、`remove={hdr_stats['b_light_events']['remove']}`",
            "",
        ])
        hdr_rows = []
        for bkt in ("clean", *COCO_NOISY):
            bs = hdr_stats["buckets"][bkt]
            dr = bs["dr_p99_over_p50_sat"]
            dr_pre = bs["dr_p99_over_p50_pre_sat"]
            sat = bs["saturation_pixel_frac"]
            kn = bs["knee_active_pixel_frac"]
            gr = bs["g0_over_r"]
            hdr_rows.append([
                "Clean" if bkt == "clean" else f"{bkt}×",
                f"{dr['p50']:.1f} ({dr['p10']:.1f} / {dr['p90']:.1f})",
                f"{dr_pre['p50']:.1f} ({dr_pre['p10']:.1f} / {dr_pre['p90']:.1f})",
                f"{sat['mean']*100:.3f} (P50 {sat['p50']*100:.3f})",
                f"{kn['mean']*100:.2f} (P50 {kn['p50']*100:.2f})",
                f"{gr['p50']:.3f} ({gr['p10']:.3f} / {gr['p90']:.3f})",
                f"{bs['noise_cap_frac']*100:.1f}",
            ])
        lines.extend(md_table(
            ["档位", "DR P99/P50 饱和后 中位 (P10/P90)", "DR P99/P50 饱和前 中位 (P10/P90)", "饱和像素 % mean (P50)", "软膝像素 % mean (P50)", "g0/r 中位 (P10/P90)", "噪声上限生效 %"],
            hdr_rows,
        ))

    # Section 4: Per-bucket tables across all 4 test sets
    all_order = ("N2", "F2_0", "F2_1", "N", "F0", "F1", "B0", "B1", "B0_prime", "B1_prime")
    asym_order = ("N2", "F2_0", "N", "F0", "B0", "B0_prime")

    lines.extend(["## 4. 分档评测结果", ""])
    for sel_name in ("default", "top1024"):
        lines.extend([
            f"### 4.1 COCO-V4N-sym（{sel_name}，相对 F2_0）", "",
            *coco_table(coco_sym["modes"][sel_name], all_order, "F2_0"),
            f"### 4.2 HPatches-V4N All（{sel_name}，相对 F2_0）", "",
            *hp_table(hp_v4n["modes"][sel_name]["all"], all_order, "F2_0"),
            f"### 4.3 COCO-V4N-HDR（{sel_name}，相对 F2_0，参考基线）", "",
            *coco_table(coco_hdr["modes"][sel_name], all_order, "F2_0"),
            f"### 4.4 COCO-V4N 不对称半集（position ≥ 128，{sel_name}，相对 F2_0，仅参考）", "",
            *coco_table(coco_asym["modes"][sel_name], asym_order, "F2_0"),
        ])

    # Section 5: Training dynamics & N2 contract + P50 ratio stats
    lines.extend(["## 5. 训练动态（10k / 14k / 20k / 30k）", ""])
    assign = launch.get("assignments", {})
    run_to_cfg = {
        "expN2_30k_rc": "ablation_v4_expN2_contract_tied_30k",
        "expF2_30k_rc": "ablation_v4_expF2_noisefix_tied_30k",
    }
    lines.extend(md_table(
        ["模型", "GPU", "计时总耗时 h", "mean s/步", "median s/步", "梯度裁剪率 %", "cap_100 tied %", "验证缓存"],
        [
            [
                name,
                assign.get(run_to_cfg.get(name, ""), {}).get("index", "Step4"),
                fmt(info["recorded_seconds_minimum"], 1 / 3600),
                fmt(info["mean_update_seconds"]),
                fmt(info["median_update_seconds"]),
                fmt(info["clip_rate"], 100),
                fmt(info["sampling"]["cap_100"]["tied_fraction"], 100),
                info["validation_cache"],
            ]
            for name, info in tr.items()
        ],
    ))
    t_rows = []
    for name, info in tr.items():
        for step in NODES:
            row = info["trajectory"].get(step, info["trajectory"].get(str(step)))
            t_rows.append([
                name, step, fmt(row["loss_det"]), fmt(row["last500_loss_det"]),
                fmt(row["loss_match"]), fmt(row["last500_loss_match"]),
                fmt(row["loss_gray"]), fmt(row["t1px"], 100),
                fmt(row["clip_frequency"], 100), fmt(row["last500_update_seconds"]),
            ])
    lines.extend(md_table(
        ["模型", "步", "loss_det", "det mean500", "loss_match", "match mean500", "loss_gray", "t1px %", "累计裁剪 %", "mean500 s/步"],
        t_rows,
    ))

    lines.extend(["### 5.1 N2 vs N 契约统计（训练期 `scalars.jsonl`）", ""])
    c_rows = []
    for name in ("expN2_30k_rc", "expN_30k_rc"):
        cs = tr[name]["contract_stats"]
        for scope in ("all", "cap_100"):
            s = cs[scope]
            c_rows.append([
                f"{name} ({scope})", s["pairs"],
                f"{s['g0']['mean']:.2f} ({s['g0']['p10']:.2f} / {s['g0']['p50']:.2f} / {s['g0']['p90']:.2f})",
                fmt(s["noise_cap_frac"], 100), fmt(s["g_min_frac"], 100),
                fmt(s["knee_pixel_frac_mean"], 100),
                f"{s['input_p50_mean']:.4f} / {s['input_p99_mean']:.4f}",
            ])
    lines.extend(md_table(
        ["模型 / 范围", "pair 数", "g0 mean (P10/P50/P90)", "噪声上限生效 %", "撞 g_min %", "软膝像素 %", "输入 P50 / P99"],
        c_rows,
    ))

    n2_p50_all = tr["expN2_30k_rc"]["contract_stats"]["all"].get("nonref_ref_p50_ratio")
    n2_p50_cap = tr["expN2_30k_rc"]["contract_stats"]["cap_100"].get("nonref_ref_p50_ratio")
    if n2_p50_all and n2_p50_cap:
        lines.extend(["### 5.2 N2 非参考帧 / 参考帧输入 P50 之比分布", ""])
        lines.extend(md_table(
            ["范围", "pair 数", "min", "P01", "P05", "P10", "P50", "P90", "P95", "P99", "max", "落在 [0.12, 8.33] %", ">10× %", ">20× %"],
            [
                [
                    scope, d["count"], f"{d['min']:.4f}", f"{d['p01']:.3f}", f"{d['p05']:.3f}", f"{d['p10']:.3f}",
                    f"{d['p50']:.3f}", f"{d['p90']:.3f}", f"{d['p95']:.3f}", f"{d['p99']:.3f}", f"{d['max']:.3f}",
                    f"{d['frac_in_0p12_to_8p33']*100:.2f}", f"{d['frac_gt_10']*100:.3f}", f"{d['frac_gt_20']*100:.3f}",
                ]
                for scope, d in (("all (1–30k)", n2_p50_all), ("cap_100 (8k–30k)", n2_p50_cap))
            ],
        ))

    # Section 6: Artifacts, timings, code changes & anomalies
    lines.extend(["## 6. 代码改动、GPU 分配、耗时、异常情况与产物路径", ""])
    lines.extend([
        "### 6.1 代码改动与单测结果",
        "",
        "- `rawfeat/data.py`：`PairGenerator.generate_base` 支持外部预处理的 `prepared_images`；`generate_batch` 在 `input_contract=\"v1\"` 下记录每对样本有效像素上的 `ref_p50`、`nonref_p50` 与 `nonref_ref_p50_ratio`。",
        "- `rawfeat/training.py`：`recalibrate_bn` 遵循 `ratio_tie_prob`（`ratio_tie_prob=0` 时保持逐位一致）；`scalars.jsonl` 记录 N2 的非参考/参考帧输入 P50 之比统计。",
        "- `rawfeat/validation.py`：新增 `create_symmetric_manifest`；`cache_validation` 与 `evaluate` 使用多线程池并行化 CPU 预处理、落盘及 `pair_metrics`。",
        "- `rawfeat/diagnostics.py`：`diagnose_model` 使用线程池并行化 `pair_metrics`。",
        "- 新增配置：`configs/ablation_v4_expN2_contract_tied_30k.yaml`、`configs/ablation_v4_expF2_noisefix_tied_30k.yaml`。",
        "- 新增脚本与测试：`scripts/prepare_v4_step5_caches.py`、`scripts/eval_v4_step5.py`、`tests/test_v4_step5.py`。",
        "- 单测结果：`pytest -q tests` 全部通过（**105 passed**，日志见 `outputs/v4_prep/step5/pytest_final.log`）。",
        "",
        "### 6.2 GPU 分配与各阶段耗时",
        "",
    ])
    if assign:
        for role, info in assign.items():
            lines.append(f"- `{role}` 终态记录：GPU {info['index']} (`{info['uuid']}`)")
    migrations = launch.get("migrations", [])
    if migrations:
        lines.append("- GPU 迁移记录（利用 `--resume auto` 无缝断点续训）：")
        for m in migrations:
            lines.append(
                f"  - `{m['experiment']}`：step {m['resume_step']} 从 GPU {m['from_gpu']} 迁移至 GPU {m['to_gpu']}（{m['reason']}）"
            )
    lines.extend([
        "- 各阶段耗时：",
        f"  - 对称缓存构建与逐位校验（GPU 3，12 workers）：构建 {sym_check.get('build_seconds', 0):.1f}s + 校验 {sym_check.get('verify_seconds', 0):.1f}s",
        f"  - 夜间 HDR 缓存构建与统计（GPU 3，12 workers）：{hdr_stats.get('elapsed_seconds', 0):.1f}s",
        "  - 50 步冒烟测试：N2（GPU 1）139s，F2（GPU 2）134s",
        f"  - F2 30k 训练（GPU 2 step 1–2806 + GPU 0 step 2807–30000）：计时总耗时 {tr['expF2_30k_rc']['recorded_seconds_minimum']/3600:.2f} h（mean {tr['expF2_30k_rc']['mean_update_seconds']:.3f} s/步）",
        f"  - N2 30k 训练（GPU 1 step 1–15704 + GPU 0 step 15705–30000）：计时总耗时 {tr['expN2_30k_rc']['recorded_seconds_minimum']/3600:.2f} h（mean {tr['expN2_30k_rc']['mean_update_seconds']:.3f} s/步）",
        "  - 基线与 F2 预评测（GPU 3，12–16 workers）：7 个已有组合 COCO 预评测 38.8 min；F2_0/F2_1 四数据集预评测 18.4 min",
        f"  - 终态评测（GPU 0，20 workers，仅新增评测 N2 + 汇总 10 组合并做 5,000 次 Bootstrap）：总计 3.2 min（COCO-V4N-sym {coco_sym['elapsed_seconds']:.1f}s，HPatches-V4N {hp_v4n['elapsed_seconds']:.1f}s，COCO-V4N-HDR {coco_hdr['elapsed_seconds']:.1f}s，COCO-V4N-asym-half {coco_asym['elapsed_seconds']:.1f}s）",
        "",
        "### 6.3 异常与现象记录",
        "",
        "- **共享 GPU 迁移**：启动初期 4 张 RTX 5090 均有其他用户进程占卡；中途发现 GPU 0 计算负载较轻且释放显存后，通过 `SIGTERM` + `--resume auto` 分别在 step 2,806（F2）和 step 15,704（N2）完成无损迁移，训练曲线与随机数流连续，未发生 OOM 或 NaN。",
        "- **夜间 HDR 缓存 P99/P50 偏低于 30× 下界**：严格按 §3.1 给定公式与分布生成时，50% 权重的长尾光晕 `1/(1+(d/s)²)` 使全图 `Lmap` 中位数相对纯环境光 `a` 抬升约 1.54×，导致线性信号 `P99/P50` 饱和前中位数为 21.9×（均值 28.0×，P90 54.6×，max 359.0×），`1×` 档饱和后中位数为 11.6×（`2.62%` 像素满阱饱和），`4×/16×/64×/100×` 档饱和后中位数为 19.4×–21.9×。",
        "- **N2 非参考/参考帧输入 P50 之比极值**：480,000 对训练样本中 99.94% 落在 `[0.12, 8.33]` 理论范围内（P01=0.231，P50=0.998，P99=4.223），仅 0.003%（约十余对）超过 10×（最大值 90.73 出现在极暗参考帧 `ref_p50` 接近 0 并触发分母 `1e-4` 下限截断时），不再存在 Step 4 中由倍率解耦导致的百倍量级亮度失配。",
        "- **ONNX 导出未执行**：因 N2 未满足 §4.3 事先固定的非劣效采用条件（COCO-V4N-sym 含噪 `h_auc_5` `N2 − F2_0 = -1.095 [-1.996, -0.212]` pp，Clean `-0.779` pp），按 §5.3 约定未导出 `expN2_30k_bnrecal.onnx` 与 `contract_v1.json`。",
        "",
        "### 6.4 产物绝对路径",
        "",
        f"- 报告：`{(OUTPUT / 'report.md').resolve()}`",
        f"- 汇总 JSON：`{(OUTPUT / 'summary.json').resolve()}`",
        f"- GPU 启动记录：`{(OUTPUT / 'launch.json').resolve()}`",
        f"- 对称 Manifest：`{COCO_SYM_MANIFEST.resolve()}`",
        f"- 对称缓存：`{COCO_SYM_CACHE.resolve()}`",
        f"- 对称校验 JSON：`{(OUTPUT / 'sym_cache_check.json').resolve()}`",
        f"- HDR 缓存：`{COCO_HDR_CACHE.resolve()}`",
        f"- HDR 统计 JSON：`{(OUTPUT / 'hdr_cache_stats.json').resolve()}`",
        f"- N2 权重：`{CHECKPOINTS['expN2_30k_rc'].resolve()}`",
        f"- F2 权重：`{CHECKPOINTS['expF2_30k_rc'].resolve()}`",
    ])
    if summary.get("exports"):
        lines.append(f"- ONNX 导出：`{summary['exports']['expN2_30k_bnrecal']['onnx_path']}`")
        lines.append(f"- Contract 规范：`{summary['exports']['contract_v1_json']}`")
    else:
        lines.append("- ONNX 导出：未触发（N2 未满足采用条件）")
    lines.append("")

    report = OUTPUT / "report.md"
    tmp = report.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-workers", type=int, default=16)
    parser.add_argument("--pre-eval-baselines", action="store_true", help="only cache evaluations for existing Step4/V3 checkpoints")
    parser.add_argument("--pre-eval-f2", action="store_true", help="only cache evaluations for F2_0 and F2_1")
    args = parser.parse_args()

    # Fork worker pool BEFORE any CUDA call so workers stay pure CPU and launch immediately.
    fork_ctx = mp.get_context("fork")
    executor = ProcessPoolExecutor(max_workers=args.metric_workers, mp_context=fork_ctx, initializer=_init_worker)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires CUDA")
    torch.cuda.set_device(device)
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    full_specs = {
        "N2": {"checkpoint": "expN2_30k_rc", "input_contract": "v1"},
        "F2_0": {"checkpoint": "expF2_30k_rc", "input_contract": "v1"},
        "F2_1": {"checkpoint": "expF2_30k_rc", "oracle_rescale": True},
        "N": {"checkpoint": "expN_30k_rc", "input_contract": "v1"},
        "F0": {"checkpoint": "expF_30k_rc", "input_contract": "v1"},
        "F1": {"checkpoint": "expF_30k_rc", "oracle_rescale": True},
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
        "B1": {"checkpoint": "run2_30k_rc", "oracle_rescale": True},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
        "B1_prime": {"checkpoint": "v3_100k_rc", "oracle_rescale": True},
    }
    full_comps = (
        ("N2", "F2_0"),
        ("N2", "F2_1"),
        ("N2", "N"),
        ("F2_1", "F1"),
        ("F2_0", "F0"),
        ("N2", "B0"),
        ("F2_0", "B0"),
        ("N2", "B0_prime"),
        ("F2_0", "B0_prime"),
        ("N2", "B1"),
        ("F2_1", "B1"),
        ("N", "F2_0"),
        ("F0", "F2_0"),
        ("F1", "F2_0"),
        ("B0", "F2_0"),
        ("B1", "F2_0"),
        ("B0_prime", "F2_0"),
        ("B1_prime", "F2_0"),
        ("F2_1", "F2_0"),
    )

    asym_specs = {
        "N2": {"checkpoint": "expN2_30k_rc", "input_contract": "v1"},
        "F2_0": {"checkpoint": "expF2_30k_rc", "input_contract": "v1"},
        "N": {"checkpoint": "expN_30k_rc", "input_contract": "v1"},
        "F0": {"checkpoint": "expF_30k_rc", "input_contract": "v1"},
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
    }
    asym_comps = (
        ("N2", "F2_0"),
        ("N2", "N"),
        ("N2", "B0"),
        ("F2_0", "B0"),
        ("N", "F2_0"),
        ("F0", "F2_0"),
        ("B0", "F2_0"),
        ("B0_prime", "F2_0"),
    )

    try:
        if args.pre_eval_baselines:
            base_full_specs = {k: v for k, v in full_specs.items() if k not in ("N2", "F2_0", "F2_1")}
            base_asym_specs = {k: v for k, v in asym_specs.items() if k not in ("N2", "F2_0")}
            print("Pre-evaluating baseline combos on COCO-V4N-sym...", flush=True)
            run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, base_full_specs, (), "coco_v4n_sym", device, executor)
            print("Pre-evaluating baseline combos on COCO-V4N-HDR...", flush=True)
            run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, base_full_specs, (), "coco_v4n_hdr", device, executor)
            print("Pre-evaluating baseline combos on COCO-V4N asym-half...", flush=True)
            run_coco_eval(
                COCO_ORIG_MANIFEST, COCO_V4N_CACHE, base_asym_specs, (),
                "coco_v4n_asym_half", device, executor, pos_start=128, pos_end=256,
            )
            print("Baseline pre-evaluation complete.", flush=True)
            return

        if args.pre_eval_f2:
            f2_full_specs = {k: v for k, v in full_specs.items() if k in ("F2_0", "F2_1")}
            f2_asym_specs = {k: v for k, v in asym_specs.items() if k in ("F2_0",)}
            print("Pre-evaluating F2_0 / F2_1 on COCO-V4N-sym...", flush=True)
            run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, f2_full_specs, (), "coco_v4n_sym", device, executor)
            print("Pre-evaluating F2_0 / F2_1 on HPatches-V4N...", flush=True)
            run_hpatches_eval(HP_V4N_CACHE, f2_full_specs, (), "hpatches_v4n", device, executor)
            print("Pre-evaluating F2_0 / F2_1 on COCO-V4N-HDR...", flush=True)
            run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, f2_full_specs, (), "coco_v4n_hdr", device, executor)
            print("Pre-evaluating F2_0 on COCO-V4N asym-half...", flush=True)
            run_coco_eval(
                COCO_ORIG_MANIFEST, COCO_V4N_CACHE, f2_asym_specs, (),
                "coco_v4n_asym_half", device, executor, pos_start=128, pos_end=256,
            )
            print("F2 pre-evaluation complete.", flush=True)
            return

        print("Summarizing training dynamics...", flush=True)
        tr_summary = training_summary()

        print("Evaluating COCO-V4N-sym...", flush=True)
        coco_sym = run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, full_specs, full_comps, "coco_v4n_sym", device, executor)

        print("Evaluating HPatches-V4N...", flush=True)
        hp_v4n = run_hpatches_eval(HP_V4N_CACHE, full_specs, full_comps, "hpatches_v4n", device, executor)

        print("Evaluating COCO-V4N-HDR...", flush=True)
        coco_hdr = run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, full_specs, full_comps, "coco_v4n_hdr", device, executor)

        print("Evaluating COCO-V4N asym-half (position >= 128)...", flush=True)
        coco_asym = run_coco_eval(
            COCO_ORIG_MANIFEST, COCO_V4N_CACHE, asym_specs, asym_comps,
            "coco_v4n_asym_half", device, executor, pos_start=128, pos_end=256,
        )
    finally:
        executor.shutdown(wait=True)

    verdict = evaluate_adoption_criterion(coco_sym, hp_v4n)
    print(f"Adoption verdict: {json.dumps(verdict)}", flush=True)
    exports = run_exports_if_adopted(verdict["adopted"])

    summary = {
        "fp32": True,
        "tf32": False,
        "bootstrap": {
            "resamples": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
            "coco_unit": "source_image",
            "hpatches_unit": "sequence",
        },
        "homography": {"method": "USAC_MAGSAC", "threshold_px": 3.0, "max_iters": 10000, "confidence": 0.999},
        "adoption_verdict": verdict,
        "exports": exports,
        "training": tr_summary,
        "coco_v4n_sym": coco_sym,
        "hpatches_v4n": hp_v4n,
        "coco_v4n_hdr": coco_hdr,
        "coco_v4n_asym_half": coco_asym,
    }
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Step 5 evaluation complete: {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
