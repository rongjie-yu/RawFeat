"""Evaluate Step 4 experiments (Exp C, Exp N, Exp F), export ONNX, and build report.md / summary.json."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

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
OUTPUT = PREP / "step4"
EVAL_DIR = OUTPUT / "eval"
EXPORT_DIR = OUTPUT / "exports"

COCO_MANIFEST = Path("manifests/coco_val2017_seed2027.json")
COCO_V3_CACHE = ROOT / "validation_cache_v3"
COCO_V4N_CACHE = ROOT / "validation_cache_v4n"
HP_MANIFEST = Path("manifests/hpatches_synthetic_raw_v1.json")
HP_V2_CACHE = ROOT / "hpatches_synthetic_raw_v2/cache_full"
HP_V4N_CACHE = ROOT / "hpatches_synthetic_raw_v4n/cache_full"

CHECKPOINTS = {
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k/checkpoint_step_030000_bnrecal.pt",
    "v3_100k_rc": Path("weights/v3/checkpoint_step_100000_bnrecal.pt"),
    "expC_30k_rc": ROOT / "ablation_v4_expC_corr_30k/checkpoint_step_030000_bnrecal.pt",
    "expN_30k_rc": ROOT / "ablation_v4_expN_contract_30k/checkpoint_step_030000_bnrecal.pt",
    "expF_30k_rc": ROOT / "ablation_v4_expF_noisefix_30k/checkpoint_step_030000_bnrecal.pt",
}
TRAINING_RUNS = {
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k",
    "expC_30k_rc": ROOT / "ablation_v4_expC_corr_30k",
    "expN_30k_rc": ROOT / "ablation_v4_expN_contract_30k",
    "expF_30k_rc": ROOT / "ablation_v4_expF_noisefix_30k",
}

SELECTION_MODES = {
    "default": {"threshold": 0.005, "max_points": 1024},
    "top1024": {"threshold": -float("inf"), "max_points": 1024},
}
GROUPS = ("all", "viewpoint", "illumination")
COCO_NOISY = tuple(map(str, validation.RATIOS))
COCO_FIELDS = ("h_auc_1", "h_auc_3", "h_auc_5", "localization_error", "repeatability", "match_precision", "detected_a")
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


def run_coco_eval(
    cache_dir: Path,
    specs: dict[str, dict],
    comparisons: tuple[tuple[str, str], ...],
    tag: str,
    device: torch.device,
) -> dict:
    manifest, digest = validation.read_manifest(COCO_MANIFEST)
    expected = {
        (pos, case["bucket"], img["image"], case["ratio_a"], case["ratio_b"])
        for pos, img in enumerate(manifest["images"])
        for case in img["cases"]
    }
    if len(expected) != 1536:
        raise RuntimeError("COCO requires 1,536 pairs")

    loaded_models: dict[str, RawFeatureExtractor] = {}
    out_modes: dict[str, dict] = {}
    gain_summary: dict[str, dict] = {}

    for sel_name, sel_cfg in SELECTION_MODES.items():
        rows_by_combo: dict[str, list[dict]] = {}
        inputs_map: dict[str, str] = {}
        for combo_name, spec in specs.items():
            out_dir = EVAL_DIR / tag / sel_name / combo_name
            per_pair = out_dir / "per_pair.jsonl"
            summary_file = out_dir / "summary.json"
            done = False
            if per_pair.is_file() and summary_file.is_file():
                s = read_json(summary_file)
                if s.get("manifest_sha256") == digest and s.get("full_protocol") and s.get("cases") == 1536:
                    done = True
            if not done:
                ckpt_key = spec["checkpoint"]
                if ckpt_key not in loaded_models:
                    loaded_models[ckpt_key] = load_student(CHECKPOINTS[ckpt_key], device)
                validation.evaluate(
                    COCO_MANIFEST,
                    cache_dir,
                    out_dir,
                    model=loaded_models[ckpt_key],
                    save_predictions=False,
                    input_contract=spec.get("input_contract", "none"),
                    oracle_rescale=spec.get("oracle_rescale", False),
                    threshold=sel_cfg["threshold"],
                    max_points=sel_cfg["max_points"],
                )
            rows = get_rows(per_pair)
            rows_by_combo[combo_name] = rows
            inputs_map[combo_name] = str(per_pair.resolve())
            if sel_name == "default" and spec.get("input_contract") == "v1" and not gain_summary:
                gain_summary = summarize_coco_gains(rows)

        summary = paired_summary(
            rows_by_combo,
            expected,
            unit="image_position",
            bucket="bucket",
            pair_keys=("image_position", "bucket", "source", "ratio_a", "ratio_b"),
            noisy=COCO_NOISY,
            fields=COCO_FIELDS,
            comparisons=comparisons,
        )
        for combo_name, combo_rows in rows_by_combo.items():
            summary["models"][combo_name]["homography_failures"] = sum(r["corner_error"] is None for r in combo_rows)
        summary["inputs"] = inputs_map
        out_modes[sel_name] = summary

    for m in loaded_models.values():
        del m
    torch.cuda.empty_cache()
    result = {
        "manifest": str(COCO_MANIFEST.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_dir.resolve()),
        "modes": out_modes,
    }
    if gain_summary:
        result["contract_g0_by_bucket"] = gain_summary
    return result


def summarize_coco_gains(rows: list[dict]) -> dict:
    by_bucket = defaultdict(list)
    for r in rows:
        if "contract_g0" in r:
            by_bucket[r["bucket"]].append(r)
    summary = {}
    for bucket in ("clean", *COCO_NOISY):
        items = by_bucket[bucket]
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


def _init_hp_worker() -> None:
    cv2.setNumThreads(1)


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
) -> dict | None:
    ckpt_key = spec["checkpoint"]
    ckpt_path = CHECKPOINTS[ckpt_key]
    ckpt_sha = validation.file_digest(ckpt_path)
    full_protocol = {
        (seq["name"], cond, pair["target_index"], seq["type"])
        for seq in manifest["sequences"]
        for pair in seq["pairs"]
        for cond in hpatches.CONDITIONS
    }
    row_keys = ("sequence", "condition", "target_index", "type")

    if out_jsonl.is_file():
        rows = get_rows(out_jsonl)
        ok = True
        for sel_name in SELECTION_MODES:
            sel_rows = [r for r in rows if r["method"] == sel_name]
            keys = {tuple(r[k] for k in row_keys) for r in sel_rows}
            if keys != full_protocol or len(sel_rows) != len(full_protocol):
                ok = False
                break
        if ok:
            return None

    model = load_student(ckpt_path, device)
    use_contract = spec.get("input_contract") == "v1"
    oracle_rescale = bool(spec.get("oracle_rescale", False))
    gain_records: dict[str, list[dict]] = defaultdict(list)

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
                    packed, g_info = contract_from_bayer(noisy[None], ref_bayer_dn=ref_bayer[None])
                    if img["index"] == 1:
                        gain_records[cond].append({
                            "g0": float(g_info["g0"].item()),
                            "g_sig": float(g_info["g_sig"].item()),
                            "g_noise": float(g_info["g_noise"].item()),
                            "ratio": float(ratio),
                        })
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
    if not gain_records:
        return None
    summary = {}
    for cond in hpatches.CONDITIONS:
        recs = gain_records[cond]
        g0 = np.array([r["g0"] for r in recs], dtype=np.float64)
        gs = np.array([r["g_sig"] for r in recs], dtype=np.float64)
        gn = np.array([r["g_noise"] for r in recs], dtype=np.float64)
        rr = np.array([r["ratio"] for r in recs], dtype=np.float64)
        summary[cond] = {
            "count": len(recs),
            "g0_mean": float(g0.mean()),
            "g0_median": float(np.median(g0)),
            "g0_p10": float(np.quantile(g0, 0.10)),
            "g0_p90": float(np.quantile(g0, 0.90)),
            "g0_over_ratio_mean": float((g0 / rr).mean()),
            "g0_over_ratio_median": float(np.median(g0 / rr)),
            "noise_cap_frac": float((gn < gs).mean()),
            "g_min_frac": float((g0 <= CONTRACT_V1["g_min"] + 1e-6).mean()),
        }
    return summary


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
    gain_summary = None
    per_combo_paths = {}

    for combo_name, spec in specs.items():
        out_jsonl = EVAL_DIR / tag / "hpatches_raw" / f"{combo_name}_{digest[:12]}.jsonl"
        gs = run_hpatches_combo(
            combo_name, spec, cache_dir, manifest, digest, device, out_jsonl, executor
        )
        if gs is not None and gain_summary is None:
            gain_summary = gs
        per_combo_paths[combo_name] = str(out_jsonl.resolve())
        rows = get_rows(out_jsonl)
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

    result = {
        "manifest": str(HP_MANIFEST.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_dir.resolve()),
        "inputs": per_combo_paths,
        "modes": modes_out,
    }
    if gain_summary is not None:
        result["contract_g0_by_condition"] = gain_summary
    return result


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

    def _agg(subset: list[dict]) -> dict:
        g0_all, gs_all, gn_all, rr_all = [], [], [], []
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

        def _dist(vals: list[float]) -> dict:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "count": int(len(arr)),
                "mean": float(arr.mean()),
                "min": float(arr.min()),
                "p10": float(np.quantile(arr, 0.10)),
                "p50": float(np.quantile(arr, 0.50)),
                "p90": float(np.quantile(arr, 0.90)),
                "max": float(arr.max()),
            }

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
        return {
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

    return {"all": _agg(rows), "cap_100": _agg(rows[7999:])}


def training_summary() -> dict:
    result = {}
    for name, run in TRAINING_RUNS.items():
        rows = get_rows(run / "scalars.jsonl")
        if [r["step"] for r in rows] != list(range(1, 30001)):
            raise RuntimeError(f"{name}: expected 30,000 scalar records")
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

        info = {
            "run": str(run.resolve()),
            "validation_cache": config["validation_cache"],
            "train_log": str((run.parent / f"{run.name}_train.log").resolve()),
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


def run_exports() -> dict:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = EXPORT_DIR / "contract_v1.json"
    spec_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")
    exp_n_meta = export_onnx(
        CHECKPOINTS["expN_30k_rc"],
        EXPORT_DIR / "expN_30k_bnrecal.onnx",
        device="cpu",
        overwrite=True,
    )
    run2_meta = export_onnx(
        CHECKPOINTS["run2_30k_rc"],
        EXPORT_DIR / "run2_30k_bnrecal.onnx",
        device="cpu",
        overwrite=True,
    )
    return {
        "contract_v1_json": str(spec_path.resolve()),
        "expN_30k_bnrecal": exp_n_meta,
        "run2_30k_bnrecal": run2_meta,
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
    fields = ("h_auc_1", "h_auc_3", "h_auc_5", "localization_error", "repeatability", "match_precision", "detected_a")
    as_is = {"localization_error", "detected_a"}
    names = {"localization_error": "loc (px)", "detected_a": "det_a"}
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
    return md_table(["噪声档", "模型", *[names.get(f, f) for f in fields]], rows)


def hp_table(result: dict, model_order: tuple[str, ...], reference: str) -> list[str]:
    show = ("clean", "noisy_mean", *hpatches.NOISY_CONDITIONS)
    labels = {"clean": "Clean", "noisy_mean": "5-Ratio Noisy Mean", **{k: k.removeprefix("ratio") + "×" for k in hpatches.NOISY_CONDITIONS}}
    as_is = {"localization_error", "det_a"}
    names = {"m1": "M@1", "m3": "M@3", "m5": "M@5", "localization_error": "loc (px)", "det_a": "det_a"}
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
    return md_table(["噪声档", "模型", *[names.get(f, f) for f in HP_FIELDS]], rows)


def verdict_line(label: str, coco_stat: dict, hp_stat: dict, clean_coco: dict, clean_hp: dict, check_pass: bool = True) -> str:
    c_lo, c_hi = coco_stat["ci95"]
    h_lo, h_hi = hp_stat["ci95"]
    cc_d = clean_coco["delta"] * 100
    ch_d = clean_hp["delta"] * 100
    msg = (
        f"- **{label}**: COCO Noisy `h_auc_5` {fmt(coco_stat['delta'], 100, signed=True)} "
        f"[{fmt(c_lo, 100, signed=True)}, {fmt(c_hi, 100, signed=True)}] pp; "
        f"HPatches All Noisy M@5 {fmt(hp_stat['delta'], 100, signed=True)} "
        f"[{fmt(h_lo, 100, signed=True)}, {fmt(h_hi, 100, signed=True)}] pp; "
        f"Clean Δ: COCO {fmt(clean_coco['delta'], 100, signed=True)} pp, HPatches {fmt(clean_hp['delta'], 100, signed=True)} pp."
    )
    if check_pass:
        passed = (
            coco_stat["delta"] * 100 >= 0.8
            and c_lo > 0
            and hp_stat["delta"] > 0
            and cc_d >= -0.5
            and ch_d >= -0.5
        )
        msg += f" 判定：**{'PASS' if passed else 'FAIL'}**。"
    return msg


def write_report(summary: dict) -> None:
    launch = read_json(OUTPUT / "launch.json") if (OUTPUT / "launch.json").is_file() else {}
    v3_coco = summary["coco_v3"]
    v3_hp = summary["hpatches_v2"]
    v4n_coco = summary["coco_v4n"]
    v4n_hp = summary["hpatches_v4n"]
    tr = summary["training"]

    lines = [
        "# RawFeat V4 Step 4 单变量消融报告（Exp C / Exp N / Exp F）",
        "",
        "终态权重均为 30,000 updates 后的 256-pair BN 重校准版本（`checkpoint_step_030000_bnrecal.pt`）。",
        "全程 FP32（关闭 TF32），单应估计使用 `cv2.USAC_MAGSAC`（threshold=3.0 px, maxIters=10000, confidence=0.999, seed=2027）。",
        "Bootstrap 为 5,000 次配对重采样（COCO 按源图 256 单位，HPatches 按序列 116 单位，seed=20261007）。",
        "",
        "## 1. 核心判定摘要（默认阈值口径）",
        "",
        verdict_line(
            "Exp C vs Run-2 (COCO-V3 / HPatches-V2)",
            v3_coco["modes"]["default"]["models"]["expC_30k_rc"]["paired_vs"]["run2_30k_rc"]["noisy_mean"]["h_auc_5"],
            v3_hp["modes"]["default"]["all"]["models"]["expC_30k_rc"]["paired_vs"]["run2_30k_rc"]["noisy_mean"]["m5"],
            v3_coco["modes"]["default"]["models"]["expC_30k_rc"]["paired_vs"]["run2_30k_rc"]["clean"]["h_auc_5"],
            v3_hp["modes"]["default"]["all"]["models"]["expC_30k_rc"]["paired_vs"]["run2_30k_rc"]["clean"]["m5"],
        ),
        verdict_line(
            "Exp N (N) vs Run-2 部署口径 (B0) (COCO-V4N / HPatches-V4N)",
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["B0"]["noisy_mean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["B0"]["noisy_mean"]["m5"],
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["B0"]["clean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["B0"]["clean"]["m5"],
        ),
        verdict_line(
            "Exp F Oracle (F1) vs Run-2 Oracle (B1) (修正噪声训练效果)",
            v4n_coco["modes"]["default"]["models"]["F1"]["paired_vs"]["B1"]["noisy_mean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["F1"]["paired_vs"]["B1"]["noisy_mean"]["m5"],
            v4n_coco["modes"]["default"]["models"]["F1"]["paired_vs"]["B1"]["clean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["F1"]["paired_vs"]["B1"]["clean"]["m5"],
            check_pass=False,
        ),
        verdict_line(
            "Exp N (N) vs Exp F 部署口径 (F0) (相同修正噪声下的契约训练效果)",
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["F0"]["noisy_mean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["F0"]["noisy_mean"]["m5"],
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["F0"]["clean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["F0"]["clean"]["m5"],
            check_pass=False,
        ),
        verdict_line(
            "Exp N (N) vs Exp F Oracle (F1) (去掉特权 ratio 的差距)",
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["F1"]["noisy_mean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["F1"]["noisy_mean"]["m5"],
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["F1"]["clean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["F1"]["clean"]["m5"],
            check_pass=False,
        ),
        verdict_line(
            "Exp N (N) vs Run-2 Oracle (B1) (相对旧模型特权上界的差距)",
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["B1"]["noisy_mean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["B1"]["noisy_mean"]["m5"],
            v4n_coco["modes"]["default"]["models"]["N"]["paired_vs"]["B1"]["clean"]["h_auc_5"],
            v4n_hp["modes"]["default"]["all"]["models"]["N"]["paired_vs"]["B1"]["clean"]["m5"],
            check_pass=False,
        ),
        "",
        "## 2. Exp C：联合倍率采样（V3 旧缓存口径）",
        "",
        "### 2.1 采样统计实测 vs 理论预期（cap_100 = steps 8,001–30,000）",
        "",
    ]
    c_all = tr["expC_30k_rc"]["sampling"]["all"]
    c_100 = tr["expC_30k_rc"]["sampling"]["cap_100"]
    f_100 = tr["expF_30k_rc"]["sampling"]["cap_100"]
    lines.extend(md_table(
        ["模型 / 范围", "pair 数", "tied %", "双图 ≥32× %", "双图 ≥64× %", "[1,4) %", "[4,16) %", "[16,64) %", "[64,100] %"],
        [
            ["run2/expF cap_100 (独立)", f_100["pairs"], fmt(f_100["tied_fraction"], 100), fmt(f_100["both_ge32_fraction"], 100),
             fmt(f_100["both_ge64_fraction"], 100), *[fmt(v, 100) for v in f_100["view_bucket_fractions"].values()]],
            ["expC all", c_all["pairs"], fmt(c_all["tied_fraction"], 100), fmt(c_all["both_ge32_fraction"], 100),
             fmt(c_all["both_ge64_fraction"], 100), *[fmt(v, 100) for v in c_all["view_bucket_fractions"].values()]],
            ["expC cap_100", c_100["pairs"], fmt(c_100["tied_fraction"], 100), fmt(c_100["both_ge32_fraction"], 100),
             fmt(c_100["both_ge64_fraction"], 100), *[fmt(v, 100) for v in c_100["view_bucket_fractions"].values()]],
            ["理论值 (cap_100)", "—", "50.000", "15.433", "5.315", "30.103", "30.103", "30.103", "9.691"],
        ],
    ))
    for sel_name in ("default", "top1024"):
        lines.extend([f"### 2.2 COCO-V3（{sel_name}，相对 run2_30k_rc）", ""])
        lines.extend(coco_table(v3_coco["modes"][sel_name], ("run2_30k_rc", "v3_100k_rc", "expC_30k_rc", "expF_30k_rc"), "run2_30k_rc"))
        lines.extend([f"### 2.3 HPatches-V2 All（{sel_name}，相对 run2_30k_rc）", ""])
        lines.extend(hp_table(v3_hp["modes"][sel_name]["all"], ("run2_30k_rc", "v3_100k_rc", "expC_30k_rc", "expF_30k_rc"), "run2_30k_rc"))

    lines.extend([
        "## 3. Exp N & Exp F：V4N 暗 Raw 口径评测",
        "",
        "组合说明：`N` = expN+Contract V1，`B0` = run2+Contract V1，`B0_prime` = v3_100k+Contract V1，`F0` = expF+Contract V1；"
        "`B1` = run2+Oracle(×r)，`B1_prime` = v3_100k+Oracle(×r)，`F1` = expF+Oracle(×r)。",
        "",
        "### 3.1 Exp N 契约统计（训练期 `scalars.jsonl` 30k 全程 & cap_100）",
        "",
    ])
    nc = tr["expN_30k_rc"]["contract_stats"]
    n_rows = []
    for scope in ("all", "cap_100"):
        s = nc[scope]
        n_rows.append([
            scope, s["pairs"], f"{s['g0']['mean']:.2f} ({s['g0']['p10']:.2f} / {s['g0']['p50']:.2f} / {s['g0']['p90']:.2f})",
            f"{s['g_sig']['mean']:.2f} ({s['g_sig']['p50']:.2f})",
            f"{s['g_noise']['mean']:.2f} ({s['g_noise']['p50']:.2f})",
            fmt(s["noise_cap_frac"], 100), fmt(s["g_min_frac"], 100),
            fmt(s["knee_pixel_frac_mean"], 100), f"{s['input_p50_mean']:.4f} / {s['input_p99_mean']:.4f}",
        ])
    for lbl, b in nc["cap_100"]["by_ratio_bucket"].items():
        n_rows.append([
            f"cap_100 {lbl}", b["g0"]["count"],
            f"{b['g0']['mean']:.2f} ({b['g0']['p10']:.2f} / {b['g0']['p50']:.2f} / {b['g0']['p90']:.2f})",
            f"{b['g_sig']['mean']:.2f} ({b['g_sig']['p50']:.2f})",
            f"{b['g_noise']['mean']:.2f} ({b['g_noise']['p50']:.2f})",
            fmt(b["noise_cap_frac"], 100), fmt(b["g_min_frac"], 100), "—", "—",
        ])
    lines.extend(md_table(
        ["范围 / 倍率桶", "pair 数", "g0 mean (P10/P50/P90)", "g_sig mean (P50)", "g_noise mean (P50)",
         "噪声上限生效 %", "撞 g_min %", "软膝像素 %", "输入 P50 / P99"],
        n_rows,
    ))

    if "contract_g0_by_bucket" in v4n_coco:
        lines.extend(["### 3.2 评测集上 g0 与真实倍率 r 的关系", ""])
        g_rows = []
        for bkt, gv in v4n_coco["contract_g0_by_bucket"].items():
            g_rows.append([
                "COCO-V4N", bkt, gv["count"], f"{gv['g0_mean']:.2f}", f"{gv['g0_median']:.2f}",
                f"{gv['g0_over_ref_ratio_mean']:.3f}", f"{gv['g0_over_ref_ratio_median']:.3f}",
                fmt(gv["noise_cap_frac"], 100), fmt(gv["g_min_frac"], 100),
            ])
        for cond, gv in v4n_hp["contract_g0_by_condition"].items():
            g_rows.append([
                "HPatches-V4N", cond, gv["count"], f"{gv['g0_mean']:.2f}", f"{gv['g0_median']:.2f}",
                f"{gv['g0_over_ratio_mean']:.3f}", f"{gv['g0_over_ratio_median']:.3f}",
                fmt(gv["noise_cap_frac"], 100), fmt(gv["g_min_frac"], 100),
            ])
        lines.extend(md_table(
            ["数据集", "档位", "样本数", "g0 mean", "g0 median", "g0/r mean", "g0/r median", "噪声上限生效 %", "撞 g_min %"],
            g_rows,
        ))

    v4n_order = ("B0", "B0_prime", "F0", "N", "B1", "B1_prime", "F1")
    for sel_name in ("default", "top1024"):
        lines.extend([
            f"### 3.3 COCO-V4N（{sel_name}，相对 B0）", "",
            *coco_table(v4n_coco["modes"][sel_name], v4n_order, "B0"),
            f"### 3.4 COCO-V4N（{sel_name}，N vs F0 / N vs F1 / F1 vs B1 关键对比）", "",
            f"#### 相对 F0（部署算子下：N vs F0）", "",
            *coco_table(v4n_coco["modes"][sel_name], ("F0", "N"), "F0"),
            f"#### 相对 B1（修正噪声 vs 旧模型 Oracle：F1 vs B1，以及 N vs B1）", "",
            *coco_table(v4n_coco["modes"][sel_name], ("B1", "F1", "N"), "B1"),
            f"#### 相对 F1（去掉特权 ratio 的差距：N vs F1）", "",
            *coco_table(v4n_coco["modes"][sel_name], ("F1", "N"), "F1"),
            f"### 3.5 HPatches-V4N All（{sel_name}，相对 B0）", "",
            *hp_table(v4n_hp["modes"][sel_name]["all"], v4n_order, "B0"),
            f"### 3.6 HPatches-V4N All（{sel_name}，N vs F0 / F1 vs B1 / N vs F1）", "",
            "#### 相对 F0", "",
            *hp_table(v4n_hp["modes"][sel_name]["all"], ("F0", "N"), "F0"),
            "#### 相对 B1", "",
            *hp_table(v4n_hp["modes"][sel_name]["all"], ("B1", "F1", "N"), "B1"),
            "#### 相对 F1", "",
            *hp_table(v4n_hp["modes"][sel_name]["all"], ("F1", "N"), "F1"),
        ])

    lines.extend(["## 4. 训练动态（10k / 14k / 20k / 30k）", ""])
    gpu_map = launch.get("experiments", {})
    run_to_cfg = {
        "expC_30k_rc": "ablation_v4_expC_corr_30k",
        "expN_30k_rc": "ablation_v4_expN_contract_30k",
        "expF_30k_rc": "ablation_v4_expF_noisefix_30k",
    }
    lines.extend(md_table(
        ["模型", "GPU", "计时总耗时 h", "mean s/步", "median s/步", "梯度裁剪率 %", "验证缓存"],
        [
            [
                name,
                gpu_map.get(run_to_cfg.get(name, ""), {}).get("index", "—"),
                fmt(info["recorded_seconds_minimum"], 1 / 3600),
                fmt(info["mean_update_seconds"]),
                fmt(info["median_update_seconds"]),
                fmt(info["clip_rate"], 100),
                info["validation_cache"],
            ]
            for name, info in tr.items()
        ],
    ))
    t_rows = []
    for name, info in tr.items():
        for step in NODES:
            row = info["trajectory"][step]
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

    lines.extend([
        "## 5. Gray 辅助头目标说明与 ONNX 导出产物",
        "",
        "- **Exp N Gray 辅助头实现**：在 `rawfeat/data.py` 中，将无噪声连续传感器 RGB（`(sensor - B) / ((W - B) * r)`）按 `(R, G, G, B)` 通道扩展至全分辨率 4 通道后，与学生输入使用完全相同的 `g0`（来自参考帧）与 `CANON_WB_G_NORM` 送入 `apply_contract`（含亮度耦合软膝），再按原 `clean_gray` 权重 `(0.299, 0.587, 0.114)` 转为全分辨率单通道灰度目标。",
        "- **阈值依赖说明**：训练损失 `gray_loss_v3` 不依赖绝对亮度硬阈值（仅含平滑分母 `epsilon_weight=0.01` 与 Charbonnier `epsilon_charb=1e-3`）；但诊断模块 `diagnostics.gray_metrics` 中边缘指标使用 `|∇target| >= 0.02` 的绝对阈值，在高倍率噪声上限压低 `g0` 时有效边缘像素会减少。",
        "- **验证对比项说明**：Exp N 与 Exp F 训练期间的 `validation_cache_v4n` 验证均关闭了 `baseline_summary`（设为 `null`），因为 `outputs/baseline_v3/summary.json` 是在旧噪声缓存 `validation_cache_v3` 上测得，不与暗 Raw 口径兼容。",
        "",
        "### 产物路径",
        "",
        f"- 汇总 JSON：`{(OUTPUT / 'summary.json').resolve()}`",
        f"- 黄金测试向量：`{(OUTPUT / 'contract_golden.npz').resolve()}`",
        f"- 契约说明：`{summary['exports']['contract_v1_json']}`",
        f"- Exp N 融合 ONNX：`{summary['exports']['expN_30k_bnrecal']['onnx_path']}`",
        f"- Run-2 融合 ONNX：`{summary['exports']['run2_30k_bnrecal']['onnx_path']}`",
        f"- GPU 启动记录：`{(OUTPUT / 'launch.json').resolve()}`",
        "",
    ])
    report = OUTPUT / "report.md"
    tmp = report.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-workers", type=int, default=16)
    args = parser.parse_args()
    # Fork worker pool BEFORE any CUDA call so workers stay pure CPU and launch immediately.
    fork_ctx = mp.get_context("fork")
    executor = ProcessPoolExecutor(max_workers=args.metric_workers, mp_context=fork_ctx, initializer=_init_hp_worker)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires CUDA")
    torch.cuda.set_device(device)
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    v3_specs = {
        "run2_30k_rc": {"checkpoint": "run2_30k_rc"},
        "v3_100k_rc": {"checkpoint": "v3_100k_rc"},
        "expC_30k_rc": {"checkpoint": "expC_30k_rc"},
        "expF_30k_rc": {"checkpoint": "expF_30k_rc"},
    }
    v3_comps = (
        ("expC_30k_rc", "run2_30k_rc"),
        ("expC_30k_rc", "v3_100k_rc"),
        ("expF_30k_rc", "run2_30k_rc"),
        ("expF_30k_rc", "v3_100k_rc"),
    )

    v4n_specs = {
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
        "F0": {"checkpoint": "expF_30k_rc", "input_contract": "v1"},
        "N": {"checkpoint": "expN_30k_rc", "input_contract": "v1"},
        "B1": {"checkpoint": "run2_30k_rc", "oracle_rescale": True},
        "B1_prime": {"checkpoint": "v3_100k_rc", "oracle_rescale": True},
        "F1": {"checkpoint": "expF_30k_rc", "oracle_rescale": True},
    }
    v4n_comps = (
        ("N", "B0"),
        ("N", "B0_prime"),
        ("N", "F0"),
        ("N", "B1"),
        ("N", "F1"),
        ("F1", "B1"),
        ("F0", "B0"),
        ("B0_prime", "B0"),
        ("B1", "B0"),
    )

    print("Running training dynamics summary...", flush=True)
    tr_summary = training_summary()
    print("Exporting ONNX models...", flush=True)
    exports = run_exports()
    print("Evaluating COCO-V3...", flush=True)
    coco_v3 = run_coco_eval(COCO_V3_CACHE, v3_specs, v3_comps, "coco_v3", device)
    print("Evaluating COCO-V4N...", flush=True)
    coco_v4n = run_coco_eval(COCO_V4N_CACHE, v4n_specs, v4n_comps, "coco_v4n", device)
    try:
        print("Evaluating HPatches-V2...", flush=True)
        hp_v2 = run_hpatches_eval(HP_V2_CACHE, v3_specs, v3_comps, "hpatches_v2", device, executor)
        print("Evaluating HPatches-V4N...", flush=True)
        hp_v4n = run_hpatches_eval(HP_V4N_CACHE, v4n_specs, v4n_comps, "hpatches_v4n", device, executor)
    finally:
        executor.shutdown(wait=True)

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
        "training": tr_summary,
        "exports": exports,
        "coco_v3": coco_v3,
        "hpatches_v2": hp_v2,
        "coco_v4n": coco_v4n,
        "hpatches_v4n": hp_v4n,
    }
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Step 4 evaluation complete: {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
