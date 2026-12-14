"""Evaluate Step 6 experiments (Exp H, Exp W, Exp M vs F2 & V3 baselines), benchmark Exp M latency, export ONNX if adopted, and build report.md / summary.json."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch

from rawfeat import hpatches, validation
from rawfeat.checkpoint import load_training_checkpoint, write_json
from rawfeat.contract import CONTRACT_V1, contract_from_bayer, contract_v1_json_spec
from rawfeat.export import assert_deployment_structure, infer_s2_skip_mode
from rawfeat.features import extract_features
from rawfeat.metrics import pair_metrics
from rawfeat.model import RawFeatureExtractor
from rawfeat.onnx_export import export_onnx
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import BLACK_LEVEL, WB_ANCHOR, pack_student


ROOT = Path("outputs")
PREP = ROOT / "v4_prep"
STEP5_DIR = PREP / "step5"
OUTPUT = PREP / "step6"
EVAL_DIR = OUTPUT / "eval"
EXPORT_DIR = OUTPUT / "exports"

COCO_SYM_MANIFEST = Path("manifests/coco_val2017_seed2027_sym.json")
COCO_SYM_CACHE = ROOT / "validation_cache_v4n_sym"
COCO_HDR_CACHE = ROOT / "validation_cache_v4n_hdr"
COCO_HIGHWB_CACHE = ROOT / "validation_cache_v4n_highwb"
HP_MANIFEST = Path("manifests/hpatches_synthetic_raw_v1.json")
HP_V4N_CACHE = ROOT / "hpatches_synthetic_raw_v4n/cache_full"

CHECKPOINTS = {
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k/checkpoint_step_030000_bnrecal.pt",
    "v3_100k_rc": Path("weights/v3/checkpoint_step_100000_bnrecal.pt"),
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k/checkpoint_step_030000_bnrecal.pt",
    "expH_30k_rc": ROOT / "ablation_v4_expH_hdr_knee_30k/checkpoint_step_030000_bnrecal.pt",
    "expW_30k_rc": ROOT / "ablation_v4_expW_wb_30k/checkpoint_step_030000_bnrecal.pt",
    "expM_30k_rc": ROOT / "ablation_v4_expM_s2skip_30k/checkpoint_step_030000_bnrecal.pt",
}
TRAINING_RUNS = {
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k",
    "expH_30k_rc": ROOT / "ablation_v4_expH_hdr_knee_30k",
    "expW_30k_rc": ROOT / "ablation_v4_expW_wb_30k",
    "expM_30k_rc": ROOT / "ablation_v4_expM_s2skip_30k",
}
REF_N2_RUN = ROOT / "ablation_v4_expN2_contract_tied_30k"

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
    stored = load_training_checkpoint(ckpt_path)
    s2_skip_mode = infer_s2_skip_mode(stored)
    model = RawFeatureExtractor(s2_skip_mode=s2_skip_mode).to(device=device, dtype=torch.float32).eval()
    model.load_state_dict(stored["student"], strict=True)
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
        if model not in boot or base not in boot:
            continue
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


def _valid_coco_cached(out_dirs: dict[str, Path], digest: str, expected_count: int, ckpt_sha: str) -> bool:
    for sel in SELECTION_MODES:
        pp = out_dirs[sel] / "per_pair.jsonl"
        sf = out_dirs[sel] / "summary.json"
        if not (pp.is_file() and sf.is_file()):
            return False
        s = read_json(sf)
        if (
            s.get("manifest_sha256") != digest
            or s.get("cases") != expected_count
            or s.get("checkpoint_sha256") != ckpt_sha
        ):
            return False
    return True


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
    allow_step5_reuse: bool = True,
) -> dict:
    manifest, digest = validation.read_manifest(manifest_path)
    total_images = len(manifest["images"])
    selected_positions = list(range(total_images))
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
        step5_dirs = {sel: STEP5_DIR / "eval" / tag / sel / combo_name for sel in SELECTION_MODES}

        use_dirs = out_dirs
        if _valid_coco_cached(out_dirs, digest, expected_count, ckpt_sha):
            pass
        elif allow_step5_reuse and _valid_coco_cached(step5_dirs, digest, expected_count, ckpt_sha):
            use_dirs = step5_dirs
            print(f"COCO {tag} {combo_name}: reusing verified Step 5 outputs", flush=True)
        else:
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
                    wb_g_norm = pair.get("white_balance_g_norm")
                    contract_info: dict[str, float] = {}
                    if use_contract:
                        noisy_bayer = pair["noisy_bayer_dn"].to(device)
                        if wb_g_norm is not None:
                            packed_in, g_info = contract_from_bayer(
                                noisy_bayer, ref_bayer_dn=noisy_bayer[0:1], white_balance=wb_g_norm
                            )
                        else:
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
                        if wb_g_norm is not None:
                            wb_oracle = tuple(WB_ANCHOR * float(x) for x in wb_g_norm)
                            packed_in = pack_student(noisy_bayer, white_balance=wb_oracle)
                        else:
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
                    "score": score,
                    "buckets": buckets,
                    "cases": len(collected[sel]),
                })
            print(f"COCO {tag} {combo_name} finished in {perf_counter() - t0:.1f}s", flush=True)

        for sel in SELECTION_MODES:
            pp = use_dirs[sel] / "per_pair.jsonl"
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

    for prev_dir in (STEP5_DIR, PREP / "step4"):
        cand = prev_dir / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl"
        if _is_valid_hp_jsonl(cand, ckpt_sha, manifest_digest, full_protocol):
            print(f"HPatches {combo_name}: reusing verified raw jsonl ({cand})", flush=True)
            return cand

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


def _stage1_bn_running_var_stats(ckpt_path: Path) -> dict[str, Any]:
    stored = load_training_checkpoint(ckpt_path)
    sd = stored["student"]
    vals = []
    per_layer = {}
    for k, v in sd.items():
        if k.startswith("stage1.") and k.endswith(".running_var"):
            arr = v.detach().cpu().float().numpy()
            vals.append(arr)
            per_layer[k] = {
                "median": float(np.median(arr)),
                "mean": float(np.mean(arr)),
                "max": float(np.max(arr)),
            }
    all_vals = np.concatenate(vals) if vals else np.array([], dtype=np.float32)
    return {
        "median": float(np.median(all_vals)) if len(all_vals) else None,
        "mean": float(np.mean(all_vals)) if len(all_vals) else None,
        "p90": float(np.quantile(all_vals, 0.90)) if len(all_vals) else None,
        "max": float(np.max(all_vals)) if len(all_vals) else None,
        "per_layer": per_layer,
    }


def _expM_skip_gamma_stats(ckpt_path: Path) -> dict[str, Any]:
    stored = load_training_checkpoint(ckpt_path)
    sd = stored["student"]
    out = {}
    for name in ("detector_skip", "descriptor_skip"):
        key = f"{name}.1.weight"
        if key in sd:
            w = sd[key].detach().cpu().float().numpy()
            ab = np.abs(w)
            out[name] = {
                "abs_mean": float(ab.mean()),
                "abs_median": float(np.median(ab)),
                "abs_p90": float(np.quantile(ab, 0.90)),
                "abs_max": float(ab.max()),
                "signed_mean": float(w.mean()),
                "min": float(w.min()),
                "max": float(w.max()),
            }
    return out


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
        ckpt_recal_path = run / "checkpoint_step_030000_bnrecal.pt"
        ckpt_raw_path = run / "checkpoint_step_030000.pt"
        ckpt = load_training_checkpoint(ckpt_recal_path)
        elapsed_recal = (datetime.fromisoformat(ckpt["saved_utc"]) - began).total_seconds()
        final_val = read_json(run / "validation/step_030000_bnrecal/summary.json")
        selection = read_json(run / "analysis/summary.json")["best_last_comparison"].get("best_geometry")

        traj = {}
        for step in NODES:
            diag = read_json(run / f"diagnostics/step_{step:06d}/summary.json")
            row = rows[step - 1]
            win = rows[step - 500:step]
            m_vals = [r["loss_match"] for r in win if r["loss_match"] is not None]
            entry: dict[str, Any] = {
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
            for custom_key in (
                "hdr_pair_frac", "hdr_sat_pixel_frac", "soft_knee_pixel_frac",
                "wb_randomized_frac", "wb_red_mean", "wb_blue_mean", "wb_blue_p90",
                "det_skip_gamma_abs_mean", "desc_skip_gamma_abs_mean",
            ):
                if custom_key in row:
                    entry[f"last500_{custom_key}"] = float(np.mean([r[custom_key] for r in win]))
                    entry[custom_key] = row[custom_key]
            traj[step] = entry

        probe_30k_path = run / "probes" / "step_030000.json"
        probe_30k = read_json(probe_30k_path) if probe_30k_path.is_file() else None
        probe_summary = None
        if probe_30k is not None:
            probe_summary = {
                "global_norm": probe_30k["global_norm"],
                "gradient_sum_relative_l2": probe_30k["gradient_sum_relative_l2"],
                "groups": {
                    g: probe_30k["groups"][g]
                    for g in ("s1", "s2", "s3", "detector", "descriptor", "detector_skip", "descriptor_skip", "gray")
                    if g in probe_30k["groups"]
                },
            }

        custom_run_stats: dict[str, Any] = {}
        if "hdr_pair_frac" in rows[0]:
            custom_run_stats["hdr_pair_frac_mean"] = float(np.mean([r["hdr_pair_frac"] for r in rows]))
            custom_run_stats["hdr_sat_pixel_frac_mean"] = float(np.mean([r["hdr_sat_pixel_frac"] for r in rows]))
            custom_run_stats["soft_knee_pixel_frac_mean"] = float(np.mean([r["soft_knee_pixel_frac"] for r in rows]))
        if "wb_randomized_frac" in rows[0]:
            custom_run_stats["wb_randomized_frac_mean"] = float(np.mean([r["wb_randomized_frac"] for r in rows]))
            custom_run_stats["wb_blue_mean"] = float(np.mean([r["wb_blue_mean"] for r in rows]))
            custom_run_stats["wb_blue_p90_mean"] = float(np.mean([r["wb_blue_p90"] for r in rows]))
        if config.get("s2_skip_mode", "none") == "dual":
            custom_run_stats["skip_gamma_final_bnrecal"] = _expM_skip_gamma_stats(ckpt_recal_path)

        result[name] = {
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
            "max_memory_mib": max(r["max_memory_bytes"] for r in rows) / (1024 * 1024),
            "trajectory": traj,
            "bnrecal_val_score": final_val["score"],
            "best_step": selection["step"] if selection else None,
            "best_val_score": selection["geometry"]["score"] if selection else None,
            "stage1_bn_running_var_pre_recal": _stage1_bn_running_var_stats(ckpt_raw_path) if ckpt_raw_path.is_file() else None,
            "stage1_bn_running_var_bnrecal": _stage1_bn_running_var_stats(ckpt_recal_path),
            "probe_30k": probe_summary,
            "custom_stats": custom_run_stats,
        }

    # Add N2 Stage-1 BN reference if available
    if (REF_N2_RUN / "checkpoint_step_030000_bnrecal.pt").is_file():
        result["ref_expN2_stage1_bn"] = {
            "pre_recal": _stage1_bn_running_var_stats(REF_N2_RUN / "checkpoint_step_030000.pt")
            if (REF_N2_RUN / "checkpoint_step_030000.pt").is_file()
            else None,
            "bnrecal": _stage1_bn_running_var_stats(REF_N2_RUN / "checkpoint_step_030000_bnrecal.pt"),
            "probe_30k_s2_gray": (
                read_json(REF_N2_RUN / "probes/step_030000.json")["groups"]["s2"]["weighted_gradient_norms"]["gray"]
                if (REF_N2_RUN / "probes/step_030000.json").is_file()
                else None
            ),
        }
    return result


@torch.inference_mode()
def benchmark_expM_vs_f2(device: torch.device, *, warmup: int = 20, repeats: int = 200) -> dict[str, Any]:
    """Measure fused deploy_copy() params, MACs, ONNX graph stats, and CUDA Event latency (§3.2 item 4)."""
    from thop import profile
    import onnxruntime as ort

    shapes = {
        "480x640_bayer": (1, 4, 240, 320),
        "1104x1600_blackfly": (1, 4, 552, 800),
    }
    models_out: dict[str, Any] = {}

    for label, ckpt_key in (("F2", "expF2_30k_rc"), ("ExpM", "expM_30k_rc")):
        ckpt_path = CHECKPOINTS[ckpt_key]
        raw_model = load_student(ckpt_path, device)
        deployed = raw_model.deploy_copy().to(device=device, dtype=torch.float32).eval()
        structure = assert_deployment_structure(deployed)
        exact_params = sum(p.numel() for p in deployed.parameters())

        # Verify fusion numerical error on random 1x4x240x320 input
        torch.manual_seed(2027)
        test_in = torch.randn(1, 4, 240, 320, device=device, dtype=torch.float32)
        out_raw = raw_model(test_in)
        out_dep = deployed(test_in)
        fusion_max_abs = {
            k: float((out_raw[k] - out_dep[k]).abs().max().item())
            for k in ("logits", "descriptors")
        }
        del raw_model
        torch.cuda.empty_cache()

        by_shape: dict[str, Any] = {}
        for shape_name, shape in shapes.items():
            x = torch.randn(*shape, device=device, dtype=torch.float32)
            # thop profile on a deepcopy so it never leaves hook buffers on deployed
            import copy
            prof_model = copy.deepcopy(deployed).eval()
            macs, thop_params = profile(prof_model, inputs=(x,), verbose=False)
            del prof_model

            for _ in range(warmup):
                deployed(x)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            timings: list[float] = []
            stream = torch.cuda.current_stream(device)
            for _ in range(repeats):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record(stream)
                deployed(x)
                e_ev.record(stream)
                e_ev.synchronize()
                timings.append(float(s_ev.elapsed_time(e_ev)))
            arr = np.asarray(timings, dtype=np.float64)
            by_shape[shape_name] = {
                "input_shape": list(shape),
                "macs": int(macs),
                "gmacs": float(macs) / 1e9,
                "thop_params": int(thop_params),
                "warmup": warmup,
                "repeats": repeats,
                "median_ms": float(np.median(arr)),
                "mean_ms": float(arr.mean()),
                "p10_ms": float(np.percentile(arr, 10)),
                "p90_ms": float(np.percentile(arr, 90)),
                "std_ms": float(arr.std(ddof=1)),
                "peak_allocated_mib": float(torch.cuda.max_memory_allocated(device)) / (1024 * 1024),
            }

        # ONNX verification in a temporary directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_onnx = Path(tmpdir) / f"{label}.onnx"
            onnx_meta = export_onnx(ckpt_path, tmp_onnx, input_height=240, input_width=320, device="cpu", overwrite=True)
            onnx_size_bytes = tmp_onnx.stat().st_size
            sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
            ort_checks = {}
            for shape_name, shape in shapes.items():
                torch.manual_seed(2027)
                x_cpu = torch.randn(*shape, dtype=torch.float32)
                exp_out = deployed(x_cpu.to(device))
                act_out = sess.run(["logits", "descriptors"], {"packed": x_cpu.numpy()})
                ort_checks[shape_name] = {
                    "logits_max_abs": float(np.max(np.abs(act_out[0] - exp_out["logits"].cpu().numpy()))),
                    "descriptors_max_abs": float(np.max(np.abs(act_out[1] - exp_out["descriptors"].cpu().numpy()))),
                }

        models_out[label] = {
            "checkpoint": str(ckpt_path.resolve()),
            "structure": structure,
            "parameters": int(exact_params),
            "fusion_max_abs": fusion_max_abs,
            "shapes": by_shape,
            "onnx": {
                "size_bytes": int(onnx_size_bytes),
                "node_count": int(onnx_meta["validation"]["graph"]["node_count"]),
                "ort_checks": ort_checks,
            },
        }
        del deployed
        torch.cuda.empty_cache()

    deltas: dict[str, Any] = {
        "parameters_delta": models_out["ExpM"]["parameters"] - models_out["F2"]["parameters"],
        "parameters_delta_pct": 100.0 * (models_out["ExpM"]["parameters"] - models_out["F2"]["parameters"]) / models_out["F2"]["parameters"],
        "shapes": {},
    }
    for shape_name in shapes:
        f2_s = models_out["F2"]["shapes"][shape_name]
        em_s = models_out["ExpM"]["shapes"][shape_name]
        deltas["shapes"][shape_name] = {
            "macs_delta": em_s["macs"] - f2_s["macs"],
            "macs_delta_pct": 100.0 * (em_s["macs"] - f2_s["macs"]) / f2_s["macs"],
            "median_ms_delta": em_s["median_ms"] - f2_s["median_ms"],
            "median_ms_delta_pct": 100.0 * (em_s["median_ms"] - f2_s["median_ms"]) / f2_s["median_ms"],
            "mean_ms_delta": em_s["mean_ms"] - f2_s["mean_ms"],
            "mean_ms_delta_pct": 100.0 * (em_s["mean_ms"] - f2_s["mean_ms"]) / f2_s["mean_ms"],
        }
    return {
        "device": torch.cuda.get_device_name(device),
        "fp32": True,
        "tf32": False,
        "models": models_out,
        "expM_minus_F2": deltas,
    }


def _pp_entry(paired_block: dict, cond: str, field: str) -> dict[str, Any]:
    st = paired_block[cond][field]
    return {
        "delta_pp": None if st["delta"] is None else st["delta"] * 100.0,
        "ci95_pp": [None if x is None else x * 100.0 for x in st["ci95"]],
    }


def evaluate_adoption_verdicts(coco_sym: dict, hp_v4n: dict, coco_hdr: dict, coco_highwb: dict) -> dict[str, Any]:
    """Evaluate §3.2 pre-registered V4-100k adoption rules (default threshold mode, vs F2_0)."""
    def _get(ds: dict, model: str, is_hp: bool = False) -> dict:
        if is_hp:
            return ds["modes"]["default"]["all"]["models"][model]["paired_vs"]["F2_0"]
        return ds["modes"]["default"]["models"][model]["paired_vs"]["F2_0"]

    # 1. Exp H
    h_hdr = _pp_entry(_get(coco_hdr, "H_0"), "noisy_mean", "h_auc_5")
    h_sym_n = _pp_entry(_get(coco_sym, "H_0"), "noisy_mean", "h_auc_5")
    h_sym_c = _pp_entry(_get(coco_sym, "H_0"), "clean", "h_auc_5")
    h_hp_n = _pp_entry(_get(hp_v4n, "H_0", is_hp=True), "noisy_mean", "m5")
    h_hp_c = _pp_entry(_get(hp_v4n, "H_0", is_hp=True), "clean", "m5")
    h_checks = {
        "hdr_noisy_ge_plus1p0": bool(h_hdr["delta_pp"] >= 1.0),
        "hdr_noisy_ci95_gt_0": bool(h_hdr["ci95_pp"][0] > 0.0),
        "guardrail_coco_sym_noisy_ge_neg0p3": bool(h_sym_n["delta_pp"] >= -0.3),
        "guardrail_coco_sym_clean_ge_neg0p3": bool(h_sym_c["delta_pp"] >= -0.3),
        "guardrail_hp_all_noisy_ge_neg0p3": bool(h_hp_n["delta_pp"] >= -0.3),
        "guardrail_hp_all_clean_ge_neg0p3": bool(h_hp_c["delta_pp"] >= -0.3),
    }

    # 2. Exp W
    w_hwb = _pp_entry(_get(coco_highwb, "W_0"), "noisy_mean", "h_auc_5")
    w_sym_n = _pp_entry(_get(coco_sym, "W_0"), "noisy_mean", "h_auc_5")
    w_sym_c = _pp_entry(_get(coco_sym, "W_0"), "clean", "h_auc_5")
    w_hp_n = _pp_entry(_get(hp_v4n, "W_0", is_hp=True), "noisy_mean", "m5")
    w_hp_c = _pp_entry(_get(hp_v4n, "W_0", is_hp=True), "clean", "m5")
    w_checks = {
        "highwb_noisy_ge_plus1p0": bool(w_hwb["delta_pp"] >= 1.0),
        "highwb_noisy_ci95_gt_0": bool(w_hwb["ci95_pp"][0] > 0.0),
        "guardrail_coco_sym_noisy_ge_neg0p3": bool(w_sym_n["delta_pp"] >= -0.3),
        "guardrail_coco_sym_clean_ge_neg0p3": bool(w_sym_c["delta_pp"] >= -0.3),
        "guardrail_hp_all_noisy_ge_neg0p3": bool(w_hp_n["delta_pp"] >= -0.3),
        "guardrail_hp_all_clean_ge_neg0p3": bool(w_hp_c["delta_pp"] >= -0.3),
    }

    # 3. Exp M
    m_sym_p = _get(coco_sym, "M_0")
    m_hp_p = _get(hp_v4n, "M_0", is_hp=True)
    m_hdr_p = _get(coco_hdr, "M_0")
    m_hwb_p = _get(coco_highwb, "M_0")

    m_sym_n5 = _pp_entry(m_sym_p, "noisy_mean", "h_auc_5")
    m_sym_n3 = _pp_entry(m_sym_p, "noisy_mean", "h_auc_3")
    m_sym_n1 = _pp_entry(m_sym_p, "noisy_mean", "h_auc_1")
    m_sym_c5 = _pp_entry(m_sym_p, "clean", "h_auc_5")

    m_hp_n5 = _pp_entry(m_hp_p, "noisy_mean", "m5")
    m_hp_n3 = _pp_entry(m_hp_p, "noisy_mean", "m3")
    m_hp_n1 = _pp_entry(m_hp_p, "noisy_mean", "m1")
    m_hp_c5 = _pp_entry(m_hp_p, "clean", "m5")

    m_hdr_n5 = _pp_entry(m_hdr_p, "noisy_mean", "h_auc_5")
    m_hdr_c5 = _pp_entry(m_hdr_p, "clean", "h_auc_5")
    m_hwb_n5 = _pp_entry(m_hwb_p, "noisy_mean", "h_auc_5")
    m_hwb_c5 = _pp_entry(m_hwb_p, "clean", "h_auc_5")

    m_sym_at5_pass = bool(m_sym_n5["delta_pp"] >= 0.5 and m_sym_n5["ci95_pp"][0] > 0.0)
    m_hp_at5_pass = bool(m_hp_n5["delta_pp"] >= 0.5 and m_hp_n5["ci95_pp"][0] > 0.0)
    m_sym_fine_pass = bool(
        ((m_sym_n1["delta_pp"] >= 0.8 and m_sym_n1["ci95_pp"][0] > 0.0)
         or (m_sym_n3["delta_pp"] >= 0.8 and m_sym_n3["ci95_pp"][0] > 0.0))
        and m_sym_n5["delta_pp"] >= 0.0
    )
    m_hp_fine_pass = bool(
        ((m_hp_n1["delta_pp"] >= 0.8 and m_hp_n1["ci95_pp"][0] > 0.0)
         or (m_hp_n3["delta_pp"] >= 0.8 and m_hp_n3["ci95_pp"][0] > 0.0))
        and m_hp_n5["delta_pp"] >= 0.0
    )
    m_gain_pass = bool(m_sym_at5_pass or m_hp_at5_pass or m_sym_fine_pass or m_hp_fine_pass)
    m_guardrails = {
        "guardrail_coco_sym_noisy_ge_neg0p3": bool(m_sym_n5["delta_pp"] >= -0.3),
        "guardrail_coco_sym_clean_ge_neg0p3": bool(m_sym_c5["delta_pp"] >= -0.3),
        "guardrail_hp_all_noisy_ge_neg0p3": bool(m_hp_n5["delta_pp"] >= -0.3),
        "guardrail_hp_all_clean_ge_neg0p3": bool(m_hp_c5["delta_pp"] >= -0.3),
        "guardrail_hdr_noisy_ge_neg0p3": bool(m_hdr_n5["delta_pp"] >= -0.3),
        "guardrail_hdr_clean_ge_neg0p3": bool(m_hdr_c5["delta_pp"] >= -0.3),
        "guardrail_highwb_noisy_ge_neg0p3": bool(m_hwb_n5["delta_pp"] >= -0.3),
        "guardrail_highwb_clean_ge_neg0p3": bool(m_hwb_c5["delta_pp"] >= -0.3),
    }
    m_checks = {
        "coco_sym_at5_pass": m_sym_at5_pass,
        "hp_all_at5_pass": m_hp_at5_pass,
        "coco_sym_fine_pass": m_sym_fine_pass,
        "hp_all_fine_pass": m_hp_fine_pass,
        "primary_gain_pass": m_gain_pass,
        **m_guardrails,
    }

    return {
        "ExpH": {
            "adopted": all(h_checks.values()),
            "checks": h_checks,
            "metrics_pp": {
                "coco_hdr_noisy_h_auc_5": h_hdr,
                "coco_sym_noisy_h_auc_5": h_sym_n,
                "coco_sym_clean_h_auc_5": h_sym_c,
                "hp_all_noisy_m5": h_hp_n,
                "hp_all_clean_m5": h_hp_c,
            },
        },
        "ExpW": {
            "adopted": all(w_checks.values()),
            "checks": w_checks,
            "metrics_pp": {
                "coco_highwb_noisy_h_auc_5": w_hwb,
                "coco_sym_noisy_h_auc_5": w_sym_n,
                "coco_sym_clean_h_auc_5": w_sym_c,
                "hp_all_noisy_m5": w_hp_n,
                "hp_all_clean_m5": w_hp_c,
            },
        },
        "ExpM": {
            "adopted": bool(m_gain_pass and all(m_guardrails.values())),
            "checks": m_checks,
            "metrics_pp": {
                "coco_sym_noisy_h_auc_1": m_sym_n1,
                "coco_sym_noisy_h_auc_3": m_sym_n3,
                "coco_sym_noisy_h_auc_5": m_sym_n5,
                "coco_sym_clean_h_auc_5": m_sym_c5,
                "hp_all_noisy_m1": m_hp_n1,
                "hp_all_noisy_m3": m_hp_n3,
                "hp_all_noisy_m5": m_hp_n5,
                "hp_all_clean_m5": m_hp_c5,
                "coco_hdr_noisy_h_auc_5": m_hdr_n5,
                "coco_hdr_clean_h_auc_5": m_hdr_c5,
                "coco_highwb_noisy_h_auc_5": m_hwb_n5,
                "coco_highwb_clean_h_auc_5": m_hwb_c5,
            },
        },
    }


def export_adopted_models(verdicts: dict[str, Any]) -> dict[str, Any]:
    exported: dict[str, Any] = {}
    mapping = (
        ("ExpH", "expH_30k_rc", "expH_30k_bnrecal.onnx"),
        ("ExpW", "expW_30k_rc", "expW_30k_bnrecal.onnx"),
        ("ExpM", "expM_30k_rc", "expM_30k_bnrecal.onnx"),
    )
    any_adopted = any(verdicts[name]["adopted"] for name, _, _ in mapping)
    if not any_adopted:
        return exported
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = EXPORT_DIR / "contract_v1.json"
    spec_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")
    exported["contract_v1_json"] = str(spec_path.resolve())
    for name, ckpt_key, filename in mapping:
        if verdicts[name]["adopted"]:
            exported[name] = export_onnx(
                CHECKPOINTS[ckpt_key],
                EXPORT_DIR / filename,
                device="cpu",
                overwrite=True,
            )
    return exported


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
            for f in COCO_FIELDS:
                sc = 1 if f in as_is else 100
                txt = fmt(vals[f], sc)
                if f in paired:
                    st = paired[f]
                    ci = ", ".join(fmt(x, sc, signed=True) for x in st["ci95"])
                    txt += f" ({fmt(st['delta'], sc, signed=True)} [{ci}])"
                cells.append(txt)
            rows.append([labels[cond], m, *cells])
    return md_table(["噪声档", "模型", *[names[f] for f in COCO_FIELDS]], rows)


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
    hwb_stats = read_json(OUTPUT / "highwb_cache_stats.json") if (OUTPUT / "highwb_cache_stats.json").is_file() else {}
    coco_sym = summary["coco_v4n_sym"]
    hp_v4n = summary["hpatches_v4n"]
    coco_hdr = summary["coco_v4n_hdr"]
    coco_hwb = summary["coco_v4n_highwb"]
    verdicts = summary["adoption_verdicts"]
    tr = summary["training"]
    bench = summary["expM_benchmark"]
    exports = summary.get("exports", {})

    lines: list[str] = [
        "# RawFeat V4 Step 6 报告：基于 F2 的三组单变量 30k 实验（Exp H / Exp W / Exp M）",
        "",
        "三组单变量 30k 实验（`Exp H`、`Exp W`、`Exp M`）均严格以 `F2`（`ablation_v4_expF2_noisefix_tied_30k`）为基线，在 `GPU 0`（RTX 5090 32GB）上 3 进程并发完成训练与 256-pair BN 重校准（`checkpoint_step_030000_bnrecal.pt`）。",
        "所有评测均在训练全部结束后于空闲 `GPU 0` 上运行，全程 FP32（禁 TF32），`subpixel=\"none\"`，`cv2.USAC_MAGSAC`（threshold=3.0 px, maxIters=10000, confidence=0.999），Bootstrap 为 5,000 次配对重采样（seed=20261007）。",
        "",
        "## 1. 事先固定合入判定汇总（§3.2，默认阈值 `0.005` 主口径，相对 `F2_0`）",
        "",
    ]

    def _cell_delta(ds: dict, model: str, cond: str, field: str, *, mode: str = "default", is_hp: bool = False) -> str:
        block = (
            ds["modes"][mode]["all"]["models"][model]["paired_vs"]["F2_0"][cond][field]
            if is_hp
            else ds["modes"][mode]["models"][model]["paired_vs"]["F2_0"][cond][field]
        )
        return f"{fmt(block['delta'], 100, True)} [{fmt(block['ci95'][0], 100, True)}, {fmt(block['ci95'][1], 100, True)}]"

    lines.extend(md_table(
        ["实验", "目标集 5档含噪 Δ [95% CI] (pp)", "COCO-V4N-sym 含噪 Δ", "COCO-V4N-sym Clean Δ", "HPatches All 含噪 Δ", "HPatches All Clean Δ", "V4-100k 判定"],
        [
            [
                "**Exp H (`H_0 − F2_0`)**",
                f"HDR: {_cell_delta(coco_hdr, 'H_0', 'noisy_mean', 'h_auc_5')}",
                _cell_delta(coco_sym, "H_0", "noisy_mean", "h_auc_5"),
                _cell_delta(coco_sym, "H_0", "clean", "h_auc_5"),
                _cell_delta(hp_v4n, "H_0", "noisy_mean", "m5", is_hp=True),
                _cell_delta(hp_v4n, "H_0", "clean", "m5", is_hp=True),
                "**ADOPT**" if verdicts["ExpH"]["adopted"] else "**REJECT**",
            ],
            [
                "**Exp W (`W_0 − F2_0`)**",
                f"HighWB: {_cell_delta(coco_hwb, 'W_0', 'noisy_mean', 'h_auc_5')}",
                _cell_delta(coco_sym, "W_0", "noisy_mean", "h_auc_5"),
                _cell_delta(coco_sym, "W_0", "clean", "h_auc_5"),
                _cell_delta(hp_v4n, "W_0", "noisy_mean", "m5", is_hp=True),
                _cell_delta(hp_v4n, "W_0", "clean", "m5", is_hp=True),
                "**ADOPT**" if verdicts["ExpW"]["adopted"] else "**REJECT**",
            ],
            [
                "**Exp M (`M_0 − F2_0`)**",
                f"sym/HP @5: {_cell_delta(coco_sym, 'M_0', 'noisy_mean', 'h_auc_5')} / {_cell_delta(hp_v4n, 'M_0', 'noisy_mean', 'm5', is_hp=True)}",
                _cell_delta(coco_sym, "M_0", "noisy_mean", "h_auc_5"),
                _cell_delta(coco_sym, "M_0", "clean", "h_auc_5"),
                _cell_delta(hp_v4n, "M_0", "noisy_mean", "m5", is_hp=True),
                _cell_delta(hp_v4n, "M_0", "clean", "m5", is_hp=True),
                "**ADOPT**" if verdicts["ExpM"]["adopted"] else "**REJECT**",
            ],
        ],
    ))

    # Detailed check breakdown
    lines.extend(["### 1.1 合入条件逐项核对", ""])
    check_rows = []
    for exp_name in ("ExpH", "ExpW", "ExpM"):
        v = verdicts[exp_name]
        for k, passed in v["checks"].items():
            check_rows.append([exp_name, k, "PASS" if passed else "FAIL"])
    lines.extend(md_table(["实验", "条件项", "结果"], check_rows))

    # Main 4-dataset comparison table (default & top1024)
    for sel_name in ("default", "top1024"):
        lines.extend([f"### 1.2 四评测集主对比表（{sel_name} 口径，Contract V1 部署，单位：% / pp）", ""])
        rows_4ds = []
        for m in ("H_0", "W_0", "M_0", "F2_0", "B0", "B0_prime"):
            def _val_and_d(ds, cond, field, is_hp=False):
                node = ds["modes"][sel_name]["all"]["models"][m] if is_hp else ds["modes"][sel_name]["models"][m]
                v = node["buckets"][cond][field]
                txt = fmt(v, 100)
                if m != "F2_0" and "F2_0" in node.get("paired_vs", {}):
                    st = node["paired_vs"]["F2_0"][cond][field]
                    txt += f" ({fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}])"
                return txt
            rows_4ds.append([
                m,
                _val_and_d(coco_sym, "noisy_mean", "h_auc_5"),
                _val_and_d(coco_sym, "clean", "h_auc_5"),
                _val_and_d(hp_v4n, "noisy_mean", "m5", is_hp=True),
                _val_and_d(hp_v4n, "clean", "m5", is_hp=True),
                _val_and_d(coco_hdr, "noisy_mean", "h_auc_5"),
                _val_and_d(coco_hwb, "noisy_mean", "h_auc_5"),
            ])
        lines.extend(md_table(
            ["模型", "COCO-sym 含噪@5", "COCO-sym Clean@5", "HPatches All 含噪 M@5", "HPatches All Clean M@5", "COCO-HDR 含噪@5", "COCO-HighWB 含噪@5"],
            rows_4ds,
        ))

    # Section 2: HighWB cache statistics
    lines.extend(["## 2. 跨相机高蓝增益验证集 `COCO-V4N-HighWB` 统计（§1）", ""])
    if hwb_stats:
        wbr = hwb_stats["wb_R"]
        wbb = hwb_stats["wb_B"]
        lines.extend([
            f"- 缓存目录：`{hwb_stats['cache']}`（{hwb_stats['images']} 张源图 / {hwb_stats['cases']} 对，构建耗时 {hwb_stats['elapsed_seconds']:.1f}s）",
            f"- `wb_R` 分布：mean={wbr['mean']:.3f}, min={wbr['min']:.3f}, P10={wbr['p10']:.3f}, P50={wbr['p50']:.3f}, P90={wbr['p90']:.3f}, max={wbr['max']:.3f}",
            f"- `wb_B` 分布：mean={wbb['mean']:.3f}, min={wbb['min']:.3f}, P10={wbb['p10']:.3f}, P50={wbb['p50']:.3f}, P90={wbb['p90']:.3f}, max={wbb['max']:.3f}",
            "",
        ])
        hb_rows = []
        for bkt in ("clean", *COCO_NOISY):
            bs = hwb_stats["buckets"][bkt]
            gr = bs["g0_over_r"]
            g0 = bs["g0"]
            kn = bs["knee_active_pixel_frac"]
            hb_rows.append([
                "Clean" if bkt == "clean" else f"{bkt}×",
                f"{g0['p50']:.3f} ({g0['p10']:.3f} / {g0['p90']:.3f})",
                f"{gr['p50']:.3f} ({gr['p10']:.3f} / {gr['p90']:.3f})",
                f"{bs['noise_cap_frac']*100:.1f}",
                f"{bs['g_min_frac']*100:.1f}",
                f"{kn['mean']*100:.2f}",
            ])
        lines.extend(md_table(
            ["档位", "g0 中位 (P10/P90)", "g0/r 中位 (P10/P90)", "噪声上限生效 %", "撞 g_min %", "软膝像素 %"],
            hb_rows,
        ))

    # Section 3: Exp M Latency & Compute Benchmark
    lines.extend(["## 3. Exp M vs F2 融合部署算力与延迟实测（§3.2.4，空闲 GPU 0 FP32）", ""])
    f2_b = bench["models"]["F2"]
    em_b = bench["models"]["ExpM"]
    d_b = bench["expM_minus_F2"]
    lat_rows = []
    for shape_name, label in (("480x640_bayer", "1×4×240×320 (480×640 Bayer)"), ("1104x1600_blackfly", "1×4×552×800 (1104×1600 Blackfly)")):
        sf2 = f2_b["shapes"][shape_name]
        sem = em_b["shapes"][shape_name]
        sd = d_b["shapes"][shape_name]
        lat_rows.append([
            label,
            f"{f2_b['parameters']:,} vs {em_b['parameters']:,} ({d_b['parameters_delta']:+,} / {d_b['parameters_delta_pct']:+.2f}%)",
            f"{sf2['gmacs']:.3f} vs {sem['gmacs']:.3f} ({sd['macs_delta_pct']:+.2f}%)",
            f"{sf2['median_ms']:.3f} vs {sem['median_ms']:.3f} ({sd['median_ms_delta']:+.3f} ms / {sd['median_ms_delta_pct']:+.2f}%)",
            f"{sf2['mean_ms']:.3f} vs {sem['mean_ms']:.3f} ({sd['mean_ms_delta']:+.3f} ms / {sd['mean_ms_delta_pct']:+.2f}%)",
            f"logits {em_b['onnx']['ort_checks'][shape_name]['logits_max_abs']:.2e}, desc {em_b['onnx']['ort_checks'][shape_name]['descriptors_max_abs']:.2e}",
        ])
    lines.extend(md_table(
        ["输入尺度", "参数量 (F2 vs Exp M)", "GMACs (F2 vs Exp M)", "中位数耗时 ms (20+200)", "均值耗时 ms (20+200)", "Exp M ORT 最大绝对误差"],
        lat_rows,
    ))
    lines.extend([
        f"- `Exp M` `deploy_copy()` 融合误差：logits max_abs=`{em_b['fusion_max_abs']['logits']:.2e}`，descriptors max_abs=`{em_b['fusion_max_abs']['descriptors']:.2e}`；残留 `BatchNorm2d` 数=`{em_b['structure']['residual_bn_count']}`；ONNX 节点数=`{em_b['onnx']['node_count']}`（vs F2 `{f2_b['onnx']['node_count']}`），ONNX 大小=`{em_b['onnx']['size_bytes']/1e6:.2f} MB`（vs F2 `{f2_b['onnx']['size_bytes']/1e6:.2f} MB`）。",
        "",
    ])

    # Section 4: Per-bucket tables across all 4 datasets
    sym_order = ("H_0", "W_0", "M_0", "F2_0", "B0", "B0_prime", "H_1", "W_1", "M_1", "F2_1")
    std_order = ("H_0", "W_0", "M_0", "F2_0", "B0", "B0_prime")
    lines.extend(["## 4. 四评测集完整分档表", ""])
    for sel_name in ("default", "top1024"):
        lines.extend([
            f"### 4.1 COCO-V4N-sym（{sel_name}，相对 F2_0，含 Oracle 参考 H_1/W_1/M_1/F2_1）", "",
            *coco_table(coco_sym["modes"][sel_name], sym_order, "F2_0"),
            f"### 4.2 HPatches-V4N All（{sel_name}，相对 F2_0）", "",
            *hp_table(hp_v4n["modes"][sel_name]["all"], std_order, "F2_0"),
            f"### 4.2b HPatches-V4N Viewpoint（{sel_name}，相对 F2_0）", "",
            *hp_table(hp_v4n["modes"][sel_name]["viewpoint"], std_order, "F2_0"),
            f"### 4.2c HPatches-V4N Illumination（{sel_name}，相对 F2_0）", "",
            *hp_table(hp_v4n["modes"][sel_name]["illumination"], std_order, "F2_0"),
            f"### 4.3 COCO-V4N-HDR（{sel_name}，相对 F2_0）", "",
            *coco_table(coco_hdr["modes"][sel_name], std_order, "F2_0"),
            f"### 4.4 COCO-V4N-HighWB（{sel_name}，相对 F2_0）", "",
            *coco_table(coco_hwb["modes"][sel_name], std_order, "F2_0"),
        ])

    # Section 5: Training dynamics, Stage-1 BN running_var, and 30k Gradient Probes
    lines.extend(["## 5. 训练动态与诊断（§4）", ""])
    run_order = ("expF2_30k_rc", "expH_30k_rc", "expW_30k_rc", "expM_30k_rc")
    lines.extend(md_table(
        ["模型", "计时总耗时 h", "mean s/步", "median s/步", "终态裁剪率 %", "峰值显存 MiB (单进程)", "BN 重校准验证分"],
        [
            [
                name,
                fmt(tr[name]["recorded_seconds_minimum"], 1 / 3600),
                fmt(tr[name]["mean_update_seconds"]),
                fmt(tr[name]["median_update_seconds"]),
                fmt(tr[name]["clip_rate"], 100),
                f"{tr[name]['max_memory_mib']:.1f}",
                fmt(tr[name]["bnrecal_val_score"], 100),
            ]
            for name in run_order
        ],
    ))

    t_rows = []
    for name in run_order:
        info = tr[name]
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

    lines.extend(["### 5.1 Stage-1 BN `running_var` 中位数与 30k 梯度探针（`probes/step_030000.json`）", ""])
    bn_rows = []
    for name in run_order:
        pre = tr[name]["stage1_bn_running_var_pre_recal"]
        post = tr[name]["stage1_bn_running_var_bnrecal"]
        p30 = tr[name]["probe_30k"]
        s1g = p30["groups"]["s1"] if p30 else None
        s2g = p30["groups"]["s2"] if p30 else None
        s3g = p30["groups"]["s3"] if p30 else None
        bn_rows.append([
            name,
            fmt(pre["median"]) if pre else "—",
            fmt(post["median"]) if post else "—",
            f"det={fmt(s1g['weighted_gradient_norms']['det'])}, gray={fmt(s1g['weighted_gradient_norms']['gray'])}, match={fmt(s1g['weighted_gradient_norms']['match'])}" if s1g else "—",
            f"det={fmt(s2g['weighted_gradient_norms']['det'])}, gray={fmt(s2g['weighted_gradient_norms']['gray'])}, match={fmt(s2g['weighted_gradient_norms']['match'])}, cos_dg={fmt(s2g['cos_det_gray'])}, cos_dm={fmt(s2g['cos_det_match'])}" if s2g else "—",
            f"det={fmt(s3g['weighted_gradient_norms']['det'])}, match={fmt(s3g['weighted_gradient_norms']['match'])}, cos_dm={fmt(s3g['cos_det_match'])}" if s3g else "—",
        ])
    if "ref_expN2_stage1_bn" in tr:
        n2_bn = tr["ref_expN2_stage1_bn"]
        bn_rows.append([
            "ref_N2 (Step 5)",
            fmt(n2_bn["pre_recal"]["median"]) if n2_bn["pre_recal"] else "—",
            fmt(n2_bn["bnrecal"]["median"]) if n2_bn["bnrecal"] else "—",
            "—",
            f"gray={fmt(n2_bn['probe_30k_s2_gray'])}",
            "—",
        ])
    lines.extend(md_table(
        ["模型", "S1 BN var 中位(pre)", "S1 BN var 中位(recal)", "30k Probe S1 梯度范数", "30k Probe S2 梯度范数与余弦", "30k Probe S3 梯度范数与余弦"],
        bn_rows,
    ))

    # Custom diagnostics for Exp H, Exp W, Exp M
    lines.extend(["### 5.2 各实验自定义统计与 Exp M Skip 分支诊断", ""])
    eh_cs = tr["expH_30k_rc"]["custom_stats"]
    ew_cs = tr["expW_30k_rc"]["custom_stats"]
    em_cs = tr["expM_30k_rc"]["custom_stats"]
    em_p30 = tr["expM_30k_rc"]["probe_30k"]["groups"]
    lines.extend([
        f"- **Exp H 全程均值**：`hdr_pair_frac={eh_cs.get('hdr_pair_frac_mean', 0):.4f}`，`hdr_sat_pixel_frac={eh_cs.get('hdr_sat_pixel_frac_mean', 0)*100:.3f}%`，`soft_knee_pixel_frac={eh_cs.get('soft_knee_pixel_frac_mean', 0)*100:.2f}%`。",
        f"- **Exp W 全程均值**：`wb_randomized_frac={ew_cs.get('wb_randomized_frac_mean', 0):.4f}`，`wb_blue_mean={ew_cs.get('wb_blue_mean', 0):.3f}`，`wb_blue_p90_mean={ew_cs.get('wb_blue_p90_mean', 0):.3f}`。",
    ])
    sg = em_cs.get("skip_gamma_final_bnrecal", {})
    if sg:
        ds_det = sg.get("detector_skip", {})
        ds_desc = sg.get("descriptor_skip", {})
        p_det = em_p30.get("detector_skip", {}).get("weighted_gradient_norms", {})
        p_desc = em_p30.get("descriptor_skip", {}).get("weighted_gradient_norms", {})
        lines.extend([
            f"- **Exp M `detector_skip`**：BN `|γ|` mean=`{ds_det.get('abs_mean', 0):.4f}`（median=`{ds_det.get('abs_median', 0):.4f}`, P90=`{ds_det.get('abs_p90', 0):.4f}`, max=`{ds_det.get('abs_max', 0):.4f}`）；30k 梯度范数 `det={fmt(p_det.get('det'))}`、`total={fmt(p_det.get('total'))}`。",
            f"- **Exp M `descriptor_skip`**：BN `|γ|` mean=`{ds_desc.get('abs_mean', 0):.4f}`（median=`{ds_desc.get('abs_median', 0):.4f}`, P90=`{ds_desc.get('abs_p90', 0):.4f}`, max=`{ds_desc.get('abs_max', 0):.4f}`）；30k 梯度范数 `match={fmt(p_desc.get('match'))}`、`total={fmt(p_desc.get('total'))}`。",
        ])
    lines.append("")

    # Section 6: GPU concurrency, artifacts & exports
    lines.extend(["## 6. GPU 0 并发显存、产物路径与 ONNX 导出", ""])
    if launch:
        sm = launch.get("smoke_test", {})
        tr_meta = launch.get("formal_training", {})
        lines.extend([
            f"- GPU 0 50 步 3 进程并发冒烟：总显存峰值 `{sm.get('gpu0_peak_used_mib', 'N/A')} MiB`（< 24,576 MiB 约束），耗时 `{sm.get('wall_seconds', 'N/A')}s`。",
            f"- GPU 0 30k 3 进程并发正式训练：总显存峰值 `{tr_meta.get('gpu0_peak_used_mib', 'N/A')} MiB`，墙钟总耗时 `{tr_meta.get('wall_hours', 'N/A')} h`。",
        ])
    lines.extend([
        f"- 报告：`{(OUTPUT / 'report.md').resolve()}`",
        f"- 汇总 JSON：`{(OUTPUT / 'summary.json').resolve()}`",
        f"- GPU 启动与显存记录：`{(OUTPUT / 'launch.json').resolve()}`",
        f"- HighWB 验证缓存：`{COCO_HIGHWB_CACHE.resolve()}`",
        f"- HighWB 缓存统计：`{(OUTPUT / 'highwb_cache_stats.json').resolve()}`",
        f"- Exp H 终态权重：`{CHECKPOINTS['expH_30k_rc'].resolve()}`",
        f"- Exp W 终态权重：`{CHECKPOINTS['expW_30k_rc'].resolve()}`",
        f"- Exp M 终态权重：`{CHECKPOINTS['expM_30k_rc'].resolve()}`",
    ])
    if exports:
        for k, v in exports.items():
            if isinstance(v, dict) and "onnx_path" in v:
                lines.append(f"- ONNX 导出 ({k})：`{v['onnx_path']}`")
            else:
                lines.append(f"- 导出产物 ({k})：`{v}`")
    else:
        lines.append("- ONNX 导出：无实验满足 §3.2 合入条件，未在 `outputs/v4_prep/step6/exports/` 写入 ONNX。")
    lines.append("")

    report = OUTPUT / "report.md"
    tmp = report.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-workers", type=int, default=20)
    args = parser.parse_args()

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

    std_specs = {
        "H_0": {"checkpoint": "expH_30k_rc", "input_contract": "v1"},
        "W_0": {"checkpoint": "expW_30k_rc", "input_contract": "v1"},
        "M_0": {"checkpoint": "expM_30k_rc", "input_contract": "v1"},
        "F2_0": {"checkpoint": "expF2_30k_rc", "input_contract": "v1"},
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
    }
    sym_specs = {
        **std_specs,
        "F2_1": {"checkpoint": "expF2_30k_rc", "oracle_rescale": True},
        "H_1": {"checkpoint": "expH_30k_rc", "oracle_rescale": True},
        "W_1": {"checkpoint": "expW_30k_rc", "oracle_rescale": True},
        "M_1": {"checkpoint": "expM_30k_rc", "oracle_rescale": True},
    }
    std_comps = (
        ("H_0", "F2_0"),
        ("W_0", "F2_0"),
        ("M_0", "F2_0"),
        ("B0", "F2_0"),
        ("B0_prime", "F2_0"),
        ("H_0", "B0"),
        ("W_0", "B0"),
        ("M_0", "B0"),
        ("F2_0", "B0"),
        ("H_0", "B0_prime"),
        ("W_0", "B0_prime"),
        ("M_0", "B0_prime"),
        ("F2_0", "B0_prime"),
    )
    sym_comps = (
        *std_comps,
        ("H_1", "F2_1"),
        ("W_1", "F2_1"),
        ("M_1", "F2_1"),
        ("F2_1", "F2_0"),
        ("H_1", "F2_0"),
        ("W_1", "F2_0"),
        ("M_1", "F2_0"),
        ("H_1", "H_0"),
        ("W_1", "W_0"),
        ("M_1", "M_0"),
    )

    try:
        print("Summarizing training dynamics and 30k probes...", flush=True)
        tr_summary = training_summary()

        print("Evaluating COCO-V4N-sym...", flush=True)
        coco_sym = run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, sym_specs, sym_comps, "coco_v4n_sym", device, executor)

        print("Evaluating HPatches-V4N...", flush=True)
        hp_v4n = run_hpatches_eval(HP_V4N_CACHE, std_specs, std_comps, "hpatches_v4n", device, executor)

        print("Evaluating COCO-V4N-HDR...", flush=True)
        coco_hdr = run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, std_specs, std_comps, "coco_v4n_hdr", device, executor)

        print("Evaluating COCO-V4N-HighWB...", flush=True)
        coco_hwb = run_coco_eval(
            COCO_SYM_MANIFEST, COCO_HIGHWB_CACHE, std_specs, std_comps, "coco_v4n_highwb",
            device, executor, allow_step5_reuse=False,
        )
    finally:
        executor.shutdown(wait=True)

    print("Benchmarking Exp M vs F2 fused deployment latency on idle GPU 0...", flush=True)
    bench = benchmark_expM_vs_f2(device, warmup=20, repeats=200)

    verdicts = evaluate_adoption_verdicts(coco_sym, hp_v4n, coco_hdr, coco_hwb)
    print(f"Adoption verdicts: {json.dumps(verdicts, indent=2)}", flush=True)
    exports = export_adopted_models(verdicts)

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
        "adoption_verdicts": verdicts,
        "exports": exports,
        "expM_benchmark": bench,
        "training": tr_summary,
        "coco_v4n_sym": coco_sym,
        "hpatches_v4n": hp_v4n,
        "coco_v4n_hdr": coco_hdr,
        "coco_v4n_highwb": coco_hwb,
    }
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Step 6 evaluation complete: {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
