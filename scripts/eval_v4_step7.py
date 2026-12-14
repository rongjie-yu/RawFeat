"""Evaluate Step 7 V4-RC (30k) under deploy/top1024/default protocols, verify mechanism & ONNX export, and judge V4-100k Go/No-Go."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import copy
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
from rawfeat.checkpoint import build_checkpoint, load_training_checkpoint, save_checkpoint, write_json
from rawfeat.contract import CONTRACT_V1, contract_from_bayer, contract_v1_json_spec
from rawfeat.data import PairGenerator
from rawfeat.export import assert_deployment_structure, export_checkpoint, infer_s2_skip_mode
from rawfeat.features import extract_features
from rawfeat.metrics import pair_metrics
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.onnx_export import export_onnx
from rawfeat.runtime import configure_fp32
from rawfeat.sensor import BLACK_LEVEL, WB_ANCHOR, pack_student
from rawfeat.training import make_optimizer, recalibrate_bn, training_paths


ROOT = Path("outputs")
PREP = ROOT / "v4_prep"
STEP4_DIR = PREP / "step4"
STEP5_DIR = PREP / "step5"
STEP6_DIR = PREP / "step6"
OUTPUT = PREP / "step7"
EVAL_DIR = OUTPUT / "eval"
EXPORT_DIR = OUTPUT / "exports" / "v4_rc_30k"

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
    "v4_rc_30k_rc": ROOT / "ablation_v4_rc_30k/checkpoint_step_030000_bnrecal.pt",
}
TRAINING_RUNS = {
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k",
    "expH_30k_rc": ROOT / "ablation_v4_expH_hdr_knee_30k",
    "expW_30k_rc": ROOT / "ablation_v4_expW_wb_30k",
    "expM_30k_rc": ROOT / "ablation_v4_expM_s2skip_30k",
    "v4_rc_30k_rc": ROOT / "ablation_v4_rc_30k",
    "v3_100k_rc": ROOT / "formal_v3_100k",
}

SELECTION_MODES = {
    "deploy": {"threshold": 0.0005, "max_points": 1024, "lowe_ratio": 0.9},
    "top1024": {"threshold": -float("inf"), "max_points": 1024, "lowe_ratio": None},
    "default": {"threshold": 0.005, "max_points": 1024, "lowe_ratio": None},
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
NODES_30K = (10000, 14000, 20000, 30000)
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
        lowe_ratio = SELECTION_MODES[sel_name]["lowe_ratio"]
        m = pair_metrics(
            feats[0], feats[1], homography, valid_a, valid_b,
            ransac_seed=2027, lowe_ratio=lowe_ratio,
        )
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
    sel_modes = task["sel_modes"]
    rows = []
    for pair in pairs:
        homography = np.asarray(pair["H_processed"], dtype=np.float64)
        for sel_name in sel_modes:
            views = feats[sel_name]
            sel_cfg = SELECTION_MODES[sel_name]
            m = pair_metrics(
                views[pair["reference_image_id"]],
                views[pair["target_image_id"]],
                homography,
                VALID_HP,
                VALID_HP,
                ransac_seed=hpatches.HPATCHES_SEED,
                lowe_ratio=sel_cfg["lowe_ratio"],
            )
            row = {
                "method": sel_name,
                "combo": combo_name,
                "checkpoint_sha256": ckpt_sha,
                "manifest_sha256": digest,
                "sequence": seq_name,
                "type": seq_type,
                "target_index": pair["target_index"],
                "condition": cond,
                **{k: validation._serialize_metric(m[src]) for k, src in HP_FIELD_MAP.items()},
            }
            if sel_cfg["lowe_ratio"] is not None:
                row["lowe_ratio"] = float(sel_cfg["lowe_ratio"])
                row["threshold"] = float(sel_cfg["threshold"])
            rows.append(row)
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


def _valid_coco_mode_cached(
    out_dir: Path, sel: str, digest: str, expected_count: int, ckpt_sha: str
) -> bool:
    pp = out_dir / "per_pair.jsonl"
    sf = out_dir / "summary.json"
    if not (pp.is_file() and sf.is_file()):
        return False
    s = read_json(sf)
    if (
        s.get("manifest_sha256") != digest
        or s.get("cases") != expected_count
        or s.get("checkpoint_sha256") != ckpt_sha
    ):
        return False
    sel_cfg = SELECTION_MODES[sel]
    if sel_cfg["lowe_ratio"] is not None:
        if s.get("lowe_ratio") != float(sel_cfg["lowe_ratio"]):
            return False
        if s.get("threshold") != float(sel_cfg["threshold"]):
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
    modes: tuple[str, ...] = tuple(SELECTION_MODES.keys()),
    allow_prev_reuse: bool = True,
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

    loaded_models: dict[Path, RawFeatureExtractor] = {}
    rows_by_mode: dict[str, dict[str, list[dict]]] = {sel: {} for sel in modes}
    inputs_by_mode: dict[str, dict[str, str]] = {sel: {} for sel in modes}
    gain_summary: dict[str, dict] = {}
    t_all = perf_counter()

    for combo_name, spec in specs.items():
        ckpt_path = spec["checkpoint_path"] if "checkpoint_path" in spec else CHECKPOINTS[spec["checkpoint"]]
        ckpt_sha = validation.file_digest(ckpt_path)

        use_dirs: dict[str, Path] = {}
        missing_modes: list[str] = []
        for sel in modes:
            step7_dir = EVAL_DIR / tag / sel / combo_name
            if _valid_coco_mode_cached(step7_dir, sel, digest, expected_count, ckpt_sha):
                use_dirs[sel] = step7_dir
                continue
            reused = None
            if allow_prev_reuse and sel in ("default", "top1024"):
                candidates = [STEP6_DIR / "eval" / tag / sel / combo_name]
                if tag != "coco_v4n_highwb":
                    candidates.append(STEP5_DIR / "eval" / tag / sel / combo_name)
                for cand in candidates:
                    if _valid_coco_mode_cached(cand, sel, digest, expected_count, ckpt_sha):
                        reused = cand
                        break
            if reused is not None:
                use_dirs[sel] = reused
                print(f"COCO {tag} {combo_name} [{sel}]: reusing verified {reused.parents[3].name} cache", flush=True)
            else:
                use_dirs[sel] = step7_dir
                missing_modes.append(sel)

        if missing_modes:
            t0 = perf_counter()
            if ckpt_path not in loaded_models:
                loaded_models[ckpt_path] = load_student(ckpt_path, device)
            model = loaded_models[ckpt_path]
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
                    for sel_name in missing_modes:
                        sel_cfg = SELECTION_MODES[sel_name]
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

            collected: dict[str, list[dict]] = {sel: [] for sel in missing_modes}
            for fut in futures:
                res = fut.result()
                for sel in missing_modes:
                    collected[sel].append(res[sel])

            for sel in missing_modes:
                out_dir = use_dirs[sel]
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
                sel_cfg = SELECTION_MODES[sel]
                meta_out = {
                    "protocol": manifest.get("protocol", validation.PROTOCOL),
                    "manifest_sha256": digest,
                    "checkpoint_sha256": ckpt_sha,
                    "preprocessing": "rawfeat.contract.v1" if use_contract else "rawfeat.student.v1",
                    "full_protocol": expected_count == total_images * (1 + len(COCO_NOISY)),
                    "score": score,
                    "buckets": buckets,
                    "cases": len(collected[sel]),
                    "selection_mode": sel,
                }
                if sel_cfg["lowe_ratio"] is not None:
                    meta_out["lowe_ratio"] = float(sel_cfg["lowe_ratio"])
                    meta_out["threshold"] = float(sel_cfg["threshold"])
                write_json(out_dir / "summary.json", meta_out)
            print(f"COCO {tag} {combo_name} {missing_modes} finished in {perf_counter() - t0:.1f}s", flush=True)

        for sel in modes:
            pp = use_dirs[sel] / "per_pair.jsonl"
            rows = get_rows(pp)
            rows_by_mode[sel][combo_name] = rows
            inputs_by_mode[sel][combo_name] = str(pp.resolve())
            if sel == modes[0] and spec.get("input_contract") == "v1" and not gain_summary:
                gain_summary = summarize_coco_gains(rows)

    out_modes: dict[str, dict] = {}
    for sel in modes:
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


def _extract_valid_hp_mode_rows(
    path: Path, sel_name: str, ckpt_sha: str, digest: str, full_protocol: set[tuple]
) -> list[dict] | None:
    if not path.is_file():
        return None
    rows = get_rows(path)
    sel_rows = [r for r in rows if r.get("method") == sel_name]
    if len(sel_rows) != len(full_protocol):
        return None
    sel_cfg = SELECTION_MODES[sel_name]
    for r in sel_rows:
        if r.get("checkpoint_sha256") != ckpt_sha or r.get("manifest_sha256") != digest:
            return None
        if sel_cfg["lowe_ratio"] is not None:
            if r.get("lowe_ratio") != float(sel_cfg["lowe_ratio"]) or r.get("threshold") != float(sel_cfg["threshold"]):
                return None
    row_keys = ("sequence", "condition", "target_index", "type")
    if {tuple(r[k] for k in row_keys) for r in sel_rows} != full_protocol:
        return None
    return sel_rows


@torch.inference_mode()
def run_hpatches_combo(
    combo_name: str,
    spec: dict,
    cache_dir: Path,
    manifest: dict,
    manifest_digest: str,
    device: torch.device,
    raw_dir: Path,
    executor: ProcessPoolExecutor,
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    ckpt_path = spec["checkpoint_path"] if "checkpoint_path" in spec else CHECKPOINTS[spec["checkpoint"]]
    ckpt_sha = validation.file_digest(ckpt_path)
    full_protocol = {
        (seq["name"], cond, pair["target_index"], seq["type"])
        for seq in manifest["sequences"]
        for pair in seq["pairs"]
        for cond in hpatches.CONDITIONS
    }

    cand_all = raw_dir / f"{combo_name}_{manifest_digest[:12]}.jsonl"
    cand_deploy = raw_dir / f"{combo_name}_{manifest_digest[:12]}_deploy.jsonl"
    prev_cands = [
        d / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl"
        for d in (STEP6_DIR, STEP5_DIR, STEP4_DIR)
    ]

    found_rows: dict[str, list[dict]] = {}
    found_paths: dict[str, str] = {}
    missing_modes: list[str] = []
    for sel_name in SELECTION_MODES:
        search_list = [cand_all, cand_deploy] if sel_name == "deploy" else [cand_all, *prev_cands]
        matched = None
        for cand in search_list:
            sel_rows = _extract_valid_hp_mode_rows(cand, sel_name, ckpt_sha, manifest_digest, full_protocol)
            if sel_rows is not None:
                found_rows[sel_name] = sel_rows
                found_paths[sel_name] = str(cand.resolve())
                if cand != cand_all and cand != cand_deploy:
                    print(f"HPatches {combo_name} [{sel_name}]: reusing verified {cand.parents[3].name} jsonl", flush=True)
                matched = cand
                break
        if matched is None:
            missing_modes.append(sel_name)

    if missing_modes:
        model = load_student(ckpt_path, device)
        use_contract = spec.get("input_contract") == "v1"
        oracle_rescale = bool(spec.get("oracle_rescale", False))

        out_jsonl = cand_all if len(missing_modes) == len(SELECTION_MODES) else cand_deploy
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_jsonl.with_suffix(".tmp")
        started = perf_counter()
        futures = []
        for cond in hpatches.CONDITIONS:
            ratio = 1 if cond == "clean" else int(cond.removeprefix("ratio"))
            for seq in manifest["sequences"]:
                feats = {sel_name: {} for sel_name in missing_modes}
                ref_bayer = None
                if use_contract:
                    ref_id = seq["images"][0]["id"]
                    ref_bayer = hpatches.load_cache_entry(
                        hpatches.cache_path(cache_dir, ref_id, cond)
                    )["noisy_bayer_dn"].to(device)
                for img in seq["images"]:
                    noisy = hpatches.load_cache_entry(
                        hpatches.cache_path(cache_dir, img["id"], cond)
                    )["noisy_bayer_dn"].to(device)
                    if use_contract:
                        packed, _ = contract_from_bayer(noisy[None], ref_bayer_dn=ref_bayer[None])
                    elif oracle_rescale:
                        if cond != "clean":
                            noisy = (noisy - BLACK_LEVEL) * float(ratio) + BLACK_LEVEL
                        packed = pack_student(noisy[None])
                    else:
                        packed = pack_student(noisy[None])

                    dense = model(packed)
                    for sel_name in missing_modes:
                        sel_cfg = SELECTION_MODES[sel_name]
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
                    "sel_modes": missing_modes,
                }))
        new_rows_by_mode: dict[str, list[dict]] = {sel_name: [] for sel_name in missing_modes}
        with tmp.open("w") as f:
            for fut in futures:
                for row in fut.result():
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    new_rows_by_mode[row["method"]].append(row)
        tmp.replace(out_jsonl)
        for sel_name in missing_modes:
            found_rows[sel_name] = new_rows_by_mode[sel_name]
            found_paths[sel_name] = str(out_jsonl.resolve())
        del model
        torch.cuda.empty_cache()
        print(f"HPatches {combo_name} {missing_modes} finished in {perf_counter() - started:.1f}s", flush=True)

    return found_rows, found_paths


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
    per_combo_paths: dict[str, dict[str, str]] = {}
    t_all = perf_counter()

    raw_dir = EVAL_DIR / tag / "hpatches_raw"
    for combo_name, spec in specs.items():
        combo_rows_by_mode, combo_paths = run_hpatches_combo(
            combo_name, spec, cache_dir, manifest, digest, device, raw_dir, executor
        )
        per_combo_paths[combo_name] = combo_paths
        for sel_name in SELECTION_MODES:
            by_mode[sel_name][combo_name] = combo_rows_by_mode[sel_name]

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
                "p90": float(np.quantile(arr, 0.90)),
                "max": float(np.max(arr)),
            }
    all_vals = np.concatenate(vals) if vals else np.array([], dtype=np.float32)
    return {
        "median": float(np.median(all_vals)) if len(all_vals) else None,
        "mean": float(np.mean(all_vals)) if len(all_vals) else None,
        "p90": float(np.quantile(all_vals, 0.90)) if len(all_vals) else None,
        "max": float(np.max(all_vals)) if len(all_vals) else None,
        "stage1_0_conv3_1": per_layer.get("stage1.0.conv3.1.running_var"),
        "per_layer": per_layer,
    }


def _weight_mechanism_stats(ckpt_path: Path) -> dict[str, Any]:
    """Inspect fused stage1[0] channel L2 norms [R,Gr,Gb,B], dustbin_bias, and dual-skip gamma & fused L2 norms."""
    stored = load_training_checkpoint(ckpt_path)
    sd = stored["student"]
    s2_skip_mode = infer_s2_skip_mode(stored)
    model = RawFeatureExtractor(s2_skip_mode=s2_skip_mode).eval()
    model.load_state_dict(sd, strict=True)

    skip_bn_gamma: dict[str, Any] = {}
    if s2_skip_mode == "dual":
        for name in ("detector_skip", "descriptor_skip"):
            key = f"{name}.1.weight"
            if key in sd:
                w = sd[key].detach().cpu().float().numpy()
                ab = np.abs(w)
                skip_bn_gamma[name] = {
                    "abs_mean": float(ab.mean()),
                    "abs_median": float(np.median(ab)),
                    "abs_p90": float(np.quantile(ab, 0.90)),
                    "abs_max": float(ab.max()),
                    "signed_mean": float(w.mean()),
                }

    deployed = model.deploy_copy().eval()
    w0 = deployed.stage1[0].fused.weight.detach().cpu().float()  # [24, 4, 3, 3]
    ch_names = ("R", "Gr", "Gb", "B")
    ch_l2 = [float(w0[:, c].norm(p=2).item()) for c in range(4)]
    ch_l2_sum = sum(ch_l2)
    ch_l2_sq = [x * x for x in ch_l2]
    ch_l2_sq_sum = sum(ch_l2_sq)

    det_bias = deployed.detector[1].bias.detach().cpu().float()  # [65]
    dustbin_bias = float(det_bias[64].item())
    cell_bias_mean = float(det_bias[:64].mean().item())

    fused_skip_l2: dict[str, float] = {}
    if s2_skip_mode == "dual":
        for name in ("detector_skip", "descriptor_skip"):
            mod = getattr(deployed, name)
            fused_skip_l2[name] = float(mod.weight.detach().cpu().float().norm(p=2).item())

    return {
        "s2_skip_mode": s2_skip_mode,
        "stage1_0_fused_channel_l2": {n: v for n, v in zip(ch_names, ch_l2)},
        "stage1_0_fused_channel_l2_frac": {n: v / ch_l2_sum for n, v in zip(ch_names, ch_l2)},
        "stage1_0_fused_channel_energy_frac": {n: v / ch_l2_sq_sum for n, v in zip(ch_names, ch_l2_sq)},
        "dustbin_bias": dustbin_bias,
        "detector_cell_bias_mean": cell_bias_mean,
        "skip_bn_gamma": skip_bn_gamma,
        "skip_fused_weight_l2": fused_skip_l2,
    }


def training_and_mechanism_summary() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, ckpt_path in (
        ("expF2_30k_rc", CHECKPOINTS["expF2_30k_rc"]),
        ("expH_30k_rc", CHECKPOINTS["expH_30k_rc"]),
        ("expW_30k_rc", CHECKPOINTS["expW_30k_rc"]),
        ("expM_30k_rc", CHECKPOINTS["expM_30k_rc"]),
        ("v4_rc_30k_rc", CHECKPOINTS["v4_rc_30k_rc"]),
        ("v3_100k_rc", CHECKPOINTS["v3_100k_rc"]),
    ):
        run = TRAINING_RUNS[name]
        is_100k = name == "v3_100k_rc"
        expected_steps = 100000 if is_100k else 30000
        entry: dict[str, Any] = {
            "checkpoint": str(ckpt_path.resolve()),
            "stage1_bn_running_var_bnrecal": _stage1_bn_running_var_stats(ckpt_path),
            "weights": _weight_mechanism_stats(ckpt_path),
        }
        if (run / "scalars.jsonl").is_file():
            rows = get_rows(run / "scalars.jsonl")
            if len(rows) >= 1000:
                last1k = rows[-1000:]
                m_vals = [r["loss_match"] for r in last1k if r["loss_match"] is not None]
                entry["last1k"] = {
                    "steps": [last1k[0]["step"], last1k[-1]["step"]],
                    "loss_det": float(np.mean([r["loss_det"] for r in last1k])),
                    "loss_gray": float(np.mean([r["loss_gray"] for r in last1k])),
                    "loss_match": float(np.mean(m_vals)) if m_vals else None,
                    "clip_frequency_final": float(rows[-1]["clip_frequency"]),
                }
            if not is_100k:
                if [r["step"] for r in rows] != list(range(1, expected_steps + 1)):
                    raise RuntimeError(f"{name}: expected {expected_steps} scalar records, got {len(rows)}")
                config = read_json(run / "resolved_config.json")
                overhead = get_rows(run / "overhead.jsonl")
                val_secs = sum(x["seconds"] for r in overhead for x in r["validation"])
                ckpt_secs = sum(x["seconds"] for r in overhead for x in r["checkpoint"])
                upd_secs = sum(r["update_seconds"] for r in rows)
                began = datetime.fromisoformat(read_json(run / "run_manifest.json")["started_utc"])
                ckpt = load_training_checkpoint(ckpt_path)
                elapsed_recal = (datetime.fromisoformat(ckpt["saved_utc"]) - began).total_seconds()
                final_val = read_json(run / "validation/step_030000_bnrecal/summary.json")
                selection = read_json(run / "analysis/summary.json")["best_last_comparison"].get("best_geometry")
                ckpt_raw_path = run / "checkpoint_step_030000.pt"

                traj = {}
                for step in NODES_30K:
                    diag = read_json(run / f"diagnostics/step_{step:06d}/summary.json")
                    row = rows[step - 1]
                    win = rows[step - 500:step]
                    m_win = [r["loss_match"] for r in win if r["loss_match"] is not None]
                    traj_entry: dict[str, Any] = {
                        "loss_det": row["loss_det"],
                        "loss_match": row["loss_match"],
                        "loss_gray": row["loss_gray"],
                        "last500_loss_det": float(np.mean([r["loss_det"] for r in win])),
                        "last500_loss_match": float(np.mean(m_win)) if m_win else None,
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
                            traj_entry[f"last500_{custom_key}"] = float(np.mean([r[custom_key] for r in win]))
                            traj_entry[custom_key] = row[custom_key]
                    traj[step] = traj_entry

                custom_stats: dict[str, Any] = {}
                if "hdr_pair_frac" in rows[0]:
                    custom_stats["hdr_pair_frac_mean"] = float(np.mean([r["hdr_pair_frac"] for r in rows]))
                    custom_stats["hdr_sat_pixel_frac_mean"] = float(np.mean([r["hdr_sat_pixel_frac"] for r in rows]))
                    custom_stats["soft_knee_pixel_frac_mean"] = float(np.mean([r["soft_knee_pixel_frac"] for r in rows]))
                if "wb_randomized_frac" in rows[0]:
                    custom_stats["wb_randomized_frac_mean"] = float(np.mean([r["wb_randomized_frac"] for r in rows]))
                    custom_stats["wb_blue_mean"] = float(np.mean([r["wb_blue_mean"] for r in rows]))
                    custom_stats["wb_blue_p90_mean"] = float(np.mean([r["wb_blue_p90"] for r in rows]))

                entry.update({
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
                    "custom_stats": custom_stats,
                })

        probe_step = 100000 if is_100k else 30000
        probe_path = run / "probes" / f"step_{probe_step:06d}.json"
        if probe_path.is_file():
            pr = read_json(probe_path)
            entry["probe_final"] = {
                "step": probe_step,
                "global_norm": pr["global_norm"],
                "gradient_sum_relative_l2": pr["gradient_sum_relative_l2"],
                "groups": {
                    g: pr["groups"][g]
                    for g in ("s1", "s2", "s3", "detector", "descriptor", "detector_skip", "descriptor_skip", "gray")
                    if g in pr["groups"]
                },
            }
        result[name] = entry
    return result


def prepare_and_eval_best_geometry(
    device: torch.device,
    executor: ProcessPoolExecutor,
) -> dict[str, Any]:
    """Check best_geometry.pt of ablation_v4_rc_30k; if step < 30000, run independent 256-pair BN recal and evaluate vs 30k_bnrecal on COCO-V4N-sym (deploy)."""
    run_dir = TRAINING_RUNS["v4_rc_30k_rc"]
    best_link = run_dir / "best_geometry.pt"
    if not best_link.exists():
        return {"available": False, "reason": "best_geometry.pt not found"}
    best_resolved = best_link.resolve()
    stored = load_training_checkpoint(best_resolved)
    best_step = int(stored["step"])
    info: dict[str, Any] = {
        "available": True,
        "best_geometry_path": str(best_resolved),
        "best_step": best_step,
        "is_final_step": best_step == 30000,
    }
    if best_step >= 30000:
        info["note"] = "best_geometry.pt is step 30000; 30k_bnrecal is already the BN-recalibrated best checkpoint."
        return info

    recal_out = OUTPUT / "best_geometry_bnrecal.pt"
    src_sha = validation.file_digest(best_resolved)
    need_recal = True
    if recal_out.is_file():
        existing = load_training_checkpoint(recal_out)
        if existing.get("source_best_sha256") == src_sha and int(existing.get("step", -1)) == best_step:
            need_recal = False

    if need_recal:
        print(f"Recalibrating BN (256 pairs) for best_geometry.pt (step {best_step})...", flush=True)
        config = stored["config"]
        model = load_student(best_resolved, device)
        generator = PairGenerator(
            CanonELD(config["eld_calibration"]),
            device,
            geometry_preset=str(config.get("geometry_preset", "v2")),
            appearance_noop_prob=float(config.get("appearance_noop_prob", 0.70)),
            input_contract=str(config.get("input_contract", "none")),
            eld_black_level_fix=bool(config.get("eld_black_level_fix", False)),
            hdr_prob=float(config.get("hdr_prob", 0.0)),
            hdr_glare_cap=float(config.get("hdr_glare_cap", 0.0)),
            student_soft_knee=float(config.get("student_soft_knee", 1.0)),
            wb_random_prob=float(config.get("wb_random_prob", 0.0)),
            wb_red_range=config.get("wb_red_range", [1.10, 2.60]),
            wb_blue_range=config.get("wb_blue_range", [1.10, 4.00]),
        )
        paths = training_paths(config)
        recalibrated = recalibrate_bn(model, generator, paths, config, device, num_pairs=256)
        opt = make_optimizer(recalibrated, config)
        payload = build_checkpoint(
            recalibrated,
            opt,
            config,
            best_step,
            stored.get("best", {"det": None, "geometry": None}),
            int(stored.get("clipped_count", 0)),
            validation=stored.get("validation"),
            device=device,
        )
        payload["source_best_path"] = str(best_resolved)
        payload["source_best_sha256"] = src_sha
        save_checkpoint(recal_out, payload)
        del model, recalibrated
        torch.cuda.empty_cache()

    specs = {
        "V4RC_0": {"checkpoint": "v4_rc_30k_rc", "input_contract": "v1"},
        "V4RC_best_raw": {"checkpoint_path": best_resolved, "input_contract": "v1"},
        "V4RC_best_bnrecal": {"checkpoint_path": recal_out, "input_contract": "v1"},
    }
    comps = (
        ("V4RC_best_bnrecal", "V4RC_0"),
        ("V4RC_best_raw", "V4RC_0"),
        ("V4RC_best_bnrecal", "V4RC_best_raw"),
    )
    res = run_coco_eval(
        COCO_SYM_MANIFEST,
        COCO_SYM_CACHE,
        specs,
        comps,
        "coco_v4n_sym",
        device,
        executor,
        modes=("deploy",),
        allow_prev_reuse=False,
    )
    info["best_geometry_bnrecal_path"] = str(recal_out.resolve())
    info["coco_v4n_sym_deploy"] = res["modes"]["deploy"]
    return info


@torch.inference_mode()
def export_and_benchmark_v4rc(
    device: torch.device,
    *,
    warmup: int = 20,
    repeats: int = 200,
) -> dict[str, Any]:
    """Export V4-RC (30k_bnrecal) deployment.pt + deployment.onnx + metadata, verify ORT <= 1e-4, and benchmark latency on GPU 0."""
    from thop import profile
    import onnxruntime as ort

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    v4rc_ckpt = CHECKPOINTS["v4_rc_30k_rc"]

    # 1. Export deployment.pt + metadata.json + export_report.json
    pt_report = export_checkpoint(
        v4rc_ckpt,
        EXPORT_DIR / "deployment.pt",
        cache_root=HP_V4N_CACHE,
        manifest=HP_MANIFEST,
        device=device,
        benchmark_repeats=repeats,
        warmup=warmup,
        overwrite=True,
    )

    # 2. Export deployment.onnx + deployment.onnx.metadata.json + contract_v1.json
    onnx_path = EXPORT_DIR / "deployment.onnx"
    onnx_meta = export_onnx(
        v4rc_ckpt,
        onnx_path,
        input_height=240,
        input_width=320,
        device="cpu",
        validate=True,
        overwrite=True,
    )
    contract_path = EXPORT_DIR / "contract_v1.json"
    contract_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")

    # 3. Verify structure, zero residual BN, no gray nodes, and ORT <= 1e-4 on 480x640 & 1104x1600 + benchmark V4-RC vs F2
    shapes = {
        "480x640_bayer": (1, 4, 240, 320),
        "1104x1600_blackfly": (1, 4, 552, 800),
    }
    models_out: dict[str, Any] = {}
    for label, ckpt_key in (("F2", "expF2_30k_rc"), ("V4RC", "v4_rc_30k_rc")):
        ckpt_path = CHECKPOINTS[ckpt_key]
        raw_model = load_student(ckpt_path, device)
        deployed = raw_model.deploy_copy().to(device=device, dtype=torch.float32).eval()
        structure = assert_deployment_structure(deployed)
        exact_params = sum(p.numel() for p in deployed.parameters())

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

        ort_checks: dict[str, Any] = {}
        if label == "V4RC":
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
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
            "ort_checks": ort_checks,
        }
        del deployed
        torch.cuda.empty_cache()

    v4_struct = models_out["V4RC"]["structure"]
    v4_ort = models_out["V4RC"]["ort_checks"]
    max_ort_err = max(
        max(v["logits_max_abs"], v["descriptors_max_abs"])
        for v in v4_ort.values()
    )
    assert v4_struct["residual_bn_count"] == 0, f"residual BN found: {v4_struct}"
    assert v4_struct["gray_modules"] == [], f"gray modules found: {v4_struct}"
    assert onnx_meta["validation"]["graph"]["checked"], "ONNX graph check did not run"
    assert max_ort_err <= 1e-4, f"ONNX Runtime max_abs {max_ort_err} > 1e-4"

    return {
        "device": torch.cuda.get_device_name(device),
        "fp32": True,
        "tf32": False,
        "export_dir": str(EXPORT_DIR.resolve()),
        "deployment_pt": str((EXPORT_DIR / "deployment.pt").resolve()),
        "deployment_onnx": str(onnx_path.resolve()),
        "deployment_onnx_metadata": str(onnx_path.with_name(onnx_path.name + ".metadata.json").resolve()),
        "contract_v1_json": str(contract_path.resolve()),
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_node_count": int(onnx_meta["validation"]["graph"]["node_count"]),
        "max_ort_abs_error": float(max_ort_err),
        "pt_export_report": {
            "source_checkpoint_sha256": pt_report["source_checkpoint_sha256"],
            "sample_check": pt_report["sample_check"],
            "reload_check": pt_report["reload_check"],
        },
        "models": models_out,
    }


def _pp_entry(paired_block: dict, cond: str, field: str) -> dict[str, Any]:
    st = paired_block[cond][field]
    return {
        "delta_pp": None if st["delta"] is None else st["delta"] * 100.0,
        "ci95_pp": [None if x is None else x * 100.0 for x in st["ci95"]],
    }


def evaluate_go_nogo(
    coco_sym: dict,
    coco_hdr: dict,
    coco_hwb: dict,
    hp_v4n: dict,
    training: dict,
    export_bench: dict,
) -> dict[str, Any]:
    """Evaluate pre-registered V4-100k Go/No-Go gate (§4.2.3) under primary deploy protocol."""
    def _vs(ds: dict, base: str, is_hp: bool = False) -> dict:
        if is_hp:
            return ds["modes"]["deploy"]["all"]["models"]["V4RC_0"]["paired_vs"][base]
        return ds["modes"]["deploy"]["models"]["V4RC_0"]["paired_vs"][base]

    vs_f2 = {
        "coco_sym_noisy": _pp_entry(_vs(coco_sym, "F2_0"), "noisy_mean", "h_auc_5"),
        "coco_sym_clean": _pp_entry(_vs(coco_sym, "F2_0"), "clean", "h_auc_5"),
        "coco_hdr_noisy": _pp_entry(_vs(coco_hdr, "F2_0"), "noisy_mean", "h_auc_5"),
        "coco_hdr_clean": _pp_entry(_vs(coco_hdr, "F2_0"), "clean", "h_auc_5"),
        "coco_highwb_noisy": _pp_entry(_vs(coco_hwb, "F2_0"), "noisy_mean", "h_auc_5"),
        "coco_highwb_clean": _pp_entry(_vs(coco_hwb, "F2_0"), "clean", "h_auc_5"),
        "hp_all_noisy": _pp_entry(_vs(hp_v4n, "F2_0", is_hp=True), "noisy_mean", "m5"),
        "hp_all_clean": _pp_entry(_vs(hp_v4n, "F2_0", is_hp=True), "clean", "m5"),
    }
    vs_v3_100k = {
        "coco_sym_noisy": _pp_entry(_vs(coco_sym, "B0_prime"), "noisy_mean", "h_auc_5"),
        "coco_hdr_noisy": _pp_entry(_vs(coco_hdr, "B0_prime"), "noisy_mean", "h_auc_5"),
        "coco_highwb_noisy": _pp_entry(_vs(coco_hwb, "B0_prime"), "noisy_mean", "h_auc_5"),
        "hp_all_noisy": _pp_entry(_vs(hp_v4n, "B0_prime", is_hp=True), "noisy_mean", "m5"),
    }

    noisy_keys = ("coco_sym_noisy", "coco_hdr_noisy", "coco_highwb_noisy", "hp_all_noisy")
    coco_noisy_keys = ("coco_sym_noisy", "coco_hdr_noisy", "coco_highwb_noisy")

    c1_all4_pos = all(vs_f2[k]["delta_pp"] > 0.0 for k in noisy_keys)
    c1_coco_sig_count = sum(1 for k in coco_noisy_keys if vs_f2[k]["ci95_pp"][0] > 0.0)
    c1_coco_ge2_sig = c1_coco_sig_count >= 2
    c1_no_reg = all(v["delta_pp"] >= -0.25 for v in vs_f2.values())
    cond1_pass = bool(c1_all4_pos and c1_coco_ge2_sig and c1_no_reg)

    cond2_pass = all(vs_v3_100k[k]["delta_pp"] > 0.0 for k in noisy_keys)

    rc_tr = training["v4_rc_30k_rc"]
    s1_conv3_var = rc_tr["stage1_bn_running_var_bnrecal"]["stage1_0_conv3_1"]
    s1_conv3_median = s1_conv3_var["median"]
    s2_gray_grad = rc_tr["probe_final"]["groups"]["s2"]["weighted_gradient_norms"]["gray"]
    v4_struct = export_bench["models"]["V4RC"]["structure"]
    onnx_ok = bool(
        v4_struct["residual_bn_count"] == 0
        and v4_struct["gray_modules"] == []
        and export_bench["max_ort_abs_error"] <= 1e-4
    )
    c3_bn_ok = bool(s1_conv3_median < 0.006)
    c3_grad_ok = bool(s2_gray_grad <= 0.015)
    cond3_pass = bool(c3_bn_ok and c3_grad_ok and onnx_ok)

    go = bool(cond1_pass and cond2_pass and cond3_pass)
    return {
        "decision": "GO_FOR_V4_100K" if go else "NO_GO",
        "go_for_100k": go,
        "protocol": "deploy (Contract V1, threshold=0.0005, max_points=1024, lowe_ratio=0.9)",
        "condition_1_multi_domain_synergy": {
            "passed": cond1_pass,
            "all_4_noisy_positive": c1_all4_pos,
            "coco_ci95_lower_gt_0_count": c1_coco_sig_count,
            "coco_at_least_2_ci95_gt_0": c1_coco_ge2_sig,
            "no_regression_worse_than_neg0p25pp": c1_no_reg,
            "vs_F2_0_pp": vs_f2,
        },
        "condition_2_beat_v3_100k": {
            "passed": cond2_pass,
            "vs_B0_prime_pp": vs_v3_100k,
        },
        "condition_3_stability_and_fusion": {
            "passed": cond3_pass,
            "stage1_0_conv3_1_running_var_median": s1_conv3_median,
            "stage1_0_conv3_1_running_var_mean": s1_conv3_var["mean"],
            "stage1_0_conv3_1_lt_0p006": c3_bn_ok,
            "probe_30k_s2_gray_grad": s2_gray_grad,
            "probe_30k_s2_gray_grad_le_0p015": c3_grad_ok,
            "onnx_fusion_equiv_passed": onnx_ok,
            "max_ort_abs_error": export_bench["max_ort_abs_error"],
        },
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
    coco_sym = summary["coco_v4n_sym"]
    coco_hdr = summary["coco_v4n_hdr"]
    coco_hwb = summary["coco_v4n_highwb"]
    hp_v4n = summary["hpatches_v4n"]
    go = summary["go_nogo"]
    tr = summary["training"]
    eb = summary["export_and_benchmark"]
    best_check = summary["best_geometry_check"]

    lines: list[str] = [
        "# RawFeat V4 Step 7（路线 A）报告：组合候选 `V4-RC` 30k 集成验证 + 部署对齐协议全量评测",
        "",
        f"**V4-100k 放行判定：`{go['decision']}`**",
        "",
        "组合候选 `Exp V4-RC`（`F2 + M (dual S2→S3 skip) + H_refined (hdr_prob=0.30, hdr_glare_cap=2.5, soft_knee=0.35) + W_moderated (wb_random_prob=0.35)`）在空闲 `GPU 0`（RTX 5090 32GB）上单进程独占跑满 `30,000` updates + `256`-pair BN 重校准，且训中验证与 `best_geometry.pt` 选优直接采用部署对齐协议（`Contract V1 + threshold=0.0005 + max_points=1024 + lowe_ratio=0.9`）。",
        "所有评测严格 FP32（禁 TF32），`subpixel=\"none\"`，`cv2.USAC_MAGSAC`（3.0 px, 10000 iters, conf=0.999），5,000 次配对 Bootstrap（seed=20261007）。",
        "",
        "## 1. `V4-100k` 预注册 Go/No-Go 准入判定（主协议 `deploy: threshold=0.0005, lowe_ratio=0.9`）",
        "",
    ]

    c1 = go["condition_1_multi_domain_synergy"]
    c2 = go["condition_2_beat_v3_100k"]
    c3 = go["condition_3_stability_and_fusion"]
    lines.extend(md_table(
        ["门禁条件", "判定项", "实测值", "结果"],
        [
            ["条件 1：多域协同", "4 大基准 Noisy Mean 均 `V4RC_0 > F2_0`", ", ".join(f"{k}={c1['vs_F2_0_pp'][k]['delta_pp']:+.3f}pp" for k in ("coco_sym_noisy", "coco_hdr_noisy", "coco_highwb_noisy", "hp_all_noisy")), "PASS" if c1["all_4_noisy_positive"] else "FAIL"],
            ["条件 1：多域协同", "3 个 COCO 目标域至少 2 个 95% CI 下界 > 0", f"{c1['coco_ci95_lower_gt_0_count']}/3 (" + ", ".join(f"{k}:[{c1['vs_F2_0_pp'][k]['ci95_pp'][0]:+.3f},{c1['vs_F2_0_pp'][k]['ci95_pp'][1]:+.3f}]" for k in ("coco_sym_noisy", "coco_hdr_noisy", "coco_highwb_noisy")) + ")", "PASS" if c1["coco_at_least_2_ci95_gt_0"] else "FAIL"],
            ["条件 1：多域协同", "4 基准 Clean & Noisy Mean 无 > -0.25 pp 回退", f"min Δ = {min(v['delta_pp'] for v in c1['vs_F2_0_pp'].values()):+.3f} pp", "PASS" if c1["no_regression_worse_than_neg0p25pp"] else "FAIL"],
            ["条件 2：30k 超 V3-100k", "4 基准 Noisy Mean 均 `V4RC_0 > B0_prime`", ", ".join(f"{k}={c2['vs_B0_prime_pp'][k]['delta_pp']:+.3f}pp" for k in ("coco_sym_noisy", "coco_hdr_noisy", "coco_highwb_noisy", "hp_all_noisy")), "PASS" if c2["passed"] else "FAIL"],
            ["条件 3：稳定与融合", "`stage1.0.conv3.1.running_var` 中位数 < 0.006", f"median={c3['stage1_0_conv3_1_running_var_median']:.6f} (mean={c3['stage1_0_conv3_1_running_var_mean']:.6f})", "PASS" if c3["stage1_0_conv3_1_lt_0p006"] else "FAIL"],
            ["条件 3：稳定与融合", "30k Probe `S2 |g_gray| <= 0.015`", f"{c3['probe_30k_s2_gray_grad']:.6f}", "PASS" if c3["probe_30k_s2_gray_grad_le_0p015"] else "FAIL"],
            ["条件 3：稳定与融合", "ONNX 融合等价（0 BN / 无 gray / ORT <= 1e-4）", f"max_abs={c3['max_ort_abs_error']:.2e}", "PASS" if c3["onnx_fusion_equiv_passed"] else "FAIL"],
            ["**总判定**", "**V4-100k 放行门禁**", f"**{go['decision']}**", "**GO**" if go["go_for_100k"] else "**NO-GO**"],
        ],
    ))

    # 2. Main comparison tables across deploy / top1024 / default
    lines.extend(["## 2. 四评测集三协议总对比（Contract V1 部署，单位：% / pp）", ""])
    model_order_main = ("V4RC_0", "F2_0", "M_0", "H_0", "W_0", "B0", "B0_prime")
    for sel_name, title_note in (
        ("deploy", "主协议 `deploy`：`threshold=0.0005, max_points=1024, lowe_ratio=0.9`"),
        ("top1024", "对照协议 `top1024`：`threshold=-inf, max_points=1024, lowe_ratio=None`"),
        ("default", "历史协议 `default`：`threshold=0.005, max_points=1024, lowe_ratio=None`"),
    ):
        lines.extend([f"### 2.{1 if sel_name == 'deploy' else (2 if sel_name == 'top1024' else 3)} {title_note}（括号内为相对 `F2_0` 差值与 95% CI）", ""])
        rows_4ds = []
        for m in model_order_main:
            def _val_d(ds, cond, field, is_hp=False, ref="F2_0"):
                node = ds["modes"][sel_name]["all"]["models"][m] if is_hp else ds["modes"][sel_name]["models"][m]
                v = node["buckets"][cond][field]
                txt = fmt(v, 100)
                if m != ref and ref in node.get("paired_vs", {}):
                    st = node["paired_vs"][ref][cond][field]
                    txt += f" ({fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}])"
                return txt
            rows_4ds.append([
                f"**{m}**" if m == "V4RC_0" else m,
                _val_d(coco_sym, "noisy_mean", "h_auc_5"),
                _val_d(coco_sym, "clean", "h_auc_5"),
                _val_d(coco_hdr, "noisy_mean", "h_auc_5"),
                _val_d(coco_hwb, "noisy_mean", "h_auc_5"),
                _val_d(hp_v4n, "noisy_mean", "m5", is_hp=True),
                _val_d(hp_v4n, "clean", "m5", is_hp=True),
            ])
        lines.extend(md_table(
            ["模型", "COCO-sym 含噪@5", "COCO-sym Clean@5", "COCO-HDR 含噪@5", "COCO-HighWB 含噪@5", "HPatches All 含噪 M@5", "HPatches All Clean M@5"],
            rows_4ds,
        ))

    # V4RC_0 direct pairwise table vs every reference under deploy
    lines.extend(["### 2.4 `V4RC_0` 相对各对照模型配对差值汇总（`deploy` 主协议，5-Ratio Noisy Mean，单位：pp）", ""])
    pair_rows = []
    for base in ("F2_0", "B0_prime", "M_0", "H_0", "W_0", "B0"):
        def _pair_cell(ds, field, is_hp=False):
            st = (
                ds["modes"]["deploy"]["all"]["models"]["V4RC_0"]["paired_vs"][base]["noisy_mean"][field]
                if is_hp
                else ds["modes"]["deploy"]["models"]["V4RC_0"]["paired_vs"][base]["noisy_mean"][field]
            )
            return f"{fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}]"
        pair_rows.append([
            f"`V4RC_0 − {base}`",
            _pair_cell(coco_sym, "h_auc_5"),
            _pair_cell(coco_hdr, "h_auc_5"),
            _pair_cell(coco_hwb, "h_auc_5"),
            _pair_cell(hp_v4n, "m5", is_hp=True),
        ])
    lines.extend(md_table(
        ["配对比较", "COCO-V4N-sym @5", "COCO-V4N-HDR @5", "COCO-V4N-HighWB @5", "HPatches-V4N All M@5"],
        pair_rows,
    ))

    # Oracle gap & best_geometry check
    lines.extend(["### 2.5 特权 Oracle 差距（`COCO-V4N-sym`）与 `best_geometry.pt` 核验", ""])
    og_rows = []
    for sel_name in ("deploy", "top1024", "default"):
        m_node = coco_sym["modes"][sel_name]["models"]
        for oracle_m, dep_m in (("V4RC_1", "V4RC_0"), ("F2_1", "F2_0"), ("M_1", "M_0")):
            st = m_node[oracle_m]["paired_vs"][dep_m]["noisy_mean"]["h_auc_5"]
            og_rows.append([
                sel_name,
                f"{oracle_m} − {dep_m}",
                fmt(m_node[oracle_m]["buckets"]["noisy_mean"]["h_auc_5"], 100),
                fmt(m_node[dep_m]["buckets"]["noisy_mean"]["h_auc_5"], 100),
                f"{fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}]",
            ])
    lines.extend(md_table(["协议", "Oracle 对比", "Oracle @5 (%)", "Contract V1 @5 (%)", "Δ [95% CI] (pp)"], og_rows))

    if best_check.get("available"):
        if best_check.get("is_final_step"):
            lines.extend([f"- `best_geometry.pt` 对应步数为 `step {best_check['best_step']}`（即终态步），`30k_bnrecal` 即为最佳检查点的 BN 重校准版。", ""])
        else:
            bm = best_check["coco_v4n_sym_deploy"]["models"]
            st_recal = bm["V4RC_best_bnrecal"]["paired_vs"]["V4RC_0"]["noisy_mean"]["h_auc_5"]
            st_raw = bm["V4RC_best_raw"]["paired_vs"]["V4RC_0"]["noisy_mean"]["h_auc_5"]
            lines.extend([
                f"- `best_geometry.pt` 对应步数为 `step {best_check['best_step']}`（独立 256-pair BN 重校准已保存至 `{best_check['best_geometry_bnrecal_path']}`）：",
                f"  - `V4RC_0 (30k_bnrecal)` COCO-sym deploy Noisy Mean @5 = `{fmt(bm['V4RC_0']['buckets']['noisy_mean']['h_auc_5'], 100)}%`",
                f"  - `V4RC_best_bnrecal (step {best_check['best_step']})` = `{fmt(bm['V4RC_best_bnrecal']['buckets']['noisy_mean']['h_auc_5'], 100)}%`（vs `30k_bnrecal`: `{fmt(st_recal['delta'], 100, True)} [{fmt(st_recal['ci95'][0], 100, True)}, {fmt(st_recal['ci95'][1], 100, True)}]` pp）",
                f"  - `V4RC_best_raw (step {best_check['best_step']})` = `{fmt(bm['V4RC_best_raw']['buckets']['noisy_mean']['h_auc_5'], 100)}%`（vs `30k_bnrecal`: `{fmt(st_raw['delta'], 100, True)} [{fmt(st_raw['ci95'][0], 100, True)}, {fmt(st_raw['ci95'][1], 100, True)}]` pp）",
                "",
            ])

    # 3. Per-bucket breakdown under deploy (primary), plus top1024 & default
    sym_order = ("V4RC_0", "F2_0", "M_0", "H_0", "W_0", "B0", "B0_prime", "V4RC_1", "F2_1", "M_1")
    std_order = ("V4RC_0", "F2_0", "M_0", "H_0", "W_0", "B0", "B0_prime")
    lines.extend(["## 3. 逐噪声倍率完整分档表", ""])
    for sel_name in ("deploy", "top1024", "default"):
        lines.extend([
            f"### 3.{sel_name}.1 COCO-V4N-sym（`{sel_name}`，相对 `F2_0`）", "",
            *coco_table(coco_sym["modes"][sel_name], sym_order, "F2_0"),
            f"### 3.{sel_name}.2 COCO-V4N-HDR（`{sel_name}`，相对 `F2_0`）", "",
            *coco_table(coco_hdr["modes"][sel_name], std_order, "F2_0"),
            f"### 3.{sel_name}.3 COCO-V4N-HighWB（`{sel_name}`，相对 `F2_0`）", "",
            *coco_table(coco_hwb["modes"][sel_name], std_order, "F2_0"),
            f"### 3.{sel_name}.4 HPatches-V4N All（`{sel_name}`，相对 `F2_0`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["all"], std_order, "F2_0"),
            f"### 3.{sel_name}.4b HPatches-V4N Viewpoint（`{sel_name}`，相对 `F2_0`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["viewpoint"], std_order, "F2_0"),
            f"### 3.{sel_name}.4c HPatches-V4N Illumination（`{sel_name}`，相对 `F2_0`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["illumination"], std_order, "F2_0"),
        ])

    # 4. Mechanism & health check (§4.2.1)
    lines.extend(["## 4. 权重机理、损失健康度与梯度探针核验（§4.2.1）", ""])
    mech_order = ("expF2_30k_rc", "expH_30k_rc", "expW_30k_rc", "expM_30k_rc", "v4_rc_30k_rc", "v3_100k_rc")
    mech_labels = {
        "expF2_30k_rc": "F2 (30k)",
        "expH_30k_rc": "ExpH (30k)",
        "expW_30k_rc": "ExpW (30k)",
        "expM_30k_rc": "ExpM (30k)",
        "v4_rc_30k_rc": "**V4-RC (30k)**",
        "v3_100k_rc": "V3-100k",
    }
    m1_rows = []
    for k in mech_order:
        info = tr[k]
        l1k = info.get("last1k", {})
        bn_v = info["stage1_bn_running_var_bnrecal"]["stage1_0_conv3_1"]
        pf = info.get("probe_final")
        s1g = pf["groups"]["s1"]["weighted_gradient_norms"] if pf and "s1" in pf["groups"] else None
        s2g = pf["groups"]["s2"]["weighted_gradient_norms"] if pf and "s2" in pf["groups"] else None
        m1_rows.append([
            mech_labels[k],
            fmt(l1k.get("loss_det")),
            fmt(l1k.get("loss_gray")),
            fmt(l1k.get("loss_match")),
            f"{bn_v['median']:.6f} / {bn_v['mean']:.6f}" if bn_v else "—",
            f"det={fmt(s1g['det'])}, match={fmt(s1g['match'])}, gray={fmt(s1g['gray'])}" if s1g else "—",
            f"det={fmt(s2g['det'])}, match={fmt(s2g['match'])}, gray={fmt(s2g['gray'])}" if s2g else "—",
        ])
    lines.extend(md_table(
        ["模型", "末1k loss_det", "末1k loss_gray", "末1k loss_match", "`stage1.0.conv3.1.running_var` med/mean", "末步 Probe S1 `|g|`", "末步 Probe S2 `|g|`"],
        m1_rows,
    ))

    m2_rows = []
    for k in mech_order:
        w = tr[k]["weights"]
        cf = w["stage1_0_fused_channel_l2_frac"]
        sg = w["skip_bn_gamma"]
        sl2 = w["skip_fused_weight_l2"]
        det_skip_str = f"|γ|={sg['detector_skip']['abs_mean']:.4f}, L2={sl2['detector_skip']:.3f}" if "detector_skip" in sg else "—"
        desc_skip_str = f"|γ|={sg['descriptor_skip']['abs_mean']:.4f}, L2={sl2['descriptor_skip']:.3f}" if "descriptor_skip" in sg else "—"
        m2_rows.append([
            mech_labels[k],
            f"{cf['R']*100:.2f} / {cf['Gr']*100:.2f} / {cf['Gb']*100:.2f} / {cf['B']*100:.2f}",
            f"{w['dustbin_bias']:+.4f}",
            det_skip_str,
            desc_skip_str,
        ])
    lines.extend(md_table(
        ["模型", "融合 `stage1[0]` 四通道 `[R/Gr/Gb/B]` L2 占比 %", "`dustbin_bias`", "`detector_skip` (BN |γ|, 融合 L2)", "`descriptor_skip` (BN |γ|, 融合 L2)"],
        m2_rows,
    ))

    # V4-RC training stats summary
    rc_tr = tr["v4_rc_30k_rc"]
    rc_cs = rc_tr.get("custom_stats", {})
    lines.extend([
        "### 4.1 `V4-RC` 训练动态统计",
        "",
        f"- 计时总耗时：`{rc_tr['recorded_seconds_minimum']/3600:.2f} h`（`mean={rc_tr['mean_update_seconds']:.3f} s/step`, `median={rc_tr['median_update_seconds']:.3f} s/step`, 终态裁剪率 `{rc_tr['clip_rate']*100:.2f}%`, 单进程峰值显存 `{rc_tr['max_memory_mib']:.1f} MiB`）。",
        f"- 在线增强全程均值：`hdr_pair_frac={rc_cs.get('hdr_pair_frac_mean', 0):.4f}`，`hdr_sat_pixel_frac={rc_cs.get('hdr_sat_pixel_frac_mean', 0)*100:.3f}%`，`soft_knee_pixel_frac={rc_cs.get('soft_knee_pixel_frac_mean', 0)*100:.2f}%`，`wb_randomized_frac={rc_cs.get('wb_randomized_frac_mean', 0):.4f}`，`wb_blue_mean={rc_cs.get('wb_blue_mean', 0):.3f}`，`wb_blue_p90={rc_cs.get('wb_blue_p90_mean', 0):.3f}`。",
        "",
    ])

    # 5. Deployment export & latency (§4.2.2)
    lines.extend(["## 5. `V4-RC` 部署导出与延迟实测（空闲 GPU 0 FP32，§4.2.2）", ""])
    f2_b = eb["models"]["F2"]
    rc_b = eb["models"]["V4RC"]
    lat_rows = []
    for shape_name, label in (("480x640_bayer", "1×4×240×320 (480×640 Bayer)"), ("1104x1600_blackfly", "1×4×552×800 (1104×1600 Blackfly)")):
        sf2 = f2_b["shapes"][shape_name]
        src = rc_b["shapes"][shape_name]
        ort_c = rc_b["ort_checks"][shape_name]
        lat_rows.append([
            label,
            f"{rc_b['parameters']:,} (vs F2 {f2_b['parameters']:,})",
            f"{src['gmacs']:.3f} (vs F2 {sf2['gmacs']:.3f})",
            f"{src['median_ms']:.3f} (vs F2 {sf2['median_ms']:.3f})",
            f"{src['mean_ms']:.3f} (p10={src['p10_ms']:.3f}, p90={src['p90_ms']:.3f})",
            f"logits {ort_c['logits_max_abs']:.2e}, desc {ort_c['descriptors_max_abs']:.2e}",
        ])
    lines.extend(md_table(
        ["输入尺度", "融合参数量", "GMACs", "中位数延迟 ms (20+200)", "均值延迟 ms", "PyTorch vs ORT 最大绝对误差"],
        lat_rows,
    ))
    lines.extend([
        f"- 融合等价与结构校验：残留 `BatchNorm2d` 数=`{rc_b['structure']['residual_bn_count']}`，`gray` 模块数=`{len(rc_b['structure']['gray_modules'])}`，`deploy_copy()` max_abs: logits=`{rc_b['fusion_max_abs']['logits']:.2e}`, desc=`{rc_b['fusion_max_abs']['descriptors']:.2e}`；ONNX 节点数=`{eb['onnx_node_count']}`，大小=`{eb['onnx_size_bytes']/1e6:.2f} MB`。",
        "",
    ])

    # 6. Artifacts
    lines.extend(["## 6. 交付产物路径", ""])
    if launch:
        sm = launch.get("smoke_test", {})
        fm = launch.get("formal_training", {})
        lines.extend([
            f"- 50 步冒烟测试：显存峰值 `{sm.get('gpu0_peak_used_mib', 'N/A')} MiB`，耗时 `{sm.get('wall_seconds', 'N/A')} s`。",
            f"- 30k 正式训练：显存峰值 `{fm.get('gpu0_peak_used_mib', 'N/A')} MiB`，墙钟总耗时 `{fm.get('wall_hours', 'N/A')} h`。",
        ])
    lines.extend([
        f"- 报告：`{(OUTPUT / 'report.md').resolve()}`",
        f"- 汇总 JSON：`{(OUTPUT / 'summary.json').resolve()}`",
        f"- GPU 启动记录：`{(OUTPUT / 'launch.json').resolve()}`",
        f"- `V4-RC` 30k 权重：`{CHECKPOINTS['v4_rc_30k_rc'].resolve()}`",
        f"- `V4-RC` 部署导出：`{eb['deployment_pt']}` / `{eb['deployment_onnx']}` / `{eb['deployment_onnx_metadata']}`",
        f"- 配置文件：`{Path('configs/ablation_v4_rc_30k.yaml').resolve()}`、`{Path('configs/formal_v4.yaml').resolve()}`",
        f"- 单元测试：`{Path('tests/test_v4_step7.py').resolve()}`、`{(OUTPUT / 'pytest_final.log').resolve()}`",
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
        "V4RC_0": {"checkpoint": "v4_rc_30k_rc", "input_contract": "v1"},
        "F2_0": {"checkpoint": "expF2_30k_rc", "input_contract": "v1"},
        "H_0": {"checkpoint": "expH_30k_rc", "input_contract": "v1"},
        "W_0": {"checkpoint": "expW_30k_rc", "input_contract": "v1"},
        "M_0": {"checkpoint": "expM_30k_rc", "input_contract": "v1"},
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
    }
    sym_specs = {
        **std_specs,
        "V4RC_1": {"checkpoint": "v4_rc_30k_rc", "oracle_rescale": True},
        "F2_1": {"checkpoint": "expF2_30k_rc", "oracle_rescale": True},
        "M_1": {"checkpoint": "expM_30k_rc", "oracle_rescale": True},
    }
    std_comps = (
        ("V4RC_0", "F2_0"),
        ("V4RC_0", "B0_prime"),
        ("V4RC_0", "M_0"),
        ("V4RC_0", "H_0"),
        ("V4RC_0", "W_0"),
        ("V4RC_0", "B0"),
        ("H_0", "F2_0"),
        ("W_0", "F2_0"),
        ("M_0", "F2_0"),
        ("B0", "F2_0"),
        ("B0_prime", "F2_0"),
        ("F2_0", "B0_prime"),
        ("H_0", "B0_prime"),
        ("W_0", "B0_prime"),
        ("M_0", "B0_prime"),
        ("B0", "B0_prime"),
    )
    sym_comps = (
        *std_comps,
        ("V4RC_1", "V4RC_0"),
        ("F2_1", "F2_0"),
        ("M_1", "M_0"),
        ("V4RC_1", "F2_1"),
        ("V4RC_1", "M_1"),
        ("V4RC_1", "F2_0"),
    )

    try:
        print("Summarizing training dynamics, weight mechanisms, and 30k probes...", flush=True)
        tr_summary = training_and_mechanism_summary()

        print("Evaluating COCO-V4N-sym (deploy / top1024 / default)...", flush=True)
        coco_sym = run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, sym_specs, sym_comps, "coco_v4n_sym", device, executor)

        print("Checking best_geometry.pt on COCO-V4N-sym (deploy)...", flush=True)
        best_check = prepare_and_eval_best_geometry(device, executor)

        print("Evaluating HPatches-V4N (deploy / top1024 / default)...", flush=True)
        hp_v4n = run_hpatches_eval(HP_V4N_CACHE, std_specs, std_comps, "hpatches_v4n", device, executor)

        print("Evaluating COCO-V4N-HDR (deploy / top1024 / default)...", flush=True)
        coco_hdr = run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, std_specs, std_comps, "coco_v4n_hdr", device, executor)

        print("Evaluating COCO-V4N-HighWB (deploy / top1024 / default)...", flush=True)
        coco_hwb = run_coco_eval(COCO_SYM_MANIFEST, COCO_HIGHWB_CACHE, std_specs, std_comps, "coco_v4n_highwb", device, executor)
    finally:
        executor.shutdown(wait=True)

    print("Exporting V4-RC deployment artifacts and benchmarking FP32 latency on idle GPU 0...", flush=True)
    export_bench = export_and_benchmark_v4rc(device, warmup=20, repeats=200)

    go_nogo = evaluate_go_nogo(coco_sym, coco_hdr, coco_hwb, hp_v4n, tr_summary, export_bench)
    print(f"V4-100k Go/No-Go verdict: {json.dumps(go_nogo, indent=2)}", flush=True)

    summary = {
        "fp32": True,
        "tf32": False,
        "selection_modes": {
            k: {
                "threshold": None if not np.isfinite(v["threshold"]) else v["threshold"],
                "max_points": v["max_points"],
                "lowe_ratio": v["lowe_ratio"],
            }
            for k, v in SELECTION_MODES.items()
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
            "coco_unit": "source_image",
            "hpatches_unit": "sequence",
        },
        "homography": {"method": "USAC_MAGSAC", "threshold_px": 3.0, "max_iters": 10000, "confidence": 0.999},
        "go_nogo": go_nogo,
        "export_and_benchmark": export_bench,
        "best_geometry_check": best_check,
        "training": tr_summary,
        "coco_v4n_sym": coco_sym,
        "coco_v4n_hdr": coco_hdr,
        "coco_v4n_highwb": coco_hwb,
        "hpatches_v4n": hp_v4n,
    }
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Step 7 evaluation complete: {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
