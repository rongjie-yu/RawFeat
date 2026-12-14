"""Evaluate RawFeat V4 100k formal training across 4 benchmarks x 3 protocols, audit 100k dynamics, export deployment, and benchmark FP32 latency."""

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
STEP7_DIR = PREP / "step7"
OUTPUT = PREP / "formal_v4"
EVAL_DIR = OUTPUT / "eval"
DEPLOY_DIR = ROOT / "deployment" / "v4" / "step100000_bnrecal"

COCO_SYM_MANIFEST = Path("manifests/coco_val2017_seed2027_sym.json")
COCO_SYM_CACHE = ROOT / "validation_cache_v4n_sym"
COCO_HDR_CACHE = ROOT / "validation_cache_v4n_hdr"
COCO_HIGHWB_CACHE = ROOT / "validation_cache_v4n_highwb"
HP_MANIFEST = Path("manifests/hpatches_synthetic_raw_v1.json")
HP_V4N_CACHE = ROOT / "hpatches_synthetic_raw_v4n/cache_full"

FORMAL_V4_RUN = ROOT / "formal_v4_100k"

CHECKPOINTS = {
    "v4_100k_rc": FORMAL_V4_RUN / "checkpoint_step_100000_bnrecal.pt",
    "v4_100k_raw": FORMAL_V4_RUN / "checkpoint_step_100000.pt",
    "v4_rc_30k_rc": ROOT / "ablation_v4_rc_30k/checkpoint_step_030000_bnrecal.pt",
    "expF2_30k_rc": ROOT / "ablation_v4_expF2_noisefix_tied_30k/checkpoint_step_030000_bnrecal.pt",
    "expH_30k_rc": ROOT / "ablation_v4_expH_hdr_knee_30k/checkpoint_step_030000_bnrecal.pt",
    "expW_30k_rc": ROOT / "ablation_v4_expW_wb_30k/checkpoint_step_030000_bnrecal.pt",
    "expM_30k_rc": ROOT / "ablation_v4_expM_s2skip_30k/checkpoint_step_030000_bnrecal.pt",
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k/checkpoint_step_030000_bnrecal.pt",
    "v3_100k_rc": Path("weights/v3/checkpoint_step_100000_bnrecal.pt"),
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
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = hpatches.BOOTSTRAP_SEED
VALID_HP = np.ones((hpatches.HPATCHES_HEIGHT, hpatches.HPATCHES_WIDTH), dtype=bool)
KEY_NODES_100K = (25000, 28000, 32000, 50000, 75000, 100000)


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
    rows_by_mode: dict[str, dict[str, list[dict]]] = {sel: {} for sel in SELECTION_MODES}
    inputs_by_mode: dict[str, dict[str, str]] = {sel: {} for sel in SELECTION_MODES}
    t_all = perf_counter()

    for combo_name, spec in specs.items():
        ckpt_path = spec["checkpoint_path"] if "checkpoint_path" in spec else CHECKPOINTS[spec["checkpoint"]]
        ckpt_sha = validation.file_digest(ckpt_path)

        use_dirs: dict[str, Path] = {}
        missing_modes: list[str] = []
        for sel in SELECTION_MODES:
            own_dir = EVAL_DIR / tag / sel / combo_name
            if _valid_coco_mode_cached(own_dir, sel, digest, expected_count, ckpt_sha):
                use_dirs[sel] = own_dir
                continue
            candidates = [STEP7_DIR / "eval" / tag / sel / combo_name]
            if sel in ("default", "top1024"):
                candidates.append(STEP6_DIR / "eval" / tag / sel / combo_name)
                if tag != "coco_v4n_highwb":
                    candidates.append(STEP5_DIR / "eval" / tag / sel / combo_name)
            reused = None
            for cand in candidates:
                if _valid_coco_mode_cached(cand, sel, digest, expected_count, ckpt_sha):
                    reused = cand
                    break
            if reused is not None:
                use_dirs[sel] = reused
                print(f"COCO {tag} {combo_name} [{sel}]: reusing verified {reused.parents[3].name} cache", flush=True)
            else:
                use_dirs[sel] = own_dir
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

        for sel in SELECTION_MODES:
            pp = use_dirs[sel] / "per_pair.jsonl"
            rows_by_mode[sel][combo_name] = get_rows(pp)
            inputs_by_mode[sel][combo_name] = str(pp.resolve())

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

    return {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": digest,
        "cache": str(cache_dir.resolve()),
        "elapsed_seconds": perf_counter() - t_all,
        "modes": out_modes,
    }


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

    cand_own = raw_dir / f"{combo_name}_{manifest_digest[:12]}.jsonl"
    prev_cands = [
        STEP7_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl",
        STEP7_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}_deploy.jsonl",
        STEP6_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl",
        STEP5_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl",
        STEP4_DIR / "eval" / "hpatches_v4n" / "hpatches_raw" / f"{combo_name}_{manifest_digest[:12]}.jsonl",
    ]

    found_rows: dict[str, list[dict]] = {}
    found_paths: dict[str, str] = {}
    missing_modes: list[str] = []
    for sel_name in SELECTION_MODES:
        matched = None
        for cand in [cand_own, *prev_cands]:
            sel_rows = _extract_valid_hp_mode_rows(cand, sel_name, ckpt_sha, manifest_digest, full_protocol)
            if sel_rows is not None:
                found_rows[sel_name] = sel_rows
                found_paths[sel_name] = str(cand.resolve())
                if cand != cand_own:
                    print(f"HPatches {combo_name} [{sel_name}]: reusing verified {cand.parents[3].name} jsonl", flush=True)
                matched = cand
                break
        if matched is None:
            missing_modes.append(sel_name)

    if missing_modes:
        model = load_student(ckpt_path, device)
        use_contract = spec.get("input_contract") == "v1"
        oracle_rescale = bool(spec.get("oracle_rescale", False))

        cand_own.parent.mkdir(parents=True, exist_ok=True)
        tmp = cand_own.with_suffix(".tmp")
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
        tmp.replace(cand_own)
        for sel_name in missing_modes:
            found_rows[sel_name] = new_rows_by_mode[sel_name]
            found_paths[sel_name] = str(cand_own.resolve())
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


def prepare_best_geometry_recal(device: torch.device) -> dict[str, Any]:
    """If best_geometry.pt points to step < 100000, build independent 512-pair BN recalibrated copy."""
    best_link = FORMAL_V4_RUN / "best_geometry.pt"
    if not best_link.exists():
        return {"available": False, "reason": "best_geometry.pt not found"}
    best_resolved = best_link.resolve()
    stored = load_training_checkpoint(best_resolved)
    best_step = int(stored["step"])
    info: dict[str, Any] = {
        "available": True,
        "best_geometry_path": str(best_resolved),
        "best_step": best_step,
        "is_final_step": best_step == 100000,
    }
    if best_step >= 100000:
        info["note"] = "best_geometry.pt is step 100000; identical to V4_100k_0 (100k_bnrecal)."
        return info

    recal_out = OUTPUT / "best_geometry_bnrecal.pt"
    src_sha = validation.file_digest(best_resolved)
    need_recal = True
    if recal_out.is_file():
        existing = load_training_checkpoint(recal_out)
        if existing.get("source_best_sha256") == src_sha and int(existing.get("step", -1)) == best_step:
            need_recal = False

    if need_recal:
        print(f"Recalibrating BN (512 pairs) for best_geometry.pt (step {best_step})...", flush=True)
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
        recalibrated = recalibrate_bn(model, generator, paths, config, device, num_pairs=512)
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

    info["best_geometry_bnrecal_path"] = str(recal_out.resolve())
    return info


def _bn_running_var_drift(raw_ckpt: Path, recal_ckpt: Path) -> dict[str, Any]:
    raw_sd = load_training_checkpoint(raw_ckpt)["student"]
    rec_sd = load_training_checkpoint(recal_ckpt)["student"]
    per_layer = {}
    all_rel = []
    worst_layer = None
    worst_rel = -1.0
    for k, v_raw in raw_sd.items():
        if k.endswith(".running_var") and k in rec_sd:
            a = v_raw.detach().cpu().float().numpy()
            b = rec_sd[k].detach().cpu().float().numpy()
            rel = np.abs(b - a) / (np.abs(a) + 1e-12)
            all_rel.append(rel)
            layer_med = float(np.median(rel))
            layer_max = float(np.max(rel))
            per_layer[k] = {
                "raw_median": float(np.median(a)),
                "recal_median": float(np.median(b)),
                "raw_mean": float(np.mean(a)),
                "recal_mean": float(np.mean(b)),
                "rel_drift_median": layer_med,
                "rel_drift_max": layer_max,
            }
            if layer_med > worst_rel:
                worst_rel = layer_med
                worst_layer = k
    flat = np.concatenate(all_rel) if all_rel else np.array([], dtype=np.float64)
    return {
        "overall_rel_drift_median": float(np.median(flat)) if len(flat) else None,
        "overall_rel_drift_p90": float(np.quantile(flat, 0.90)) if len(flat) else None,
        "overall_rel_drift_max": float(np.max(flat)) if len(flat) else None,
        "max_layer_median_drift_name": worst_layer,
        "max_layer_median_drift_value": worst_rel if worst_layer else None,
        "stage1_0_conv3_1": per_layer.get("stage1.0.conv3.1.running_var"),
        "per_layer": per_layer,
    }


def _weight_mechanism_stats(ckpt_path: Path) -> dict[str, Any]:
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
    w0 = deployed.stage1[0].fused.weight.detach().cpu().float()
    ch_names = ("R", "Gr", "Gb", "B")
    ch_l2 = [float(w0[:, c].norm(p=2).item()) for c in range(4)]
    ch_l2_sum = sum(ch_l2)
    ch_l2_sq = [x * x for x in ch_l2]
    ch_l2_sq_sum = sum(ch_l2_sq)

    det_bias = deployed.detector[1].bias.detach().cpu().float()
    fused_skip_l2: dict[str, float] = {}
    if s2_skip_mode == "dual":
        for name in ("detector_skip", "descriptor_skip"):
            fused_skip_l2[name] = float(getattr(deployed, name).weight.detach().cpu().float().norm(p=2).item())

    return {
        "s2_skip_mode": s2_skip_mode,
        "stage1_0_fused_channel_l2": {n: v for n, v in zip(ch_names, ch_l2)},
        "stage1_0_fused_channel_l2_frac": {n: v / ch_l2_sum for n, v in zip(ch_names, ch_l2)},
        "stage1_0_fused_channel_energy_frac": {n: v / ch_l2_sq_sum for n, v in zip(ch_names, ch_l2_sq)},
        "dustbin_bias": float(det_bias[64].item()),
        "detector_cell_bias_mean": float(det_bias[:64].mean().item()),
        "skip_bn_gamma": skip_bn_gamma,
        "skip_fused_weight_l2": fused_skip_l2,
    }


def audit_100k_training(best_info: dict[str, Any]) -> dict[str, Any]:
    rows = get_rows(FORMAL_V4_RUN / "scalars.jsonl")
    if [r["step"] for r in rows] != list(range(1, 100001)):
        raise RuntimeError(f"formal_v4_100k: expected 100,000 scalar records, got {len(rows)}")
    config = read_json(FORMAL_V4_RUN / "resolved_config.json")
    manifest_run = read_json(FORMAL_V4_RUN / "run_manifest.json")
    overhead = get_rows(FORMAL_V4_RUN / "overhead.jsonl")
    val_secs = sum(x["seconds"] for r in overhead for x in r["validation"])
    ckpt_secs = sum(x["seconds"] for r in overhead for x in r["checkpoint"])
    upd_secs = sum(r["update_seconds"] for r in rows)
    began = datetime.fromisoformat(manifest_run["started_utc"])
    recal_ckpt = load_training_checkpoint(CHECKPOINTS["v4_100k_rc"])
    elapsed_recal = (datetime.fromisoformat(recal_ckpt["saved_utc"]) - began).total_seconds()

    # Segmented gradient clipping rates
    segments = (
        ("0-25k", 0, 25000),
        ("25-32k", 25000, 32000),
        ("32-50k", 32000, 50000),
        ("50-75k", 50000, 75000),
        ("75-100k", 75000, 100000),
        ("0-100k", 0, 100000),
    )
    clip_segments = {}
    for label, a, b in segments:
        seg = rows[a:b]
        n_clip = sum(1 for r in seg if r.get("clipped"))
        clip_segments[label] = {
            "clipped_steps": n_clip,
            "total_steps": len(seg),
            "clip_rate": n_clip / max(1, len(seg)),
        }

    # Online deploy validation curve across Phase B1/B2/C
    val_curve = []
    for p in sorted((FORMAL_V4_RUN / "validation").glob("step_*")):
        sf = p / "summary.json"
        if not sf.is_file():
            continue
        d = read_json(sf)
        val_curve.append({
            "tag": p.name,
            "score": d["score"],
            "clean_h_auc_5": d["buckets"]["clean"]["h_auc_5"],
            "threshold": d.get("threshold"),
            "lowe_ratio": d.get("lowe_ratio"),
            "preprocessing": d.get("preprocessing"),
        })
    phase_c_scores = [
        x["score"] for x in val_curve
        if x["tag"].startswith("step_") and not x["tag"].endswith("_bnrecal")
        and int(x["tag"].split("_")[1]) >= 35000
    ]
    phase_c_stability = {
        "count": len(phase_c_scores),
        "mean": float(np.mean(phase_c_scores)) if phase_c_scores else None,
        "std": float(np.std(phase_c_scores, ddof=1)) if len(phase_c_scores) > 1 else None,
        "min": float(np.min(phase_c_scores)) if phase_c_scores else None,
        "max": float(np.max(phase_c_scores)) if phase_c_scores else None,
        "range": float(np.max(phase_c_scores) - np.min(phase_c_scores)) if phase_c_scores else None,
    }

    # Key nodes diagnostics + probes + last-500 losses
    nodes = list(KEY_NODES_100K)
    if best_info.get("available") and not best_info.get("is_final_step"):
        bs = int(best_info["best_step"])
        if bs not in nodes:
            nodes = sorted([*nodes, bs])

    node_audit = {}
    for step in nodes:
        row = rows[step - 1]
        win = rows[max(0, step - 500):step]
        m_vals = [r["loss_match"] for r in win if r["loss_match"] is not None]
        entry: dict[str, Any] = {
            "step": step,
            "phase": row["phase"],
            "last500_loss_det": float(np.mean([r["loss_det"] for r in win])),
            "last500_loss_gray": float(np.mean([r["loss_gray"] for r in win])),
            "last500_loss_match": float(np.mean(m_vals)) if m_vals else None,
            "clip_frequency_cum": float(row["clip_frequency"]),
            "det_skip_gamma_abs_mean": row.get("det_skip_gamma_abs_mean"),
            "desc_skip_gamma_abs_mean": row.get("desc_skip_gamma_abs_mean"),
        }
        val_sf = FORMAL_V4_RUN / "validation" / f"step_{step:06d}" / "summary.json"
        if val_sf.is_file():
            vs = read_json(val_sf)
            entry["val_deploy_noisy_h_auc_5"] = vs["score"]
            entry["val_deploy_clean_h_auc_5"] = vs["buckets"]["clean"]["h_auc_5"]
        diag_sf = FORMAL_V4_RUN / "diagnostics" / f"step_{step:06d}" / "summary.json"
        if diag_sf.is_file():
            ds = read_json(diag_sf)
            b_clean = ds["buckets"]["clean"]["mean"]
            b_100 = ds["buckets"]["100"]["mean"]
            entry["diagnostics"] = {
                "t1px": ds.get("teacher_recall_1px"),
                "phase_top1_clean": b_clean.get("phase_top1"),
                "phase_top1_100": b_100.get("phase_top1"),
                "oracle_top1_clean": b_clean.get("oracle_retrieval_top1"),
                "oracle_top1_100": b_100.get("oracle_retrieval_top1"),
                "gray_ecos100": b_100.get("edge_gradient_cosine"),
                "gray_mse100": b_100.get("gray_ordinary_mse"),
            }
        probe_sf = FORMAL_V4_RUN / "probes" / f"step_{step:06d}.json"
        if probe_sf.is_file():
            pr = read_json(probe_sf)
            entry["probe"] = {
                "global_norm": pr["global_norm"],
                "gradient_sum_relative_l2": pr["gradient_sum_relative_l2"],
                "groups": {
                    g: pr["groups"][g]
                    for g in ("s1", "s2", "s3", "detector", "descriptor", "detector_skip", "descriptor_skip", "gray")
                    if g in pr["groups"]
                },
            }
        node_audit[str(step)] = entry

    last1k = rows[-1000:]
    last1k_match = [r["loss_match"] for r in last1k if r["loss_match"] is not None]

    # Weight mechanism comparison across V4-100k, V4-RC 30k, F2 30k, V3-100k
    weight_comparison = {
        k: _weight_mechanism_stats(CHECKPOINTS[k])
        for k in ("v4_100k_rc", "v4_rc_30k_rc", "expF2_30k_rc", "expM_30k_rc", "v3_100k_rc")
    }
    bn_drift = _bn_running_var_drift(CHECKPOINTS["v4_100k_raw"], CHECKPOINTS["v4_100k_rc"])

    return {
        "run": str(FORMAL_V4_RUN.resolve()),
        "started_utc": manifest_run["started_utc"],
        "finished_bnrecal_utc": recal_ckpt["saved_utc"],
        "elapsed_to_bnrecal_seconds": elapsed_recal,
        "elapsed_to_bnrecal_hours": elapsed_recal / 3600.0,
        "update_seconds_sum": upd_secs,
        "validation_seconds_sum": val_secs,
        "checkpoint_seconds_sum": ckpt_secs,
        "mean_update_seconds": float(np.mean([r["update_seconds"] for r in rows])),
        "median_update_seconds": float(np.median([r["update_seconds"] for r in rows])),
        "max_memory_mib": max(r["max_memory_bytes"] for r in rows) / (1024 * 1024),
        "last1k_losses": {
            "loss_det": float(np.mean([r["loss_det"] for r in last1k])),
            "loss_gray": float(np.mean([r["loss_gray"] for r in last1k])),
            "loss_match": float(np.mean(last1k_match)) if last1k_match else None,
        },
        "online_aug_means": {
            "hdr_pair_frac": float(np.mean([r["hdr_pair_frac"] for r in rows])),
            "hdr_sat_pixel_frac": float(np.mean([r["hdr_sat_pixel_frac"] for r in rows])),
            "soft_knee_pixel_frac": float(np.mean([r["soft_knee_pixel_frac"] for r in rows])),
            "wb_randomized_frac": float(np.mean([r["wb_randomized_frac"] for r in rows])),
            "wb_red_mean": float(np.mean([r["wb_red_mean"] for r in rows])),
            "wb_blue_mean": float(np.mean([r["wb_blue_mean"] for r in rows])),
            "wb_blue_p90": float(np.mean([r["wb_blue_p90"] for r in rows])),
        },
        "clip_segments": clip_segments,
        "validation_curve": val_curve,
        "phase_c_stability": phase_c_stability,
        "nodes": node_audit,
        "bn_recalibration_drift": bn_drift,
        "weight_mechanisms": weight_comparison,
        "config": config,
    }


@torch.inference_mode()
def export_and_benchmark_v4(
    device: torch.device,
    *,
    warmup: int = 20,
    repeats: int = 200,
) -> dict[str, Any]:
    """Export outputs/deployment/v4/step100000_bnrecal/ and benchmark V4-100k vs V3-100k FP32 latency on idle GPU 0."""
    from thop import profile
    import onnxruntime as ort

    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    v4_ckpt = CHECKPOINTS["v4_100k_rc"]

    pt_report = export_checkpoint(
        v4_ckpt,
        DEPLOY_DIR / "deployment.pt",
        cache_root=HP_V4N_CACHE,
        manifest=HP_MANIFEST,
        device=device,
        benchmark_repeats=repeats,
        warmup=warmup,
        overwrite=True,
    )
    onnx_path = DEPLOY_DIR / "deployment.onnx"
    onnx_meta = export_onnx(
        v4_ckpt,
        onnx_path,
        input_height=240,
        input_width=320,
        device="cpu",
        validate=True,
        overwrite=True,
    )
    contract_path = DEPLOY_DIR / "contract_v1.json"
    contract_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")

    shapes = {
        "480x640_bayer": (1, 4, 240, 320),
        "1104x1600_blackfly": (1, 4, 552, 800),
    }
    models_out: dict[str, Any] = {}
    for label, ckpt_key in (("V3_100k", "v3_100k_rc"), ("V4_100k", "v4_100k_rc")):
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
        if label == "V4_100k":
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

    v4_struct = models_out["V4_100k"]["structure"]
    v4_ort = models_out["V4_100k"]["ort_checks"]
    max_ort_err = max(max(v["logits_max_abs"], v["descriptors_max_abs"]) for v in v4_ort.values())
    assert v4_struct["residual_bn_count"] == 0, f"residual BN found: {v4_struct}"
    assert v4_struct["gray_modules"] == [], f"gray modules found: {v4_struct}"
    assert onnx_meta["validation"]["graph"]["checked"], "ONNX graph check did not run"
    assert max_ort_err <= 1e-4, f"ONNX Runtime max_abs {max_ort_err} > 1e-4"

    return {
        "device": torch.cuda.get_device_name(device),
        "fp32": True,
        "tf32": False,
        "deploy_dir": str(DEPLOY_DIR.resolve()),
        "deployment_pt": str((DEPLOY_DIR / "deployment.pt").resolve()),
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
            if m not in result["models"]:
                continue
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
            if m not in result["models"]:
                continue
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
    coco_sym = summary["coco_v4n_sym"]
    coco_hdr = summary["coco_v4n_hdr"]
    coco_hwb = summary["coco_v4n_highwb"]
    hp_v4n = summary["hpatches_v4n"]
    tr = summary["training_audit"]
    eb = summary["export_and_benchmark"]
    best_info = summary["best_geometry"]
    has_best = best_info.get("available") and not best_info.get("is_final_step")

    model_order = (
        "V4_100k_0",
        *(("V4_best_0",) if has_best else ()),
        "V4_100k_raw_0",
        "V4RC_0",
        "B0_prime",
        "F2_0",
        "M_0",
        "H_0",
        "W_0",
        "B0",
    )

    lines: list[str] = [
        "# RawFeat V4 100k 正式训练、三协议全量验收与部署导出报告",
        "",
        f"正式模型 `formal_v4_100k`（`configs/formal_v4.yaml` → `outputs/formal_v4_100k`）在空闲 `GPU 0`（RTX 5090 32GB）上完整跑满 `100,000` updates + `512`-pair BN 重校准（耗时 `{tr['elapsed_to_bnrecal_hours']:.2f} h`），并在 4 大基准 × 3 套选点匹配协议下完成全量配对 Bootstrap 验收（5,000 次重采样，seed=20261007，严格 FP32，`cv2.USAC_MAGSAC`）。",
        "",
        "## 1. 四基准三协议总对比（Contract V1 部署，单位：% / pp）",
        "",
    ]

    for idx, (sel_name, title_note) in enumerate((
        ("deploy", "主协议 `deploy`：`threshold=0.0005, max_points=1024, lowe_ratio=0.9`"),
        ("top1024", "对照协议 `top1024`：`threshold=-inf, max_points=1024, lowe_ratio=None`"),
        ("default", "历史协议 `default`：`threshold=0.005, max_points=1024, lowe_ratio=None`"),
    ), start=1):
        lines.extend([f"### 1.{idx} {title_note}（括号内为相对 `B0_prime (V3-100k)` 差值与 95% CI）", ""])
        rows_4ds = []
        for m in model_order:
            def _val_d(ds, cond, field, is_hp=False, ref="B0_prime"):
                node = ds["modes"][sel_name]["all"]["models"][m] if is_hp else ds["modes"][sel_name]["models"][m]
                v = node["buckets"][cond][field]
                txt = fmt(v, 100)
                if m != ref and ref in node.get("paired_vs", {}):
                    st = node["paired_vs"][ref][cond][field]
                    txt += f" ({fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}])"
                return txt
            rows_4ds.append([
                f"**{m}**" if m == "V4_100k_0" else m,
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

    # Key paired deltas table under deploy
    lines.extend(["### 1.4 核心配对差值汇总（`deploy` 主协议，5-Ratio Noisy Mean，单位：pp）", ""])
    key_pairs = [
        ("V4_100k_0", "B0_prime", "V4-100k vs V3-100k (线上替换增益)"),
        ("V4_100k_0", "V4RC_0", "V4-100k vs V4-RC 30k (30k→100k 正式训练增益)"),
        ("V4_100k_0", "F2_0", "V4-100k vs F2 30k"),
        ("V4_100k_0", "V4_100k_raw_0", "V4-100k BN 重校准净收益 (recal − raw)"),
    ]
    if has_best:
        key_pairs.append(("V4_best_0", "V4_100k_0", f"best_geometry (step {best_info['best_step']}) BN recal vs 100k_bnrecal"))
    pair_rows = []
    for a, b, desc in key_pairs:
        def _pcell(ds, field, is_hp=False):
            st = (
                ds["modes"]["deploy"]["all"]["models"][a]["paired_vs"][b]["noisy_mean"][field]
                if is_hp
                else ds["modes"]["deploy"]["models"][a]["paired_vs"][b]["noisy_mean"][field]
            )
            return f"{fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}]"
        pair_rows.append([
            f"`{a} − {b}` ({desc})",
            _pcell(coco_sym, "h_auc_5"),
            _pcell(coco_hdr, "h_auc_5"),
            _pcell(coco_hwb, "h_auc_5"),
            _pcell(hp_v4n, "m5", is_hp=True),
        ])
    lines.extend(md_table(
        ["配对比较", "COCO-sym @5", "COCO-HDR @5", "COCO-HighWB @5", "HPatches All M@5"],
        pair_rows,
    ))

    # Oracle gap
    lines.extend(["### 1.5 特权 Oracle 差距（`COCO-V4N-sym`）", ""])
    og_rows = []
    for sel_name in ("deploy", "top1024", "default"):
        mn = coco_sym["modes"][sel_name]["models"]
        for om, dm in (("V4_100k_1", "V4_100k_0"), ("V4RC_1", "V4RC_0"), ("F2_1", "F2_0"), ("M_1", "M_0")):
            st = mn[om]["paired_vs"][dm]["noisy_mean"]["h_auc_5"]
            og_rows.append([
                sel_name,
                f"{om} − {dm}",
                fmt(mn[om]["buckets"]["noisy_mean"]["h_auc_5"], 100),
                fmt(mn[dm]["buckets"]["noisy_mean"]["h_auc_5"], 100),
                f"{fmt(st['delta'], 100, True)} [{fmt(st['ci95'][0], 100, True)}, {fmt(st['ci95'][1], 100, True)}]",
            ])
    lines.extend(md_table(["协议", "Oracle 对比", "Oracle @5 (%)", "Contract V1 @5 (%)", "Δ [95% CI] (pp)"], og_rows))

    # Section 2: 100k training trajectory, diagnostics, probes, BN drift, and weight mechanisms
    lines.extend(["## 2. 100k 训练轨迹、诊断、梯度探针与权重机理审计", ""])
    pcs = tr["phase_c_stability"]
    bnd = tr["bn_recalibration_drift"]
    lines.extend([
        f"- **总耗时**：`{tr['elapsed_to_bnrecal_hours']:.2f} h`（`mean={tr['mean_update_seconds']:.3f} s/step`, `median={tr['median_update_seconds']:.3f} s/step`, 单进程峰值分配显存 `{tr['max_memory_mib']:.1f} MiB`）。",
        f"- **在线增强全程均值**：`hdr_pair_frac={tr['online_aug_means']['hdr_pair_frac']:.4f}`, `hdr_sat_pixel_frac={tr['online_aug_means']['hdr_sat_pixel_frac']*100:.3f}%`, `soft_knee_pixel_frac={tr['online_aug_means']['soft_knee_pixel_frac']*100:.2f}%`, `wb_randomized_frac={tr['online_aug_means']['wb_randomized_frac']:.4f}`, `wb_blue_mean={tr['online_aug_means']['wb_blue_mean']:.3f}`。",
        f"- **Phase C 在线 `deploy` 验证波动（`35k–100k`，{pcs['count']} 次）**：`mean={fmt(pcs['mean'], 100)}%`, `std={fmt(pcs['std'], 100)} pp`, `range={fmt(pcs['range'], 100)} pp`（`[{fmt(pcs['min'], 100)}%, {fmt(pcs['max'], 100)}%]`）；`best_geometry.pt` 指向 `step {best_info.get('best_step')}`。",
        f"- **分段梯度裁剪率**：" + "，".join(f"`{k}`: `{v['clip_rate']*100:.2f}%`" for k, v in tr["clip_segments"].items()) + "。",
        f"- **512-pair BN 重校准漂移（`100k_raw → 100k_bnrecal`）**：全网 `running_var` 相对漂移中位数 = `{bnd['overall_rel_drift_median']*100:.2f}%`，P90 = `{bnd['overall_rel_drift_p90']*100:.2f}%`，最大通道 = `{bnd['overall_rel_drift_max']*100:.2f}%`（最大层中位漂移：`{bnd['max_layer_median_drift_name']}` = `{bnd['max_layer_median_drift_value']*100:.2f}%`）；`stage1.0.conv3.1.running_var` 重校准后中位数 = `{bnd['stage1_0_conv3_1']['recal_median']:.6f}`（均值 `{bnd['stage1_0_conv3_1']['recal_mean']:.6f}`）。",
        "",
    ])

    node_rows = []
    for step_str, n in tr["nodes"].items():
        d = n.get("diagnostics", {})
        pr = n.get("probe", {}).get("groups", {})
        s1 = pr.get("s1", {}).get("weighted_gradient_norms", {})
        s2 = pr.get("s2", {}).get("weighted_gradient_norms", {})
        s1_cos = pr.get("s1", {}).get("cos_det_match")
        node_rows.append([
            f"{step_str} ({n['phase']})",
            fmt(n.get("val_deploy_noisy_h_auc_5"), 100),
            fmt(d.get("t1px"), 100),
            f"{fmt(d.get('phase_top1_clean'), 100)} / {fmt(d.get('phase_top1_100'), 100)}",
            f"{fmt(d.get('oracle_top1_clean'), 100)} / {fmt(d.get('oracle_top1_100'), 100)}",
            fmt(d.get("gray_ecos100")),
            f"{fmt(s1.get('det'))} / {fmt(s1.get('match'))} / {fmt(s1.get('gray'))}" if s1 else "—",
            f"{fmt(s2.get('det'))} / {fmt(s2.get('match'))} / {fmt(s2.get('gray'))}" if s2 else "—",
            fmt(s1_cos, signed=True) if s1_cos is not None else "—",
        ])
    lines.extend(md_table(
        ["节点", "在线 deploy@5 %", "t1px %", "phase_top1 (clean/100×)", "oracle_top1 (clean/100×)", "gray ecos100", "S1 |g_d/m/g|", "S2 |g_d/m/g|", "S1 cos(d,m)"],
        node_rows,
    ))

    w_rows = []
    for k, lbl in (("v4_100k_rc", "**V4-100k**"), ("v4_rc_30k_rc", "V4-RC (30k)"), ("expF2_30k_rc", "F2 (30k)"), ("expM_30k_rc", "ExpM (30k)"), ("v3_100k_rc", "V3-100k")):
        w = tr["weight_mechanisms"][k]
        cf = w["stage1_0_fused_channel_l2_frac"]
        sg = w["skip_bn_gamma"]
        sl2 = w["skip_fused_weight_l2"]
        w_rows.append([
            lbl,
            f"{cf['R']*100:.2f} / {cf['Gr']*100:.2f} / {cf['Gb']*100:.2f} / {cf['B']*100:.2f}",
            f"{w['dustbin_bias']:+.4f}",
            f"|γ|={sg['detector_skip']['abs_mean']:.4f}, L2={sl2['detector_skip']:.3f}" if "detector_skip" in sg else "—",
            f"|γ|={sg['descriptor_skip']['abs_mean']:.4f}, L2={sl2['descriptor_skip']:.3f}" if "descriptor_skip" in sg else "—",
        ])
    lines.extend(md_table(
        ["模型", "融合 `stage1[0]` 四通道 `[R/Gr/Gb/B]` L2 占比 %", "`dustbin_bias`", "`detector_skip`", "`descriptor_skip`"],
        w_rows,
    ))

    # Section 3: Deployment export & latency
    lines.extend(["## 3. 融合部署导出与 GPU 0 FP32 延迟实测", ""])
    v3_b = eb["models"]["V3_100k"]
    v4_b = eb["models"]["V4_100k"]
    lat_rows = []
    for shape_name, label in (("480x640_bayer", "1×4×240×320 (480×640 Bayer)"), ("1104x1600_blackfly", "1×4×552×800 (1104×1600 Blackfly)")):
        s3 = v3_b["shapes"][shape_name]
        s4 = v4_b["shapes"][shape_name]
        oc = v4_b["ort_checks"][shape_name]
        lat_rows.append([
            label,
            f"{v4_b['parameters']:,} (vs V3 {v3_b['parameters']:,})",
            f"{s4['gmacs']:.3f} (vs V3 {s3['gmacs']:.3f})",
            f"{s4['median_ms']:.3f} (vs V3 {s3['median_ms']:.3f})",
            f"{s4['mean_ms']:.3f} (p10={s4['p10_ms']:.3f}, p90={s4['p90_ms']:.3f})",
            f"logits {oc['logits_max_abs']:.2e}, desc {oc['descriptors_max_abs']:.2e}",
        ])
    lines.extend(md_table(
        ["输入尺度", "融合参数量", "GMACs", "中位数延迟 ms (20+200)", "均值延迟 ms", "PyTorch vs ORT max_abs"],
        lat_rows,
    ))
    lines.extend([
        f"- 导出目录：`{eb['deploy_dir']}`；残留 BN = `{v4_b['structure']['residual_bn_count']}`，gray 模块 = `{len(v4_b['structure']['gray_modules'])}`，`deploy_copy()` max_abs: logits=`{v4_b['fusion_max_abs']['logits']:.2e}`, desc=`{v4_b['fusion_max_abs']['descriptors']:.2e}`；ONNX 节点数 = `{eb['onnx_node_count']}`，大小 = `{eb['onnx_size_bytes']/1e6:.2f} MB`。",
        "",
    ])

    # Section 4: Per-bucket tables
    sym_order = (*model_order, "V4_100k_1", "V4RC_1", "F2_1", "M_1")
    lines.extend(["## 4. 四基准逐噪声倍率完整分档表（相对 `B0_prime (V3-100k)`）", ""])
    for sel_name in ("deploy", "top1024", "default"):
        lines.extend([
            f"### 4.{sel_name}.1 COCO-V4N-sym（`{sel_name}`）", "",
            *coco_table(coco_sym["modes"][sel_name], sym_order, "B0_prime"),
            f"### 4.{sel_name}.2 COCO-V4N-HDR（`{sel_name}`）", "",
            *coco_table(coco_hdr["modes"][sel_name], model_order, "B0_prime"),
            f"### 4.{sel_name}.3 COCO-V4N-HighWB（`{sel_name}`）", "",
            *coco_table(coco_hwb["modes"][sel_name], model_order, "B0_prime"),
            f"### 4.{sel_name}.4 HPatches-V4N All（`{sel_name}`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["all"], model_order, "B0_prime"),
            f"### 4.{sel_name}.4b HPatches-V4N Viewpoint（`{sel_name}`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["viewpoint"], model_order, "B0_prime"),
            f"### 4.{sel_name}.4c HPatches-V4N Illumination（`{sel_name}`）", "",
            *hp_table(hp_v4n["modes"][sel_name]["illumination"], model_order, "B0_prime"),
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

    best_info = prepare_best_geometry_recal(device)
    has_best = best_info.get("available") and not best_info.get("is_final_step")

    std_specs: dict[str, dict] = {
        "V4_100k_0": {"checkpoint": "v4_100k_rc", "input_contract": "v1"},
        "V4_100k_raw_0": {"checkpoint": "v4_100k_raw", "input_contract": "v1"},
        "V4RC_0": {"checkpoint": "v4_rc_30k_rc", "input_contract": "v1"},
        "B0_prime": {"checkpoint": "v3_100k_rc", "input_contract": "v1"},
        "F2_0": {"checkpoint": "expF2_30k_rc", "input_contract": "v1"},
        "M_0": {"checkpoint": "expM_30k_rc", "input_contract": "v1"},
        "H_0": {"checkpoint": "expH_30k_rc", "input_contract": "v1"},
        "W_0": {"checkpoint": "expW_30k_rc", "input_contract": "v1"},
        "B0": {"checkpoint": "run2_30k_rc", "input_contract": "v1"},
    }
    if has_best:
        std_specs["V4_best_0"] = {"checkpoint_path": Path(best_info["best_geometry_bnrecal_path"]), "input_contract": "v1"}

    sym_specs = {
        **std_specs,
        "V4_100k_1": {"checkpoint": "v4_100k_rc", "oracle_rescale": True},
        "V4RC_1": {"checkpoint": "v4_rc_30k_rc", "oracle_rescale": True},
        "F2_1": {"checkpoint": "expF2_30k_rc", "oracle_rescale": True},
        "M_1": {"checkpoint": "expM_30k_rc", "oracle_rescale": True},
    }

    std_comps_list = [
        ("V4_100k_0", "B0_prime"),
        ("V4_100k_0", "V4RC_0"),
        ("V4_100k_0", "F2_0"),
        ("V4_100k_0", "M_0"),
        ("V4_100k_0", "H_0"),
        ("V4_100k_0", "W_0"),
        ("V4_100k_0", "B0"),
        ("V4_100k_0", "V4_100k_raw_0"),
        ("V4_100k_raw_0", "B0_prime"),
        ("V4RC_0", "B0_prime"),
        ("F2_0", "B0_prime"),
        ("M_0", "B0_prime"),
        ("H_0", "B0_prime"),
        ("W_0", "B0_prime"),
        ("B0", "B0_prime"),
    ]
    if has_best:
        std_comps_list.extend([
            ("V4_best_0", "V4_100k_0"),
            ("V4_best_0", "B0_prime"),
            ("V4_best_0", "V4RC_0"),
            ("V4_best_0", "F2_0"),
        ])
    std_comps = tuple(std_comps_list)
    sym_comps = (
        *std_comps,
        ("V4_100k_1", "V4_100k_0"),
        ("V4RC_1", "V4RC_0"),
        ("F2_1", "F2_0"),
        ("M_1", "M_0"),
        ("V4_100k_1", "V4RC_1"),
        ("V4_100k_1", "B0_prime"),
    )

    try:
        print("Auditing 100k training trajectory, diagnostics, probes, BN drift, and weight mechanisms...", flush=True)
        tr_audit = audit_100k_training(best_info)

        print("Evaluating COCO-V4N-sym (deploy / top1024 / default)...", flush=True)
        coco_sym = run_coco_eval(COCO_SYM_MANIFEST, COCO_SYM_CACHE, sym_specs, sym_comps, "coco_v4n_sym", device, executor)

        print("Evaluating HPatches-V4N (deploy / top1024 / default)...", flush=True)
        hp_v4n = run_hpatches_eval(HP_V4N_CACHE, std_specs, std_comps, "hpatches_v4n", device, executor)

        print("Evaluating COCO-V4N-HDR (deploy / top1024 / default)...", flush=True)
        coco_hdr = run_coco_eval(COCO_SYM_MANIFEST, COCO_HDR_CACHE, std_specs, std_comps, "coco_v4n_hdr", device, executor)

        print("Evaluating COCO-V4N-HighWB (deploy / top1024 / default)...", flush=True)
        coco_hwb = run_coco_eval(COCO_SYM_MANIFEST, COCO_HIGHWB_CACHE, std_specs, std_comps, "coco_v4n_highwb", device, executor)
    finally:
        executor.shutdown(wait=True)

    print("Exporting V4-100k deployment artifacts and benchmarking FP32 latency on idle GPU 0...", flush=True)
    export_bench = export_and_benchmark_v4(device, warmup=20, repeats=200)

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
        "best_geometry": best_info,
        "export_and_benchmark": export_bench,
        "training_audit": tr_audit,
        "coco_v4n_sym": coco_sym,
        "coco_v4n_hdr": coco_hdr,
        "coco_v4n_highwb": coco_hwb,
        "hpatches_v4n": hp_v4n,
    }
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Formal V4 100k evaluation complete: {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
