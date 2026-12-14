"""Evaluate both Step 3 ablations and build the paired report from the repository root."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from rawfeat import hpatches, validation
from rawfeat.checkpoint import load_training_checkpoint, write_json
from rawfeat.model import RawFeatureExtractor
from rawfeat.runtime import configure_fp32
from scripts.eval_v4_subpixel import (
    COCO_CACHE, COCO_FIELDS, COCO_MANIFEST, GROUPS, HP_CACHE, HP_MANIFEST,
    average_buckets, get_rows, hpatches_pass,
)

ROOT = Path("outputs")
PREP = ROOT / "v4_prep"
OUTPUT = PREP / "step3_ablation_eval"
RUNS = {
    "run2_30k_rc": ROOT / "ablation_v3_run2_30k",
    "expA_30k_rc": ROOT / "ablation_v4_expA_highnoise_30k",
    "expB_30k_rc": ROOT / "ablation_v4_expB_distill_30k",
}
BASE, EXP_A, EXP_B = RUNS
EXPERIMENTS = (EXP_A, EXP_B)
V3 = "v3_100k_rc"
FINAL_CHECKPOINT = "checkpoint_step_030000_bnrecal.pt"
MODES = ("none", "quadratic_prob")
COCO_NOISY = tuple(map(str, validation.RATIOS))
HP_FIELDS = ("m1", "m3", "m5", "prec", "repeatability", "localization_error", "det_a")
NODES = (10000, 12000, 14000, 20000, 30000)
PROBES = (15000, 20000, 30000)
BOOTSTRAP_REPEATS = 5000
BOOTSTRAP_SEED = hpatches.BOOTSTRAP_SEED


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def means(values: np.ndarray, axis: int) -> np.ndarray:
    present = np.isfinite(values)
    count = present.sum(axis=axis)
    return np.divide(np.where(present, values, 0).sum(axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def paired_summary(models: dict[str, list[dict]], expected: set[tuple], *,
                   unit: str, bucket: str, pair_keys: tuple[str, ...],
                   noisy: tuple[str, ...], fields: tuple[str, ...], comparisons: tuple[tuple[str, str], ...],
                   ) -> dict:
    """Average targets within unit and condition. Resample the same units for all models and conditions."""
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
            raise RuntimeError(f"{model}: incorrect paired coverage, missing={len(expected - actual)}, "
                               f"extra={len(actual - expected)}, duplicate={len(rows) - len(actual)}")
        samples = defaultdict(list)
        for key in sorted(expected):
            row = keyed[key]
            samples[unit_index[row[unit]], bucket_index[row[bucket]]].append([row[key] for key in fields])
        values = np.full((len(units), len(conditions), len(fields)), np.nan)
        for index, targets in samples.items():
            values[index] = means(np.asarray(targets, dtype=np.float64), axis=0)
        cube[model] = values
        by_bucket = {
            condition: {field: number(value) for field, value in zip(fields, vector, strict=True)}
            for condition, vector in zip(conditions, means(values, axis=0), strict=True)
        }
        by_bucket["noisy_mean"] = average_buckets(by_bucket, noisy, fields)
        summaries[model] = {"buckets": by_bucket}
    # Multinomial counts are equivalent to sampling unit indices with replacement.
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(units), np.full(len(units), 1 / len(units)), size=BOOTSTRAP_REPEATS,
    )
    boot = {}
    for model, values in cube.items():
        flat = values.reshape(len(units), -1)
        finite = np.isfinite(flat)
        model_draws = draws @ np.where(finite, flat, 0)
        denominator = draws @ finite.astype(float)
        model_draws = np.divide(model_draws, denominator, out=np.full_like(model_draws, np.nan),
                                where=denominator > 0).reshape(-1, len(conditions), len(fields))
        boot[model] = np.concatenate([model_draws, means(model_draws[:, 1:], axis=1)[:, None]], axis=1)
    for model, base in comparisons:
        delta_draws = boot[model] - boot[base]
        deltas = {}
        for i, condition in enumerate((*conditions, "noisy_mean")):
            a, b = (summaries[name]["buckets"][condition] for name in (model, base))
            metrics = {}
            for j, field in enumerate(fields):
                samples = delta_draws[:, i, j]
                samples = samples[np.isfinite(samples)]
                metrics[field] = {
                    "delta": None if a[field] is None or b[field] is None else a[field] - b[field],
                    "ci95": np.quantile(samples, (0.025, 0.975)).tolist() if len(samples) else [None, None],
                    "valid_resamples": len(samples),
                }
            deltas[condition] = metrics
        summaries[model].setdefault("paired_vs", {})[base] = deltas
    return {"units": len(units), "pairs_per_model": len(expected), "models": summaries}


def coco_summary() -> dict:
    manifest, digest = validation.read_manifest(COCO_MANIFEST)
    cache = read_json(COCO_CACHE / "metadata.json")
    if cache["manifest_sha256"] != digest or cache["geometry_preset"] != "v3b":
        raise RuntimeError("COCO cache does not identify the V3 evaluation cases")
    expected = {
        (position, case["bucket"], image["image"], case["ratio_a"], case["ratio_b"])
        for position, image in enumerate(manifest["images"]) for case in image["cases"]
    }
    if len(expected) != 1536:
        raise RuntimeError("COCO requires 1,536 pairs")
    sources = {
        BASE: PREP / "coco_v3_eval" / BASE,
        V3: PREP / "coco_v3_eval" / V3,
        **{model: RUNS[model] / "validation/step_030000_bnrecal" for model in EXPERIMENTS},
    }
    rows = {}
    for model, source in sources.items():
        summary = read_json(source / "summary.json")
        if summary["manifest_sha256"] != digest or not summary["full_protocol"] or summary.get("subpixel", "none") != "none":
            raise RuntimeError(f"{source}: COCO manifest, coverage or subpixel mismatch")
        rows[model] = get_rows(source / "per_pair.jsonl")
    results = paired_summary(
        rows, expected, unit="image_position", bucket="bucket",
        pair_keys=("image_position", "bucket", "source", "ratio_a", "ratio_b"),
        noisy=COCO_NOISY, fields=(*COCO_FIELDS, "detected_a"),
        comparisons=tuple((model, reference) for model in EXPERIMENTS for reference in (BASE, V3)) + ((V3, BASE),),
    )
    for model, model_rows in rows.items():
        results["models"][model]["homography_failures"] = sum(row["corner_error"] is None for row in model_rows)
    return {"manifest": str(COCO_MANIFEST.resolve()), "manifest_sha256": digest, "cache": str(COCO_CACHE.resolve()),
            "inputs": {model: str((path / "per_pair.jsonl").resolve()) for model, path in sources.items()}, **results}


def hpatches_evaluation(device: torch.device, workers: int) -> dict:
    manifest, digest = hpatches.read_manifest(HP_MANIFEST)
    cache = read_json(HP_CACHE / "identity.json")
    if cache["manifest_sha256"] != digest or cache["dtype"] != "float32":
        raise RuntimeError("HPatches cache does not match the FP32 manifest")
    if len(manifest["sequences"]) != 116:
        raise RuntimeError("HPatches requires all 116 sequences")
    row_path = OUTPUT / "hpatches_per_pair.jsonl"
    full_protocol = {
        (seq["name"], condition, pair["target_index"], seq["type"])
        for seq in manifest["sequences"] for pair in seq["pairs"] for condition in hpatches.CONDITIONS
    }
    if len(full_protocol) != 3480:
        raise RuntimeError("HPatches requires 3,480 pairs per model and method")
    checkpoint_meta = {}
    stats = {}
    row_keys = ("sequence", "condition", "target_index", "type")
    for name, run in RUNS.items():
        checkpoint = run / FINAL_CHECKPOINT
        checkpoint_meta[name] = {"path": str(checkpoint.resolve()), "sha256": validation.file_digest(checkpoint)}
        model = RawFeatureExtractor().to(device=device, dtype=torch.float32).eval()
        model.load_state_dict(load_training_checkpoint(checkpoint)["student"], strict=True)
        # Publish a per-model file only after verifying its full pair coverage. Reuse on a retry.
        cache_key = checkpoint_meta[name]["sha256"]
        mode_path = OUTPUT / f"{name}_{cache_key[:12]}_{digest[:12]}_hpatches.jsonl"
        if not mode_path.exists():
            pending = mode_path.with_suffix(".tmp")
            with pending.open("w") as file:
                stats[name] = hpatches_pass(model, device, manifest, {m: (m, False) for m in MODES}, file, workers)
            verify_hpatches_rows(get_rows(pending), full_protocol, row_keys)
            pending.replace(mode_path)
        del model
        checkpoint_meta[name]["per_pair"] = str(mode_path.resolve())
    by_mode = {mode: {} for mode in MODES}
    for name, meta in checkpoint_meta.items():
        rows = get_rows(Path(meta["per_pair"]))
        verify_hpatches_rows(rows, full_protocol, row_keys)
        for mode in MODES:
            by_mode[mode][name] = [row for row in rows if row["method"] == mode]

    reference = PREP / "subpixel_eval/hpatches_per_pair.jsonl"
    reference_note = "未找到 V3 100k HPatches 逐对结果。"
    if reference.is_file():
        reference_rows = get_rows(reference)
        notes = []
        for mode in MODES:
            selected = [row for row in reference_rows if row["method"] == mode]
            keys = {tuple(row[key] for key in row_keys) for row in selected}
            if keys == full_protocol and len(selected) == len(keys):
                by_mode[mode][V3] = selected
                notes.append(f"{mode} 复用 {len(selected)} 对")
            else:
                notes.append(f"{mode} 缓存只有 {len(selected)} 对，省略该参考")
        reference_note = "。".join(notes) + "。"
    result = {}
    for mode, models in by_mode.items():
        result[mode] = {}
        for group in GROUPS:
            selected = {name: [r for r in rows if group == "all" or r["type"] == group]
                        for name, rows in models.items()}
            expected = {key for key in full_protocol if group == "all" or key[-1] == group}
            summary = paired_summary(
                selected, expected, unit="sequence", bucket="condition", pair_keys=row_keys,
                noisy=hpatches.NOISY_CONDITIONS, fields=HP_FIELDS,
                comparisons=tuple((name, BASE) for name in models if name != BASE),
            )
            for name, rows in selected.items():
                summary["models"][name]["homography_failures"] = sum(row["ce"] is None for row in rows)
            result[mode][group] = summary
    temporary = row_path.with_suffix(".tmp")
    with temporary.open("w") as file:
        for name, meta in checkpoint_meta.items():
            for row in get_rows(Path(meta["per_pair"])):
                file.write(json.dumps({**row, "model": name}, allow_nan=False) + "\n")
    temporary.replace(row_path)
    return {
        "manifest": str(HP_MANIFEST.resolve()), "manifest_sha256": digest, "cache": str(HP_CACHE.resolve()),
        "checkpoints": checkpoint_meta, "batch_size": 1, "point_stats": stats, "modes": result,
        "per_pair": str(row_path.resolve()), "v3_reference": str(reference.resolve()), "v3_reference_note": reference_note,
    }


def verify_hpatches_rows(rows: list[dict], expected: set[tuple], keys: tuple[str, ...]) -> None:
    by_mode = {mode: [r for r in rows if r["method"] == mode] for mode in MODES}
    counts = {}
    for mode, selected in by_mode.items():
        candidates = {tuple(r[key] for key in keys): (r["det_a"], r["det_b"]) for r in selected}
        if candidates.keys() != expected or len(selected) != len(expected):
            raise RuntimeError(f"incorrect HPatches coverage for {mode}")
        counts[mode] = candidates
    if counts["none"] != counts["quadratic_prob"] or len(rows) != 2 * len(expected):
        raise RuntimeError("HPatches methods must evaluate the same candidate counts and pairs")


def sampling_summary(rows: list[dict], *, pair_counts: list[dict]) -> dict:
    views = {name: sum(row["ratio_counts"][name] for row in rows) for name in rows[0]["ratio_counts"]}
    total_views = sum(views.values())
    count32 = sum(row["joint_high_noise_pairs"] for row in pair_counts)
    count64 = sum(row["both_ge64_pairs"] for row in pair_counts)
    return {
        "views": total_views, "pairs": total_views // 2,
        "view_bucket_counts": views, "view_bucket_fractions": {k: v / total_views for k, v in views.items()},
        "both_ge32_pairs": count32, "both_ge64_pairs": count64,
        "both_ge32_fraction": 2 * count32 / total_views, "both_ge64_fraction": 2 * count64 / total_views,
    }


def training_summary() -> dict:
    raw = {name: get_rows(run / "scalars.jsonl") for name, run in RUNS.items()}
    for name, rows in raw.items():
        if [row["step"] for row in rows] != list(range(1, 30001)):
            raise RuntimeError(f"{name}: expected all 30,000 scalar records")
    for a, b in zip(raw[BASE], raw[EXP_B], strict=True):
        if any(a[k] != b[k] for k in ("sample_cursor", "ratio_min", "ratio_mean", "ratio_max", "ratio_counts")):
            raise RuntimeError(f"Expected identical default-off sampling for Run-2 and Exp B at update {a['step']}")
    phases = {"A": (1, 10000), "B1": (10001, 12000), "B2": (12001, 14000), "C": (14001, 30000)}
    result = {}
    for name, run in RUNS.items():
        rows = raw[name]
        pair_rows = raw[EXP_B] if name == BASE else rows
        config = read_json(run / "resolved_config.json")
        selection = read_json(run / "analysis/summary.json")["best_last_comparison"].get("best_geometry")
        overhead = get_rows(run / "overhead.jsonl")
        launch_path = OUTPUT / f"{run.name}_status.json"
        launch = read_json(launch_path) if launch_path.is_file() else {}
        validation_time = sum(x["seconds"] for r in overhead for x in r["validation"])
        checkpoint_time = sum(x["seconds"] for r in overhead for x in r["checkpoint"])
        update_seconds = sum(row["update_seconds"] for row in rows)
        began = datetime.fromisoformat(read_json(run / "run_manifest.json")["started_utc"])
        if name == BASE:
            # Run-2 was stopped and resumed twice. This timestamp includes pauses.
            checkpoint = load_training_checkpoint(run / FINAL_CHECKPOINT)
            elapsed_to_recal_checkpoint = (datetime.fromisoformat(checkpoint["saved_utc"]) - began).total_seconds()
        else:
            elapsed_to_recal_checkpoint = None
        final_val = read_json(run / "validation/step_030000_bnrecal/summary.json")
        result[name] = {
            "run": str(run.resolve()), "validation_cache": config["validation_cache"],
            "train_log": str((run.parent / f"{run.name}_train.log").resolve()),
            "scalars": str((run / "scalars.jsonl").resolve()),
            "elapsed_to_recal_checkpoint_including_pauses_seconds": elapsed_to_recal_checkpoint,
            "training_wall_seconds": launch.get("wall_seconds"),
            "update_seconds_sum": update_seconds,
            "validation_seconds_sum": validation_time,
            "checkpoint_seconds_sum": checkpoint_time,
            "recorded_seconds_minimum": update_seconds + validation_time + checkpoint_time,
            "clip_rate": rows[-1]["clip_frequency"],
            "sampling_pair_counts_source": EXP_B if name == BASE else name,
            "sampling": {
                "all": sampling_summary(rows, pair_counts=pair_rows),
                "cap_100": sampling_summary(rows[7999:], pair_counts=pair_rows[7999:]),
            },
            "phases": {},
            "trajectory": {},
            "probes": {},
            "geometry_checkpoints": {
                "bnrecal_step_30000_h_auc_5_noisy": final_val["score"],
                "best_step": selection["step"] if selection else None,
                "best_h_auc_5_noisy": selection["geometry"]["score"] if selection else None,
                "best_path": str((run / "best_geometry.pt").resolve()) if selection else None,
            },
        }
        info = result[name]
        if launch:
            segments = [*launch.get("completed_segments", []), {
                "gpu": launch["gpu"],
                "pid": launch["pid"],
                "from_step": launch.get("resumed_from", 0) + 1,
                "through_step": rows[-1]["step"],
            }]
            for segment in segments:
                elapsed = [r["update_seconds"] for r in rows[segment["from_step"] - 1:segment["through_step"]]]
                segment["mean_update_seconds"] = float(np.mean(elapsed))
                segment["median_update_seconds"] = float(np.median(elapsed))
            info["gpu_segments"] = segments
        for phase, (first, last) in {"all": (1, 30000), **phases}.items():
            window = rows[first - 1:last]
            step_times = [row["update_seconds"] for row in window]
            info["phases"][phase] = {
                "mean_update_seconds": float(np.mean(step_times)),
                "median_update_seconds": float(np.median(step_times)),
                "clip_rate": sum(row["clipped"] for row in window) / len(window),
            }
        for step in NODES:
            diag = read_json(run / f"diagnostics/step_{step:06d}/summary.json")
            row = rows[step - 1]
            clean, high = (diag["buckets"][c]["mean"] for c in ("clean", "100"))
            window = rows[step - 500:step]
            window_losses = {}
            for key in ("loss_det", "loss_match", "loss_distill"):
                active = [r[key] for r in window if r.get(key) is not None]
                window_losses[key] = float(np.mean(active)) if active else None
            info["trajectory"][step] = {
                **{k: row.get(k) for k in ("loss_det", "loss_match", "loss_distill", "loss_distill_weighted",
                                          "distill_weight", "update_seconds", "clip_frequency")},
                "t1px": diag["teacher_recall_1px"],
                "phase_top1_clean": clean["phase_top1"], "phase_top1_100": high["phase_top1"],
                "oracle_top1_clean": clean["oracle_retrieval_top1"], "oracle_top1_100": high["oracle_retrieval_top1"],
                "oracle_offdiagonal_cosine_clean": clean["oracle_offdiagonal_cosine"],
                "oracle_offdiagonal_cosine_100": high["oracle_offdiagonal_cosine"],
                "oracle_diagonal_cosine_clean": clean["oracle_diagonal_cosine"],
                "oracle_diagonal_cosine_100": high["oracle_diagonal_cosine"],
                "gray_ecos100": high["edge_gradient_cosine"],
                "diagnostic_sources": diag["sources"],
                "last500_mean_update_seconds": float(np.mean([r["update_seconds"] for r in window])),
                "last500_mean_losses": window_losses,
                "last500_sampling": sampling_summary(window, pair_counts=pair_rows[step - 500:step]),
            }
        for step in PROBES:
            probe = read_json(run / f"probes/step_{step:06d}.json")
            info["probes"][step] = {
                "gradient_sum_relative_l2": probe["gradient_sum_relative_l2"],
                "groups": {k: probe["groups"][k] for k in ("s1", "s2", "s3")},
            }
    for comparator in (BASE, EXP_A):
        result[EXP_B].setdefault("mean_step_time_relative_increase", {})[comparator] = {
            phase: result[EXP_B]["phases"][phase]["mean_update_seconds"]
            / result[comparator]["phases"][phase]["mean_update_seconds"] - 1
            for phase in ("all", *phases)
        }
    return result


def fmt(value, scale=1.0, signed=False) -> str:
    return "—" if value is None else f"{value * scale:{'+' if signed else ''}.3f}"


def markdown_table(headers, rows) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def metric_table(result: dict, fields: tuple[str, ...], noisy: tuple[str, ...], reference: str) -> list[str]:
    models = result["models"]
    show = ("clean", "noisy_mean", *noisy)
    labels = {"clean": "Clean", "noisy_mean": "5-Ratio Noisy Mean",
              **{k: k.removeprefix("ratio") + "×" for k in noisy}}
    as_is = {"localization_error", "detected_a", "det_a"}
    column_names = {"localization_error": "loc (px)", "detected_a": "det_a",
                    "m1": "M@1", "m3": "M@3", "m5": "M@5"}
    rows = []
    for condition in show:
        for model in models:
            values = models[model]["buckets"][condition]
            intervals = models[model].get("paired_vs", {}).get(reference, {}).get(condition, {})
            cells = []
            for field in fields:
                scale = 1 if field in as_is else 100
                value = fmt(values[field], scale)
                if field in intervals:
                    stat = intervals[field]
                    ci = ", ".join(fmt(x, scale, signed=True) for x in stat["ci95"])
                    value += f" ({fmt(stat['delta'], scale, signed=True)} [{ci}])"
                cells.append(value)
            rows.append([labels[condition], model, *cells])
    return markdown_table(["噪声档", "模型", *[column_names.get(f, f) for f in fields]], rows)


def write_report(summary: dict) -> None:
    coco = summary["coco_v3"]
    hp = summary["hpatches"]
    training = summary["training"]
    lines = [
        "# RawFeat V4 Step 3 单变量消融", "",
        "终态权重均为 30,000 updates 后的 256-pair BN 重校准版本。Run‑2 沿用既有权重。",
        "", "## 实现与验收", "",
        "- Exp A 在原噪声课程上叠加双图联合高噪采样，记录双图 ≥32× 与 ≥64× 的计数。",
        "- Exp B 在 B2 起对共享模型的 clean 描述子做同视图蒸馏。clean 前向隔离 BN 状态，"
        "标量和梯度探针记录蒸馏损失、加权范数与余弦。",
        "- 两组沿用 Run‑2 的 30k 调度和 λ_m=0.4，训练验证统一使用 V3 缓存。",
        f"- 全量 pytest 日志见 `{(OUTPUT / 'pytest.log').resolve()}`。",
        f"- Exp B 的 12 步 GPU 冒烟日志见 `{(OUTPUT / 'expB_smoke.log').resolve()}`。",
        "",
        "配对 Bootstrap 使用同一批重采样单位比较模型，共 5,000 次，区间为第 2.5 与 97.5 百分位。"
        "COCO 按源图重采样，HPatches 先在每序列内合并 5 个目标对，再按序列重采样。"
        "Noisy Mean 等权合并五个倍率。定位误差按每个模型各自有效的观测求均值，重采样保留对齐单位。"
        "结果表在括号内给出差值与 95% CI。指标以百分数显示，差值为百分点，loc 为 px，det_a 为点数。", "",
        "## COCO-V3", "",
        "256 源图、1,536 对。使用训练自动生成的终态逐对结果，subpixel=none，FP32，USAC_MAGSAC。", "",
        "### 相对 Run‑2", "",
        *metric_table(coco, (*COCO_FIELDS, "detected_a"), COCO_NOISY, BASE),
        "### 相对 V3 100k", "",
        *metric_table(coco, (*COCO_FIELDS, "detected_a"), COCO_NOISY, V3),
        "## HPatches 116-seq", "",
        "每模型每模式 3,480 对，单图 batch_size=1，FP32，USAC_MAGSAC。差值相对同一 subpixel 模式下的 Run‑2。",
        "V3 100k 参考。 " + hp["v3_reference_note"], "",
    ]
    for mode in MODES:
        lines.extend([f"### {mode}", ""])
        for group in GROUPS:
            result = hp["modes"][mode][group]
            lines.extend([f"#### {group.title()}（{result['units']} sequences）", "",
                          *metric_table(result, HP_FIELDS, hpatches.NOISY_CONDITIONS, BASE)])
    lines.extend([
        "## 训练动态", "",
        "步时来自每次更新的 CUDA 同步计时，验证、梯度探针及 checkpoint 开销在更新计时之外。"
        "Run‑2 有两次暂停续训，表中同时给出可核对的已计时下界。"
        "GPU 为共享资源，步时差包含运行期间的竞争影响。", "",
        "Run‑2 的历史诊断取自旧缓存，A/B 的诊断取自 V3 缓存。"
        "训练诊断的跨缓存差值需结合最终同缓存评测解读。",
        "Run‑2 的双图桶根据 Exp B 的相同采样重建。"
        "逐步校验了 sample_cursor、倍率最小值/均值/最大值以及四档采样桶。", "",
    ])
    lines.extend(markdown_table(
        ["模型", "训练墙钟 h", "已计时下界 h", "mean s/步", "median s/步", "B2 s/步", "C s/步", "梯度裁剪率 %"],
        [[name, fmt(info["training_wall_seconds"], 1/3600), fmt(info["recorded_seconds_minimum"], 1/3600),
          fmt(info["phases"]["all"]["mean_update_seconds"]), fmt(info["phases"]["all"]["median_update_seconds"]),
          fmt(info["phases"]["B2"]["mean_update_seconds"]), fmt(info["phases"]["C"]["mean_update_seconds"]),
          fmt(info["clip_rate"], 100)] for name, info in training.items()],
    ))
    relative = training[EXP_B]["mean_step_time_relative_increase"]
    segments = training[EXP_B].get("gpu_segments", [])
    if len(segments) > 1:
        lines.extend(["Exp B 从已核验的 checkpoint 迁移后续训，各段使用同一训练配置。", ""])
        lines.extend(markdown_table(
            ["Exp B GPU", "起止步", "mean s/步", "median s/步"],
            [[s["gpu"]["index"], f"{s['from_step']}–{s['through_step']}",
              fmt(s["mean_update_seconds"]), fmt(s["median_update_seconds"])] for s in segments],
        ))
    lines.extend(markdown_table(
        ["Exp B 步时变化 %", "全程", "A", "B1", "B2", "C"],
        [[name, *[fmt(v[phase], 100, signed=True) for phase in ("all", "A", "B1", "B2", "C")]]
         for name, v in relative.items()],
    ))
    lines.extend(markdown_table(
        ["模型", "范围", "pair 数", "双图 ≥32× %", "双图 ≥64× %", "[1,4) %", "[4,16) %", "[16,64) %", "[64,100] %"],
        [[name, scope, v["pairs"], fmt(v["both_ge32_fraction"], 100), fmt(v["both_ge64_fraction"], 100),
          *[fmt(fraction, 100) for fraction in v["view_bucket_fractions"].values()]]
         for name, info in training.items() for scope, v in info["sampling"].items()],
    ))
    lines.extend([
        "cap_100 使用 8,000–30,000 步。四个区间列以单图为分母。",
        "倍率上限为 100× 时，Exp A 的双图 ≥32× 和 ≥64× 理论占比分别约为 24.90% 和 3.82%。", "",
    ])
    trajectory = []
    for name, info in training.items():
        for step, row in info["trajectory"].items():
            window = row["last500_sampling"]
            trajectory.append([
                name, step, fmt(row["loss_det"]), fmt(row["last500_mean_losses"]["loss_det"]),
                fmt(row["loss_match"]), fmt(row["loss_distill"]), fmt(row["t1px"], 100),
                f"{fmt(row['phase_top1_clean'], 100)} / {fmt(row['phase_top1_100'], 100)}",
                f"{fmt(row['oracle_top1_clean'], 100)} / {fmt(row['oracle_top1_100'], 100)}",
                fmt(row["gray_ecos100"]), fmt(row["clip_frequency"], 100),
                fmt(row["last500_mean_update_seconds"]), fmt(window["both_ge32_fraction"], 100),
                fmt(window["both_ge64_fraction"], 100),
                " / ".join(fmt(value, 100) for value in window["view_bucket_fractions"].values()),
            ])
    lines.extend(markdown_table(
        ["模型", "步", "det", "det mean500", "match", "distill", "t1px %", "phase clean/100× %",
         "oracle clean/100× %", "ecos100", "累计裁剪 %", "mean500 s/步", "双 ≥32× mean500 %", "双 ≥64× mean500 %",
         "四档单图 mean500 %"],
        trajectory,
    ))
    lines.extend(["### 梯度探针", ""])
    probes = []
    for name, info in training.items():
        for step, probe in info["probes"].items():
            for group, values in probe["groups"].items():
                norms = values["weighted_gradient_norms"]
                probes.append([name, step, group.upper(), *[fmt(norms.get(k)) for k in ("det", "match", "gray", "distill", "total")],
                               *[fmt(values.get(k)) for k in ("cos_det_match", "cos_det_gray", "cos_distill_match", "cos_distill_det")]])
    lines.extend(markdown_table(
        ["模型", "步", "Stage", "‖g_det‖", "‖g_match‖", "‖g_gray‖", "‖g_distill‖", "‖g_total‖",
         "cos(det, match)", "cos(det, gray)", "cos(distill, match)", "cos(distill, det)"], probes,
    ))
    lines.extend(["### Best geometry 与终态", ""])
    lines.extend(markdown_table(
        ["模型", "训练验证缓存", "best 更新", "best 含噪 AUC5 %", "BN 重校准 30k 含噪 AUC5 %"],
        [[name, info["validation_cache"], info["geometry_checkpoints"]["best_step"],
          fmt(info["geometry_checkpoints"]["best_h_auc_5_noisy"], 100),
          fmt(info["geometry_checkpoints"]["bnrecal_step_30000_h_auc_5_noisy"], 100)]
         for name, info in training.items()],
    ))
    lines.extend(effect_notes(summary))
    lines.extend(["## 结果文件", "",
                  *[f"- COCO {name} 逐对结果见 `{path}`。" for name, path in coco["inputs"].items()],
                  f"- HPatches 逐对结果见 `{hp['per_pair']}`。",
                  f"- 机器可读汇总见 `{(OUTPUT / 'summary.json').resolve()}`。",
                  *[f"- {name} 的标量、diagnostics、probes 与权重见 `{info['run']}`。训练日志见 `{info['train_log']}`。"
                    for name, info in training.items()], ""])
    report = OUTPUT / "report.md"
    temporary = report.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(report)


def effect_notes(summary: dict) -> list[str]:
    lines = ["### 核心差值与退步检查", ""]
    primary = (
        ("COCO-V3", summary["coco_v3"], "h_auc_5", ("clean", "1", "64", "100", "noisy_mean")),
        ("HPatches All / none", summary["hpatches"]["modes"]["none"]["all"], "m5",
         ("clean", "ratio1", "ratio64", "ratio100", "noisy_mean")),
    )
    for protocol, scores, metric, conditions in primary:
        lines.append(f"**{protocol}**")
        lines.append("")
        for model in EXPERIMENTS:
            subset = scores["models"][model]["paired_vs"][BASE]
            effects = []
            for condition in conditions:
                value = subset[condition][metric]
                lo, hi = value["ci95"]
                direction = "下降" if hi < 0 else "上升" if lo > 0 else "区间跨零"
                effects.append(f"{condition} {fmt(value['delta'], 100, signed=True)}"
                               f" [{fmt(lo, 100, signed=True)}, {fmt(hi, 100, signed=True)}] pp（{direction}）")
            lines.append(f"- {model} · " + "、".join(effects))
        lines.append("")
    for model in EXPERIMENTS:
        row = summary["training"][model]["trajectory"][30000]
        ref = summary["training"][BASE]["trajectory"][30000]
        det = row["last500_mean_losses"]["loss_det"] - ref["last500_mean_losses"]["loss_det"]
        lines.append(f"- {model} 的末 500 步平均 detector loss 相对 Run‑2 变化 {fmt(det, signed=True)}。")
    row = summary["training"][EXP_B]["trajectory"][30000]
    lines.append(
        f"- Exp B 终态 100× oracle Top1 为 {fmt(row['oracle_top1_100'], 100)}%，"
        f"正对/非正对的描述子余弦为 {fmt(row['oracle_diagonal_cosine_100'])} / "
        f"{fmt(row['oracle_offdiagonal_cosine_100'])}。可结合上表的 oracle 轨迹检查描述子塌缩迹象。"
    )
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-workers", default=4, type=int)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU evaluation requires CUDA")
    torch.cuda.set_device(device)
    configure_fp32()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "fp32": True, "tf32": False,
        "bootstrap": {"resamples": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED,
                      "confidence_level": 0.95, "coco_unit": "source_image", "hpatches_unit": "sequence"},
        "homography": {"method": "USAC_MAGSAC", "threshold_px": 3.0, "max_iters": 10000, "confidence": 0.999},
        "training": training_summary(), "coco_v3": coco_summary(),
    }
    summary["hpatches"] = hpatches_evaluation(device, args.metric_workers)
    write_json(OUTPUT / "summary.json", summary)
    write_report(summary)
    print(f"Step 3 evaluation complete. {(OUTPUT / 'report.md').resolve()}", flush=True)


if __name__ == "__main__":
    main()
