"""Full-resolution MID (Matching in the Dark) evaluation reusing Contract V1 and load_model."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import time
from typing import Any, Sequence

import cv2
import numpy as np
import rawpy
import torch

from .contract import apply_contract, estimate_gain
from .features import extract_features
from .model import RawFeatureExtractor, configure_cpu_threads, configure_fp32, load_model
from .sensor import BLACK_LEVEL, WHITE_BALANCE, WHITE_LEVEL


_EXPOSURE_RE = re.compile(
    r"^(?P<view>\d+)_(?P<code>[^_]+)_(?P<iso>\d+)_(?P<shutter>[0-9.]+)_(?P<split>Indoor|Outdoor)\.cr2$",
    re.IGNORECASE,
)

# 1-ADU normalized scale for 14-bit Canon EOS 5D Mark IV: 1 / (16383 - 2048) ≈ 6.976e-5.
CANON_14BIT_LUM_FLOOR = 1.0 / float(WHITE_LEVEL - BLACK_LEVEL)
GAIN_MODES = ("hdr_slam_auto", "physical_ratio")


@dataclass(frozen=True)
class HdrSlamNormParams:
    target_log_avg: float = 0.08
    sigma_max: float = 0.012
    soft_knee: float = 0.35
    lum_floor: float = CANON_14BIT_LUM_FLOOR


@dataclass(frozen=True)
class MidIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, float, float, float]

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def dist(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64)


@dataclass(frozen=True)
class MidExposurePair:
    iso: int
    shutter: float
    ratio: float
    view1_path: Path
    view2_path: Path
    is_reference: bool = False


@dataclass(frozen=True)
class MidScene:
    name: str
    split: str
    scene_dir: Path
    view1_id: str
    view2_id: str
    ref_iso: int
    ref_shutter: float
    ref_pair: MidExposurePair
    exposure_pairs: tuple[MidExposurePair, ...]
    R_gt: np.ndarray
    t_gt: np.ndarray


def parse_mid_intrinsics(path: str | Path) -> MidIntrinsics:
    """Parse the official MID Intrinsic text file."""
    text = Path(path).read_text(encoding="utf-8")

    def _find_float(key: str) -> float:
        m = re.search(rf"{key}\s*=\s*([+-]?[0-9.eE+-]+)", text)
        if not m:
            raise ValueError(f"Missing {key!r} in MID intrinsics file: {path}")
        return float(m.group(1))

    size_m = re.search(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", text)
    if not size_m:
        raise ValueError(f"Missing image size in MID intrinsics file: {path}")
    dist_m = re.search(r"distCoeffs\s*=\s*\(([^)]+)\)", text)
    if not dist_m:
        raise ValueError(f"Missing distCoeffs in MID intrinsics file: {path}")
    coeffs = tuple(float(v.strip()) for v in dist_m.group(1).split(","))
    if len(coeffs) != 4:
        raise ValueError(f"Expected 4 distCoeffs in {path}, got {len(coeffs)}")

    return MidIntrinsics(
        width=int(size_m.group(1)),
        height=int(size_m.group(2)),
        fx=_find_float("focallength_x"),
        fy=_find_float("focallength_y"),
        cx=_find_float("x0"),
        cy=_find_float("y0"),
        dist_coeffs=coeffs,
    )


def _parse_cr2_name(path: Path) -> tuple[str, int, float, str]:
    m = _EXPOSURE_RE.match(path.name)
    if not m:
        raise ValueError(f"Unexpected MID CR2 filename: {path.name}")
    return m.group("view"), int(m.group("iso")), float(m.group("shutter")), m.group("split")


def load_mid_scene(scene_dir: str | Path, *, name: str | None = None) -> MidScene:
    """Load one MID scene directory (2 views, 48 exposure pairs, reference pair, GT pose)."""
    scene_path = Path(scene_dir)
    if not scene_path.is_dir():
        raise FileNotFoundError(f"MID scene directory not found: {scene_path}")

    split = scene_path.parent.name
    scene_name = name or f"{split}/{scene_path.name}"
    view_dirs = sorted(d for d in scene_path.iterdir() if d.is_dir() and d.name.isdigit())
    if len(view_dirs) != 2:
        raise ValueError(f"Expected 2 numeric view dirs in {scene_path}, found {[d.name for d in view_dirs]}")
    v1_dir, v2_dir = view_dirs
    v1_id, v2_id = v1_dir.name, v2_dir.name

    refs: dict[str, tuple[Path, int, float]] = {}
    for cr2 in sorted(scene_path.glob("*.cr2")):
        vid, iso, shutter, _ = _parse_cr2_name(cr2)
        refs[vid] = (cr2, iso, shutter)
    if v1_id not in refs or v2_id not in refs:
        raise FileNotFoundError(f"Missing reference .cr2 files for views ({v1_id}, {v2_id}) in {scene_path}")
    ref1_path, ref1_iso, ref1_shutter = refs[v1_id]
    ref2_path, _, _ = refs[v2_id]
    ref_exposure = float(ref1_iso) * float(ref1_shutter)
    ref_pair = MidExposurePair(ref1_iso, ref1_shutter, 1.0, ref1_path, ref2_path, is_reference=True)

    def _index_view(vdir: Path) -> dict[tuple[int, float], Path]:
        return {
            (iso, shutter): cr2
            for cr2 in sorted(vdir.glob("*.cr2"))
            for _, iso, shutter, _ in (_parse_cr2_name(cr2),)
        }

    v1_map, v2_map = _index_view(v1_dir), _index_view(v2_dir)
    common_keys = sorted(set(v1_map) & set(v2_map), key=lambda k: (k[1], k[0]))
    if not common_keys:
        raise ValueError(f"No matching exposure pairs found in {scene_path}")

    exposure_pairs = tuple(
        MidExposurePair(
            iso=iso,
            shutter=shutter,
            ratio=ref_exposure / (float(iso) * float(shutter)),
            view1_path=v1_map[(iso, shutter)],
            view2_path=v2_map[(iso, shutter)],
        )
        for iso, shutter in common_keys
    )

    gt_dir = scene_path / "GT_Correspondence"
    R_gt = np.load(gt_dir / "R_GT.npy").astype(np.float64)
    t_gt = np.load(gt_dir / "T_GT.npy").astype(np.float64).reshape(3)
    t_norm = float(np.linalg.norm(t_gt))
    if t_norm > 0:
        t_gt = t_gt / t_norm

    return MidScene(
        name=scene_name,
        split=split,
        scene_dir=scene_path,
        view1_id=v1_id,
        view2_id=v2_id,
        ref_iso=ref1_iso,
        ref_shutter=ref1_shutter,
        ref_pair=ref_pair,
        exposure_pairs=exposure_pairs,
        R_gt=R_gt,
        t_gt=t_gt,
    )


def discover_mid_scenes(
    mid_root: str | Path,
    *,
    scenes: Sequence[str] | None = None,
    scenes_file: str | Path | None = None,
) -> list[MidScene]:
    root = Path(mid_root)
    rel_names: list[str] = []
    if scenes:
        rel_names.extend(str(s).strip() for s in scenes if str(s).strip())
    elif scenes_file is not None:
        for line in Path(scenes_file).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                rel_names.append(s)
    else:
        for split in ("Indoor", "Outdoor"):
            split_dir = root / split
            if not split_dir.is_dir():
                continue
            pair_dirs = sorted(
                (d for d in split_dir.iterdir() if d.is_dir() and d.name.startswith("pair")),
                key=lambda d: int(d.name[4:]) if d.name[4:].isdigit() else d.name,
            )
            rel_names.extend(f"{split}/{d.name}" for d in pair_dirs)
    return [load_mid_scene(root / rel, name=rel) for rel in rel_names]


def load_mid_raw_planes(
    cr2_path: str | Path,
    *,
    black_level: float | None = None,
    white_level: float | None = None,
) -> np.ndarray:
    """Decode CR2 into signed black-level-normalized RGGB planes (4, H/2, W/2) using CR2 metadata."""
    with rawpy.imread(str(cr2_path)) as raw:
        visible = np.asarray(raw.raw_image_visible, dtype=np.float32)
        pat = np.asarray(raw.raw_pattern, dtype=np.int64)
        if black_level is None:
            bl_ch = raw.black_level_per_channel
            bl = (
                float(bl_ch[int(pat[0, 0])]),
                float(bl_ch[int(pat[0, 1])]),
                float(bl_ch[int(pat[1, 0])]),
                float(bl_ch[int(pat[1, 1])]),
            )
        else:
            bl = (float(black_level),) * 4
        wl = float(raw.white_level) if white_level is None else float(white_level)

    height = (visible.shape[0] // 8) * 8
    width = (visible.shape[1] // 8) * 8
    cropped = visible[:height, :width]
    return np.stack(
        (
            (cropped[0::2, 0::2] - bl[0]) / (wl - bl[0]),
            (cropped[0::2, 1::2] - bl[1]) / (wl - bl[1]),
            (cropped[1::2, 0::2] - bl[2]) / (wl - bl[2]),
            (cropped[1::2, 1::2] - bl[3]) / (wl - bl[3]),
        ),
        axis=0,
    ).astype(np.float32, copy=False)


def compute_hdr_slam_gain(
    normalized_planes: np.ndarray,
    *,
    white_balance: tuple[float, float, float, float] = WHITE_BALANCE,
    params: HdrSlamNormParams = HdrSlamNormParams(),
) -> float:
    """Estimate frame-0 locked scalar gain g0 via Contract V1 with MID's WB and 14-bit lum floor."""
    p = torch.from_numpy(np.ascontiguousarray(normalized_planes, dtype=np.float32))
    info = estimate_gain(
        p,
        white_balance,
        L_target=params.target_log_avg,
        sigma_max=params.sigma_max,
        eps_L=params.lum_floor,
    )
    return float(info["g0"].item())


def pack_planes_with_gain(
    normalized_planes: np.ndarray,
    *,
    gain: float,
    white_balance: tuple[float, float, float, float] = WHITE_BALANCE,
    soft_knee: float = 1.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Apply channel gains and optional Contract V1 soft-knee compression."""
    p = torch.from_numpy(np.ascontiguousarray(normalized_planes, dtype=np.float32)).unsqueeze(0).to(
        device=device, dtype=torch.float32
    )
    return apply_contract(p, white_balance, float(gain), soft_knee=float(soft_knee))


def prepare_mid_pair_tensors(
    pair: MidExposurePair,
    *,
    gain_mode: str = "hdr_slam_auto",
    norm_params: HdrSlamNormParams = HdrSlamNormParams(),
    black_level: float | None = None,
    white_level: float | None = None,
    white_balance: tuple[float, float, float, float] = WHITE_BALANCE,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Decode and normalize a MID stereo pair, returning (t1, t2, applied_gain)."""
    if gain_mode not in GAIN_MODES:
        raise ValueError(f"Unknown gain_mode {gain_mode!r}; expected one of {GAIN_MODES}")
    p1 = load_mid_raw_planes(pair.view1_path, black_level=black_level, white_level=white_level)
    p2 = load_mid_raw_planes(pair.view2_path, black_level=black_level, white_level=white_level)
    if gain_mode == "hdr_slam_auto":
        applied_gain = compute_hdr_slam_gain(p1, white_balance=white_balance, params=norm_params)
        knee = norm_params.soft_knee
    else:
        applied_gain = float(pair.ratio)
        knee = 1.0
    t1 = pack_planes_with_gain(p1, gain=applied_gain, white_balance=white_balance, soft_knee=knee, device=device)
    t2 = pack_planes_with_gain(p2, gain=applied_gain, white_balance=white_balance, soft_knee=knee, device=device)
    return t1, t2, applied_gain


def mutual_cosine_matches(
    desc1: np.ndarray,
    desc2: np.ndarray,
    *,
    min_cosine: float = 0.0,
    ratio: float = 0.9,
) -> np.ndarray:
    """Bidirectional mutual NN + bidirectional L2 ratio test matching HDR-SLAM."""
    n1, n2 = len(desc1), len(desc2)
    if n1 == 0 or n2 == 0 or (ratio < 1.0 and (n1 < 2 or n2 < 2)):
        return np.empty((0, 2), dtype=np.int64)
    sim = desc1 @ desc2.T

    if n2 >= 2:
        fwd_part = np.argpartition(-sim, 1, axis=1)[:, :2]
        fwd_vals = np.take_along_axis(sim, fwd_part, axis=1)
        swap = (fwd_vals[:, 1] > fwd_vals[:, 0]) | (
            (fwd_vals[:, 1] == fwd_vals[:, 0]) & (fwd_part[:, 1] < fwd_part[:, 0])
        )
        fwd_idx = np.where(swap, fwd_part[:, 1], fwd_part[:, 0])
        fwd_best = np.where(swap, fwd_vals[:, 1], fwd_vals[:, 0])
        fwd_second = np.where(swap, fwd_vals[:, 0], fwd_vals[:, 1])
    else:
        fwd_idx = np.zeros(n1, dtype=np.int64)
        fwd_best = sim[:, 0]
        fwd_second = np.full(n1, -np.inf, dtype=np.float32)

    if n1 >= 2:
        rev_part = np.argpartition(-sim, 1, axis=0)[:2, :]
        rev_vals = np.take_along_axis(sim, rev_part, axis=0)
        swap = (rev_vals[1, :] > rev_vals[0, :]) | (
            (rev_vals[1, :] == rev_vals[0, :]) & (rev_part[1, :] < rev_part[0, :])
        )
        rev_idx = np.where(swap, rev_part[1, :], rev_part[0, :])
        rev_second = np.where(swap, rev_vals[0, :], rev_vals[1, :])
    else:
        rev_idx = np.zeros(n2, dtype=np.int64)
        rev_second = np.full(n2, -np.inf, dtype=np.float32)

    src_indices = np.arange(n1, dtype=np.int64)
    mutual = (rev_idx[fwd_idx] == src_indices) & (fwd_best >= min_cosine)
    if ratio < 1.0:
        best_dist2 = np.maximum(0.0, 1.0 - fwd_best)
        second_dist2 = np.maximum(0.0, 1.0 - np.maximum(fwd_second, rev_second[fwd_idx]))
        mutual &= best_dist2 < (ratio * ratio) * second_dist2
    kept_src, kept_dst = src_indices[mutual], fwd_idx[mutual]
    return np.stack((kept_src, kept_dst), axis=1) if kept_src.size else np.empty((0, 2), dtype=np.int64)


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    trace = float(np.trace(R_est.T @ R_gt))
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) * 0.5)))))


def translation_error_deg(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    t1 = np.asarray(t_est, dtype=np.float64).reshape(3)
    t2 = np.asarray(t_gt, dtype=np.float64).reshape(3)
    n1, n2 = float(np.linalg.norm(t1)), float(np.linalg.norm(t2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 180.0
    return float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(t1, t2)) / (n1 * n2))))))


def estimate_relative_pose(
    pts1: np.ndarray,
    pts2: np.ndarray,
    intrinsics: MidIntrinsics,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    *,
    ransac_threshold: float = 0.00015,
    ransac_prob: float = 0.999,
    ransac_max_iters: int = 10000,
) -> dict[str, Any]:
    """Estimate relative camera pose via 5-point RANSAC and compute angular errors."""
    num_matches = int(len(pts1))
    fail = {
        "success": False,
        "num_matches": num_matches,
        "num_inliers": 0,
        "rot_err_deg": 180.0,
        "trans_err_deg": 180.0,
        "pose_err_deg": 180.0,
    }
    if num_matches < 5:
        return fail
    p1n = cv2.undistortPoints(np.asarray(pts1, dtype=np.float64).reshape(-1, 1, 2), intrinsics.K, intrinsics.dist).reshape(-1, 2)
    p2n = cv2.undistortPoints(np.asarray(pts2, dtype=np.float64).reshape(-1, 1, 2), intrinsics.K, intrinsics.dist).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(
        p1n, p2n, np.eye(3, dtype=np.float64), method=cv2.RANSAC,
        prob=ransac_prob, threshold=ransac_threshold, maxIters=ransac_max_iters,
    )
    if E is None or mask is None or E.size < 9:
        return fail

    best_inliers, best_R, best_t = -1, None, None
    for idx in range(E.shape[0] // 3):
        inliers, R_cand, t_cand, _ = cv2.recoverPose(
            E[3 * idx : 3 * (idx + 1), :], p1n, p2n, np.eye(3, dtype=np.float64), mask=mask.copy()
        )
        if int(inliers) > best_inliers:
            best_inliers, best_R, best_t = int(inliers), R_cand, t_cand.reshape(3)
    if best_R is None or best_t is None or best_inliers <= 0:
        return fail

    rot_err = rotation_error_deg(best_R, R_gt)
    trans_err = translation_error_deg(best_t, t_gt)
    return {
        "success": True,
        "num_matches": num_matches,
        "num_inliers": best_inliers,
        "rot_err_deg": rot_err,
        "trans_err_deg": trans_err,
        "pose_err_deg": max(rot_err, trans_err),
    }


def summarize_mid_results(
    scene_results: Sequence[dict[str, Any]],
    *,
    taus: Sequence[float] = (5.0, 10.0, 20.0, 30.0),
    curve_taus: Sequence[float] = tuple(float(t) for t in range(1, 31)),
) -> dict[str, Any]:
    """Compute MID paper N_tau metrics per scene and aggregated by split."""
    def _agg_split(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"num_scenes": 0}
        n_tau = {f"{t:g}": float(np.mean([s["n_tau"][f"{t:g}"] for s in items])) for t in taus}
        n_tau_std = {f"{t:g}": float(np.std([s["n_tau"][f"{t:g}"] for s in items])) for t in taus}
        curve = {f"{t:g}": float(np.mean([s["curve"][f"{t:g}"] for s in items])) for t in curve_taus}
        all_pairs = [p for s in items for p in s["pairs"]]
        grid_map: dict[tuple[float, int], list[float]] = {}
        for p in all_pairs:
            grid_map.setdefault((float(p["shutter"]), int(p["iso"])), []).append(float(p["pose_err_deg"]))
        exposure_grid = [
            {
                "shutter": sh,
                "iso": iso,
                "count": len(errs),
                "mean_pose_err_deg": float(np.mean(errs)),
                "median_pose_err_deg": float(np.median(errs)),
                "n_5": float(np.mean([e < 5.0 for e in errs])),
            }
            for (sh, iso), errs in sorted(grid_map.items())
        ]
        ref_errs = [s["ref_pair"]["pose_err_deg"] for s in items if s.get("ref_pair") is not None]
        return {
            "num_scenes": len(items),
            "num_pairs": len(all_pairs),
            "n_tau": n_tau,
            "n_tau_std": n_tau_std,
            "curve": curve,
            "mean_kpts": float(np.mean([(p["kpts1"] + p["kpts2"]) * 0.5 for p in all_pairs])),
            "mean_matches": float(np.mean([p["num_matches"] for p in all_pairs])),
            "mean_inliers": float(np.mean([p["num_inliers"] for p in all_pairs])),
            "ref_n_5": float(np.mean([e < 5.0 for e in ref_errs])) if ref_errs else None,
            "ref_median_err_deg": float(np.median(ref_errs)) if ref_errs else None,
            "exposure_grid": exposure_grid,
        }

    enriched = []
    for scene in scene_results:
        errs = [float(p["pose_err_deg"]) for p in scene["pairs"]]
        enriched.append({
            **scene,
            "n_tau": {f"{t:g}": float(np.mean([e < t for e in errs])) if errs else 0.0 for t in taus},
            "curve": {f"{t:g}": float(np.mean([e < t for e in errs])) if errs else 0.0 for t in curve_taus},
        })
    indoor = [s for s in enriched if s["split"].lower() == "indoor"]
    outdoor = [s for s in enriched if s["split"].lower() == "outdoor"]
    return {
        "splits": {"Indoor": _agg_split(indoor), "Outdoor": _agg_split(outdoor), "All": _agg_split(enriched)},
        "scenes": enriched,
    }


def format_mid_markdown_report(summary: dict[str, Any], *, checkpoint: str | Path, eval_config: dict[str, Any]) -> str:
    lines = [
        "# MID Full-Resolution Evaluation Report",
        "",
        f"- **Checkpoint**: `{checkpoint}`",
        f"- **Gain Mode**: `{eval_config.get('gain_mode', 'hdr_slam_auto')}`",
        f"- **Threshold / Max points**: `{eval_config['threshold']}` / `{eval_config['max_points']}`",
        f"- **Matcher**: mutual NN + bidirectional L2 ratio `{eval_config['match_ratio']}`, `min_cosine={eval_config['min_cosine']}`",
        f"- **RANSAC**: OpenCV 5-point (`threshold={eval_config['ransac_threshold']}`, `prob={eval_config['ransac_prob']}`, `maxIters={eval_config['ransac_max_iters']}`)",
        "",
        "## Split Summary ($N_\\tau$)",
        "",
        "| Split | Scenes | Pairs | $N_{5^\\circ}$ | $N_{10^\\circ}$ | $N_{20^\\circ}$ | Mean Kpts | Mean Matches | Mean Inliers | Ref $N_{5^\\circ}$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name in ("Indoor", "Outdoor", "All"):
        s = summary["splits"][split_name]
        if s.get("num_scenes", 0) == 0:
            continue
        ref_str = f"{s['ref_n_5']:.3f}" if s.get("ref_n_5") is not None else "-"
        lines.append(
            f"| {split_name} | {s['num_scenes']} | {s['num_pairs']} | "
            f"**{s['n_tau']['5']:.3f}** | {s['n_tau']['10']:.3f} | {s['n_tau']['20']:.3f} | "
            f"{s['mean_kpts']:.1f} | {s['mean_matches']:.1f} | {s['mean_inliers']:.1f} | {ref_str} |"
        )
    lines.extend(["", "## Per-Scene Summary", "", "| Scene | Pairs | $N_{5^\\circ}$ | $N_{10^\\circ}$ | $N_{20^\\circ}$ | Ref Err (°) |", "|---|---:|---:|---:|---:|---:|"])
    for scene in summary["scenes"]:
        ref = scene.get("ref_pair")
        ref_err = f"{ref['pose_err_deg']:.2f}" if ref is not None else "-"
        lines.append(
            f"| {scene['name']} | {len(scene['pairs'])} | "
            f"{scene['n_tau']['5']:.3f} | {scene['n_tau']['10']:.3f} | {scene['n_tau']['20']:.3f} | {ref_err} |"
        )
    return "\n".join(lines) + "\n"


@torch.no_grad()
def _extract_from_packed(
    model: RawFeatureExtractor,
    packed_cpu: torch.Tensor,
    *,
    device: torch.device,
    threshold: float,
    max_points: int,
    nms_radius: int,
    border: int,
    subpixel: str,
) -> tuple[np.ndarray, np.ndarray]:
    packed = packed_cpu.to(device=device, non_blocking=(device.type == "cuda"))
    output = model(packed)
    feat = extract_features(
        output["logits"], output["descriptors"],
        threshold=threshold, nms_radius=nms_radius, max_points=max_points, border=border, subpixel=subpixel,
    )[0]
    return feat["points"].detach().cpu().numpy().astype(np.float32), feat["descriptors"].detach().cpu().numpy().astype(np.float32)


def _match_and_pose(
    pair: MidExposurePair,
    applied_gain: float,
    pts1: np.ndarray,
    desc1: np.ndarray,
    pts2: np.ndarray,
    desc2: np.ndarray,
    intrinsics: MidIntrinsics,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    *,
    min_cosine: float,
    match_ratio: float,
    ransac_threshold: float,
    ransac_prob: float,
    ransac_max_iters: int,
) -> dict[str, Any]:
    matches = mutual_cosine_matches(desc1, desc2, min_cosine=min_cosine, ratio=match_ratio)
    m_pts1 = pts1[matches[:, 0]] if len(matches) else np.empty((0, 2), dtype=np.float32)
    m_pts2 = pts2[matches[:, 1]] if len(matches) else np.empty((0, 2), dtype=np.float32)
    pose = estimate_relative_pose(
        m_pts1, m_pts2, intrinsics, R_gt, t_gt,
        ransac_threshold=ransac_threshold, ransac_prob=ransac_prob, ransac_max_iters=ransac_max_iters,
    )
    return {
        "iso": pair.iso,
        "shutter": pair.shutter,
        "ratio": pair.ratio,
        "applied_gain": float(applied_gain),
        "is_reference": pair.is_reference,
        "kpts1": int(len(pts1)),
        "kpts2": int(len(pts2)),
        **pose,
    }


def run_mid_eval(
    checkpoint: str | Path,
    *,
    mid_root: str | Path = "/homes/rongjie/datasets/mid",
    output_dir: str | Path,
    intrinsics_path: str | Path | None = None,
    scenes_file: str | Path | None = None,
    scenes: Sequence[str] | None = None,
    all_scenes: bool = False,
    device: str = "auto",
    gain_mode: str = "hdr_slam_auto",
    norm_params: HdrSlamNormParams = HdrSlamNormParams(),
    threshold: float = 0.0005,
    max_points: int = 2000,
    nms_radius: int = 4,
    border: int = 8,
    subpixel: str = "none",
    match_ratio: float = 0.9,
    min_cosine: float = 0.0,
    ransac_threshold: float = 0.00015,
    ransac_prob: float = 0.999,
    ransac_max_iters: int = 10000,
    workers: int = 4,
    prefetch: int = 4,
    stage_dir: str | Path | None = None,
    max_pairs_per_scene: int | None = None,
    no_ref: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run pipelined full-resolution MID evaluation with optional SSD staging and scene resume."""
    configure_cpu_threads()
    configure_fp32()
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    root = Path(mid_root)
    intrinsics = parse_mid_intrinsics(intrinsics_path or (root / "Intrinsic"))

    resolved_scenes_file = Path(scenes_file) if scenes_file is not None else None
    if resolved_scenes_file is None and not scenes and not all_scenes:
        default_file = root / "scenes_16.txt"
        if default_file.is_file():
            resolved_scenes_file = default_file
    scene_list = discover_mid_scenes(root, scenes=scenes, scenes_file=resolved_scenes_file)
    if not scene_list:
        raise RuntimeError(f"No MID scenes discovered under {root}")

    eval_config = {
        "gain_mode": gain_mode,
        "norm_target_log_avg": norm_params.target_log_avg,
        "norm_sigma_max": norm_params.sigma_max,
        "norm_soft_knee": norm_params.soft_knee,
        "norm_lum_floor": norm_params.lum_floor,
        "threshold": threshold,
        "max_points": max_points,
        "nms_radius": nms_radius,
        "border": border,
        "subpixel": subpixel,
        "match_ratio": match_ratio,
        "min_cosine": min_cosine,
        "ransac_threshold": ransac_threshold,
        "ransac_prob": ransac_prob,
        "ransac_max_iters": ransac_max_iters,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_path = out_path / "results.json"
    existing: dict[str, dict[str, Any]] = {}
    if resume and results_path.is_file():
        prev = json.loads(results_path.read_text(encoding="utf-8"))
        existing = {sc["name"]: sc for sc in prev.get("scenes", [])}
        print(f"[MID] Resume enabled: reusing {len(existing)} completed scenes", flush=True)

    model = load_model(checkpoint, target_device, deploy=True)
    scene_results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    num_workers = max(1, int(workers))
    prefetch_limit = max(1, int(prefetch))

    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        stack.callback(cv2.setNumThreads, prev_cv_threads)
        decode_pool = stack.enter_context(ThreadPoolExecutor(max_workers=num_workers))
        pose_pool = stack.enter_context(ThreadPoolExecutor(max_workers=num_workers))
        for s_idx, scene in enumerate(scene_list, start=1):
            if scene.name in existing:
                reused = existing[scene.name]
                scene_results.append(reused)
                print(f"  [{s_idx}/{len(scene_list)}] {scene.name:16s} | REUSED (N@5={reused['n_tau']['5']:.3f})", flush=True)
                continue

            s_t0 = time.perf_counter()
            staged_dir: Path | None = None
            active_scene = scene
            try:
                if stage_dir is not None:
                    staged_dir = Path(stage_dir) / scene.name
                    if staged_dir.exists():
                        shutil.rmtree(staged_dir)
                    staged_dir.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(scene.scene_dir, staged_dir)
                    active_scene = load_mid_scene(staged_dir, name=scene.name)

                pairs_to_run = list(active_scene.exposure_pairs)
                if max_pairs_per_scene is not None:
                    pairs_to_run = pairs_to_run[:max_pairs_per_scene]
                all_jobs = ([] if no_ref else [active_scene.ref_pair]) + pairs_to_run

                decode_q: deque[tuple[MidExposurePair, Future[tuple[torch.Tensor, torch.Tensor, float]]]] = deque()
                job_iter = iter(all_jobs)

                def _fill() -> None:
                    while len(decode_q) < prefetch_limit:
                        try:
                            p = next(job_iter)
                        except StopIteration:
                            break
                        decode_q.append((
                            p,
                            decode_pool.submit(
                                prepare_mid_pair_tensors, p, gain_mode=gain_mode, norm_params=norm_params, device="cpu"
                            ),
                        ))

                _fill()
                pose_futures: list[tuple[MidExposurePair, Future[dict[str, Any]]]] = []
                while decode_q:
                    pair, dec_fut = decode_q.popleft()
                    t1_cpu, t2_cpu, applied_gain = dec_fut.result()
                    _fill()
                    pts1, desc1 = _extract_from_packed(
                        model, t1_cpu, device=target_device, threshold=threshold,
                        max_points=max_points, nms_radius=nms_radius, border=border, subpixel=subpixel,
                    )
                    del t1_cpu
                    pts2, desc2 = _extract_from_packed(
                        model, t2_cpu, device=target_device, threshold=threshold,
                        max_points=max_points, nms_radius=nms_radius, border=border, subpixel=subpixel,
                    )
                    del t2_cpu
                    pose_futures.append((
                        pair,
                        pose_pool.submit(
                            _match_and_pose, pair, applied_gain, pts1, desc1, pts2, desc2,
                            intrinsics, active_scene.R_gt, active_scene.t_gt,
                            min_cosine=min_cosine, match_ratio=match_ratio,
                            ransac_threshold=ransac_threshold, ransac_prob=ransac_prob,
                            ransac_max_iters=ransac_max_iters,
                        ),
                    ))

                ref_res, pair_records = None, []
                for pair, pfut in pose_futures:
                    res = pfut.result()
                    if pair.is_reference:
                        ref_res = res
                    else:
                        pair_records.append(res)
            finally:
                if staged_dir is not None and staged_dir.exists():
                    shutil.rmtree(staged_dir, ignore_errors=True)

            elapsed = time.perf_counter() - s_t0
            n5 = float(np.mean([r["pose_err_deg"] < 5.0 for r in pair_records])) if pair_records else 0.0
            print(f"  [{s_idx}/{len(scene_list)}] {scene.name:16s} | {len(pair_records)} pairs in {elapsed:.1f}s | N@5={n5:.3f}", flush=True)
            scene_results.append({
                "name": scene.name,
                "split": scene.split,
                "ref_iso": scene.ref_iso,
                "ref_shutter": scene.ref_shutter,
                "ref_pair": ref_res,
                "pairs": pair_records,
                "elapsed_sec": elapsed,
            })

            summary = summarize_mid_results(scene_results)
            payload = {
                "checkpoint": str(checkpoint),
                "mid_root": str(root),
                "eval_config": eval_config,
                "elapsed_sec": time.perf_counter() - t_start,
                **summary,
            }
            tmp_json = results_path.with_name(results_path.name + ".tmp")
            tmp_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp_json.replace(results_path)
            report_path = out_path / "report.md"
            tmp_md = report_path.with_name(report_path.name + ".tmp")
            tmp_md.write_text(
                format_mid_markdown_report(summary, checkpoint=checkpoint, eval_config=eval_config),
                encoding="utf-8",
            )
            tmp_md.replace(report_path)

    final = summarize_mid_results(scene_results)
    return {
        "checkpoint": str(checkpoint),
        "output_dir": str(out_path),
        "splits": {k: {m: v[m] for m in ("num_scenes", "num_pairs", "n_tau") if m in v} for k, v in final["splits"].items()},
        "elapsed_sec": time.perf_counter() - t_start,
    }
