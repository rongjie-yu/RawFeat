"""Homography, repeatability, mutual-nearest + Lowe ratio, and paired bootstrap metrics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree


def mutual_nearest(
    descriptor_a: np.ndarray,
    descriptor_b: np.ndarray,
    *,
    lowe_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if lowe_ratio is None:
        if len(descriptor_a) == 0 or len(descriptor_b) == 0:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        similarities = descriptor_a @ descriptor_b.T
        a_to_b = similarities.argmax(axis=1)
        b_to_a = similarities.argmax(axis=0)
        a_index = np.arange(len(a_to_b))
        keep = b_to_a[a_to_b] == a_index
        return a_index[keep], a_to_b[keep]
    ratio = float(lowe_ratio)
    if not (np.isfinite(ratio) and 0.0 < ratio <= 1.0):
        raise ValueError(f"lowe_ratio must lie in (0, 1], got {lowe_ratio!r}")
    if len(descriptor_a) == 0 or len(descriptor_b) < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    similarities = descriptor_a @ descriptor_b.T
    a_to_b = similarities.argmax(axis=1)
    b_to_a = similarities.argmax(axis=0)
    a_index = np.arange(len(a_to_b))
    s1 = similarities[a_index, a_to_b]
    s2 = np.partition(similarities, -2, axis=1)[:, -2]
    d1_sq = np.maximum(0.0, 2.0 - 2.0 * s1)
    d2_sq = np.maximum(0.0, 2.0 - 2.0 * s2)
    ratio_ok = d1_sq < (ratio ** 2) * d2_sq
    keep = (b_to_a[a_to_b] == a_index) & ratio_ok
    return a_index[keep], a_to_b[keep]


def warp_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 2).astype(np.float32)
    return cv2.perspectiveTransform(points.astype(np.float32)[None], homography.astype(np.float64))[0]


def _visible(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    x, y = points[:, 0], points[:, 1]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.zeros(len(points), dtype=bool)
    clipped_x = np.clip(np.rint(x).astype(int), 0, width - 1)
    clipped_y = np.clip(np.rint(y).astype(int), 0, height - 1)
    result[inside] = mask[clipped_y[inside], clipped_x[inside]]
    return result


def pair_metrics(
    feature_a: dict[str, np.ndarray],
    feature_b: dict[str, np.ndarray],
    homography: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    *,
    reprojection_threshold: float = 3.0,
    ransac_seed: int = 2027,
    lowe_ratio: float | None = None,
) -> dict[str, float | int]:
    points_a, points_b = feature_a["points"], feature_b["points"]
    descriptor_a, descriptor_b = feature_a["descriptors"], feature_b["descriptors"]
    index_a, index_b = mutual_nearest(descriptor_a, descriptor_b, lowe_ratio=lowe_ratio)
    matched_a, matched_b = points_a[index_a], points_b[index_b]
    error = np.linalg.norm(warp_points(matched_a, homography) - matched_b, axis=1)
    true_matches = int((error <= reprojection_threshold).sum())
    precision = float(true_matches / len(error)) if len(error) else 0.0

    estimated = None
    if len(matched_a) >= 4:
        cv2.setRNGSeed(ransac_seed)
        estimated, _ = cv2.findHomography(
            matched_a,
            matched_b,
            cv2.USAC_MAGSAC,
            ransacReprojThreshold=reprojection_threshold,
            maxIters=10000,
            confidence=0.999,
        )
    height, width = valid_a.shape
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    corner_error = (
        float("inf")
        if estimated is None
        else float(np.linalg.norm(warp_points(corners, estimated) - warp_points(corners, homography), axis=1).mean())
    )

    a_warp = warp_points(points_a, homography)
    b_warp = warp_points(points_b, np.linalg.inv(homography))
    visible_a = _visible(a_warp, valid_b) & _visible(points_a, valid_a)
    visible_b = _visible(b_warp, valid_a) & _visible(points_b, valid_b)
    if len(points_b) and visible_a.any():
        vis_a = a_warp[visible_a]
        k_a = min(4, len(points_b))
        _, idx_a = cKDTree(points_b).query(vis_a, k=k_a)
        idx_a = np.asarray(idx_a, dtype=np.intp).reshape(len(vis_a), k_a)
        nearest_a = np.linalg.norm(vis_a[:, None, :] - points_b[idx_a], axis=2).min(axis=1)
    else:
        nearest_a = np.empty(0, dtype=np.float32)
    if len(points_a) and visible_b.any():
        vis_b = b_warp[visible_b]
        k_b = min(4, len(points_a))
        _, idx_b = cKDTree(points_a).query(vis_b, k=k_b)
        idx_b = np.asarray(idx_b, dtype=np.intp).reshape(len(vis_b), k_b)
        nearest_b = np.linalg.norm(vis_b[:, None, :] - points_a[idx_b], axis=2).min(axis=1)
    else:
        nearest_b = np.empty(0, dtype=np.float32)
    repeat_a = float((nearest_a <= reprojection_threshold).mean()) if len(nearest_a) else 0.0
    repeat_b = float((nearest_b <= reprojection_threshold).mean()) if len(nearest_b) else 0.0
    repeatability = (repeat_a + repeat_b) / 2
    localization = np.concatenate((
        nearest_a[nearest_a <= reprojection_threshold],
        nearest_b[nearest_b <= reprojection_threshold],
    ))
    return {
        "corner_error": corner_error,
        "h_auc_1": max(0.0, 1 - corner_error / 1),
        "h_auc_3": max(0.0, 1 - corner_error / 3),
        "h_auc_5": max(0.0, 1 - corner_error / 5),
        "repeatability": repeatability,
        "localization_error": float(localization.mean()) if len(localization) else float("nan"),
        "match_precision": precision,
        "correct_matches": true_matches,
        "detected_a": len(points_a),
        "detected_b": len(points_b),
        "matches": len(error),
    }


def paired_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    repeats: int = 5000,
    seed: int = 20261007,
) -> dict[str, float | list[float] | int | None]:
    """Paired bootstrap 95% confidence interval for mean(values_a) - mean(values_b)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("paired_bootstrap requires non-empty 1D arrays of equal length")
    n = len(a)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=repeats)
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    den_a = draws @ fin_a.astype(np.float64)
    den_b = draws @ fin_b.astype(np.float64)
    mean_a = np.divide(draws @ np.where(fin_a, a, 0.0), den_a, out=np.full(repeats, np.nan), where=den_a > 0)
    mean_b = np.divide(draws @ np.where(fin_b, b, 0.0), den_b, out=np.full(repeats, np.nan), where=den_b > 0)
    diffs = mean_a - mean_b
    diffs = diffs[np.isfinite(diffs)]
    point_a = float(np.mean(a[fin_a])) if fin_a.any() else None
    point_b = float(np.mean(b[fin_b])) if fin_b.any() else None
    return {
        "delta": None if point_a is None or point_b is None else point_a - point_b,
        "ci95": np.quantile(diffs, (0.025, 0.975)).tolist() if len(diffs) else [None, None],
        "valid_resamples": int(len(diffs)),
    }
