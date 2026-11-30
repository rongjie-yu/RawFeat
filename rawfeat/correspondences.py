"""Balanced teacher and spatially uniform homography correspondence sampling."""

from __future__ import annotations

import cv2
import numpy as np


def _warp(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.reshape(0, 2).astype(np.float32)
    return cv2.perspectiveTransform(points.astype(np.float32)[None], homography.astype(np.float64))[0]


def sample_correspondences(
    teacher_a: np.ndarray,
    teacher_b: np.ndarray,
    homography_a_to_b: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    rng: np.random.Generator,
    max_points: int = 512,
    teacher_fraction: float = 0.75,
    min_spacing: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Return corresponding float pixel positions, without rounding descriptor locations."""
    height, width = valid_a.shape
    inverse = np.linalg.inv(homography_a_to_b)
    quota = round(max_points * teacher_fraction)
    first_quota = quota // 2
    points_a = np.empty((max_points, 2), dtype=np.float32)
    points_b = np.empty((max_points, 2), dtype=np.float32)
    size = 0
    counts = {"teacher_a": 0, "teacher_b": 0, "uniform": 0}

    sq = float(min_spacing * min_spacing)
    cell = max(float(min_spacing), 1e-6)
    inv_cell = 1.0 / cell
    grid_w = int(width * inv_cell) + 3
    grid_h = int(height * inv_cell) + 3
    grid_a: list[list[tuple[float, float]] | None] = [None] * (grid_w * grid_h)
    grid_b: list[list[tuple[float, float]] | None] = [None] * (grid_w * grid_h)

    def too_close(grid: list[list[tuple[float, float]] | None], x: float, y: float) -> bool:
        gx = int(x * inv_cell) + 1
        gy = int(y * inv_cell) + 1
        row_prev = (gy - 1) * grid_w + gx
        row_curr = gy * grid_w + gx
        row_next = (gy + 1) * grid_w + gx
        for idx in (
            row_prev - 1, row_prev, row_prev + 1,
            row_curr - 1, row_curr, row_curr + 1,
            row_next - 1, row_next, row_next + 1,
        ):
            bucket = grid[idx]
            if bucket is not None:
                for px, py in bucket:
                    dx = px - x
                    dy = py - y
                    if dx * dx + dy * dy < sq:
                        return True
        return False

    def insert(grid: list[list[tuple[float, float]] | None], x: float, y: float) -> None:
        idx = (int(y * inv_cell) + 1) * grid_w + (int(x * inv_cell) + 1)
        bucket = grid[idx]
        if bucket is None:
            grid[idx] = [(x, y)]
        else:
            bucket.append((x, y))

    def accept(
        candidates: np.ndarray,
        homography: np.ndarray,
        maximum: int,
        kind: str,
        *,
        reverse: bool = False,
    ) -> None:
        nonlocal size
        n = len(candidates)
        for start in range(0, n, 1024):
            if counts[kind] >= maximum or size >= max_points:
                break
            if reverse:
                chunk_b = candidates[start:start + 1024]
                chunk_a = _warp(chunk_b, homography)
            else:
                chunk_a = candidates[start:start + 1024]
                chunk_b = _warp(chunk_a, homography)
            inside = (
                (chunk_a[:, 0] >= 0) & (chunk_a[:, 0] < width)
                & (chunk_a[:, 1] >= 0) & (chunk_a[:, 1] < height)
                & (chunk_b[:, 0] >= 0) & (chunk_b[:, 0] < width)
                & (chunk_b[:, 1] >= 0) & (chunk_b[:, 1] < height)
            )
            if not inside.any():
                continue
            chunk_a = chunk_a[inside]
            chunk_b = chunk_b[inside]
            ax_i = np.clip(np.rint(chunk_a[:, 0]).astype(np.intp), 0, width - 1)
            ay_i = np.clip(np.rint(chunk_a[:, 1]).astype(np.intp), 0, height - 1)
            bx_i = np.clip(np.rint(chunk_b[:, 0]).astype(np.intp), 0, width - 1)
            by_i = np.clip(np.rint(chunk_b[:, 1]).astype(np.intp), 0, height - 1)
            valid = valid_a[ay_i, ax_i] & valid_b[by_i, bx_i]
            if not valid.any():
                continue
            ca_v = chunk_a[valid]
            cb_v = chunk_b[valid]
            for i in range(len(ca_v)):
                if counts[kind] >= maximum or size >= max_points:
                    break
                ax = float(ca_v[i, 0])
                ay = float(ca_v[i, 1])
                bx = float(cb_v[i, 0])
                by = float(cb_v[i, 1])
                if size and (too_close(grid_a, ax, ay) or too_close(grid_b, bx, by)):
                    continue
                points_a[size, 0] = ax
                points_a[size, 1] = ay
                points_b[size, 0] = bx
                points_b[size, 1] = by
                insert(grid_a, ax, ay)
                insert(grid_b, bx, by)
                size += 1
                counts[kind] += 1

    if len(teacher_a):
        a_candidates = teacher_a[rng.permutation(len(teacher_a))].astype(np.float32)
        accept(a_candidates, homography_a_to_b, first_quota, "teacher_a")
    if len(teacher_b):
        b_candidates = teacher_b[rng.permutation(len(teacher_b))].astype(np.float32)
        accept(b_candidates, inverse, quota - first_quota, "teacher_b", reverse=True)

    # Uniform spatial sampling fills the explicit 25% share and teacher shortages.
    # Rejection sampling over [0, W) x [0, H) matches the exact uniform distribution
    # over valid_a while avoiding full-image permutation of ~280k pixels.
    if size < max_points:
        for _ in range(32):
            if size >= max_points:
                break
            xs = rng.integers(0, width, size=2048)
            ys = rng.integers(0, height, size=2048)
            mask = valid_a[ys, xs]
            if not mask.any():
                continue
            cands = np.stack((xs[mask], ys[mask]), axis=1).astype(np.float32)
            accept(cands, homography_a_to_b, max_points, "uniform")

    # Fallback to exhaustive enumeration only if rejection sampling did not saturate max_points
    # (e.g., very small or sparse masks).
    if size < max_points:
        ys, xs = np.where(valid_a)
        if len(xs):
            candidates = np.stack((xs, ys), axis=1).astype(np.float32)
            candidates = candidates[rng.permutation(len(candidates))]
            accept(candidates, homography_a_to_b, max_points, "uniform")

    if size == 0:
        raise ValueError("no valid descriptor correspondences in this pair")
    return points_a[:size], points_b[:size], counts
