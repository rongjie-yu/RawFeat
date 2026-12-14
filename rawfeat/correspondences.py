"""Balanced teacher and spatially uniform homography correspondence sampling."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

import cv2
import numpy as np


_CPP_SOURCE = r"""
#include <cstdint>

extern "C" int64_t filter_pairs_spatial_hash(
    const float* ca, const float* cb, int64_t n,
    float* pts_a, float* pts_b,
    int32_t* head_a, int32_t* head_b,
    int32_t* next_a, int32_t* next_b,
    int64_t size, int64_t limit,
    int64_t grid_w, double inv_cell, double sq
) {
    auto too_close = [&](const int32_t* head, const int32_t* nxt, const float* pts, double x, double y) -> bool {
        int64_t gx = static_cast<int64_t>(x * inv_cell) + 1;
        int64_t gy = static_cast<int64_t>(y * inv_cell) + 1;
        for (int64_t dy_c = -1; dy_c <= 1; ++dy_c) {
            int64_t row = (gy + dy_c) * grid_w + gx;
            for (int64_t dx_c = -1; dx_c <= 1; ++dx_c) {
                for (int32_t p = head[row + dx_c]; p >= 0; p = nxt[p]) {
                    double dx = static_cast<double>(pts[2 * p]) - x;
                    double dy = static_cast<double>(pts[2 * p + 1]) - y;
                    if (dx * dx + dy * dy < sq) return true;
                }
            }
        }
        return false;
    };
    for (int64_t i = 0; i < n && size < limit; ++i) {
        double ax = static_cast<double>(ca[2 * i]);
        double ay = static_cast<double>(ca[2 * i + 1]);
        double bx = static_cast<double>(cb[2 * i]);
        double by = static_cast<double>(cb[2 * i + 1]);
        if (size && (too_close(head_a, next_a, pts_a, ax, ay) || too_close(head_b, next_b, pts_b, bx, by))) {
            continue;
        }
        pts_a[2 * size] = ca[2 * i];
        pts_a[2 * size + 1] = ca[2 * i + 1];
        pts_b[2 * size] = cb[2 * i];
        pts_b[2 * size + 1] = cb[2 * i + 1];
        int64_t idx_a = (static_cast<int64_t>(ay * inv_cell) + 1) * grid_w + (static_cast<int64_t>(ax * inv_cell) + 1);
        int64_t idx_b = (static_cast<int64_t>(by * inv_cell) + 1) * grid_w + (static_cast<int64_t>(bx * inv_cell) + 1);
        next_a[size] = head_a[idx_a];
        head_a[idx_a] = static_cast<int32_t>(size);
        next_b[size] = head_b[idx_b];
        head_b[idx_b] = static_cast<int32_t>(size);
        ++size;
    }
    return size;
}
"""

_CPP_LOCK = threading.Lock()
_CPP_LOADED = False
_CPP_FILTER: Any = None


def _get_cpp_filter() -> Any:
    """Compile and cache the tiny C++ spatial-hash inner loop once; return None on failure."""
    global _CPP_LOADED, _CPP_FILTER
    if _CPP_LOADED:
        return _CPP_FILTER
    with _CPP_LOCK:
        if _CPP_LOADED:
            return _CPP_FILTER
        _CPP_LOADED = True
        compiler = shutil.which("g++") or shutil.which("c++")
        if compiler is None:
            return None
        try:
            cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rawfeat"
            cache_root.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(_CPP_SOURCE.encode()).hexdigest()[:16]
            so_path = cache_root / f"corr_hash_{digest}.so"
            if not so_path.is_file():
                pid = os.getpid()
                src_tmp = cache_root / f".corr_hash_{digest}_{pid}.cpp"
                so_tmp = cache_root / f".corr_hash_{digest}_{pid}.so"
                src_tmp.write_text(_CPP_SOURCE)
                try:
                    subprocess.run(
                        [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(src_tmp), "-o", str(so_tmp)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    os.replace(so_tmp, so_path)
                finally:
                    src_tmp.unlink(missing_ok=True)
                    so_tmp.unlink(missing_ok=True)
            lib = ctypes.CDLL(str(so_path))
            fn = lib.filter_pairs_spatial_hash
            f_ptr = ctypes.POINTER(ctypes.c_float)
            i32_ptr = ctypes.POINTER(ctypes.c_int32)
            fn.argtypes = [
                f_ptr, f_ptr, ctypes.c_int64,
                f_ptr, f_ptr,
                i32_ptr, i32_ptr, i32_ptr, i32_ptr,
                ctypes.c_int64, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_double, ctypes.c_double,
            ]
            fn.restype = ctypes.c_int64
            _CPP_FILTER = fn
        except Exception:
            _CPP_FILTER = None
        return _CPP_FILTER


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
    *,
    _use_cpp: bool = True,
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
    cpp_fn = _get_cpp_filter() if _use_cpp else None

    if cpp_fn is not None:
        head_a = np.full(grid_w * grid_h, -1, dtype=np.int32)
        head_b = np.full(grid_w * grid_h, -1, dtype=np.int32)
        next_a = np.empty(max_points, dtype=np.int32)
        next_b = np.empty(max_points, dtype=np.int32)
        f_ptr = ctypes.POINTER(ctypes.c_float)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)
        pts_a_p = points_a.ctypes.data_as(f_ptr)
        pts_b_p = points_b.ctypes.data_as(f_ptr)
        head_a_p = head_a.ctypes.data_as(i32_ptr)
        head_b_p = head_b.ctypes.data_as(i32_ptr)
        next_a_p = next_a.ctypes.data_as(i32_ptr)
        next_b_p = next_b.ctypes.data_as(i32_ptr)
    else:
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
            ca_v = np.ascontiguousarray(chunk_a[valid], dtype=np.float32)
            cb_v = np.ascontiguousarray(chunk_b[valid], dtype=np.float32)
            if cpp_fn is not None:
                limit = min(max_points, size + (maximum - counts[kind]))
                new_size = int(cpp_fn(
                    ca_v.ctypes.data_as(f_ptr), cb_v.ctypes.data_as(f_ptr), len(ca_v),
                    pts_a_p, pts_b_p, head_a_p, head_b_p, next_a_p, next_b_p,
                    size, limit, grid_w, inv_cell, sq,
                ))
                counts[kind] += new_size - size
                size = new_size
            else:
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
