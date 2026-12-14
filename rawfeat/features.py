"""Dense score decoding, keypoint selection, and descriptor interpolation."""

from __future__ import annotations

import torch
import numpy as np
from torch.nn import functional as F


SUBPIXEL_METHODS = ("none", "softargmax_prob", "softargmax_log", "quadratic_prob", "quadratic_log")


def score_map(logits: torch.Tensor) -> torch.Tensor:
    n, channels, hc, wc = logits.shape
    if channels != 65:
        raise ValueError("detector logits must have 65 channels")
    scores = logits.softmax(dim=1)[:, :64]
    return scores.permute(0, 2, 3, 1).reshape(n, hc, wc, 8, 8).permute(0, 1, 3, 2, 4).reshape(n, hc * 8, wc * 8)


def sample_descriptors(grid: torch.Tensor, points: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinear sampling at Bayer pixel coordinates, with half-pixel centers."""
    if points.numel() == 0:
        return grid.new_empty((0, grid.shape[0]))
    normalizer = points.new_tensor([width, height])
    positions = (points + 0.5) / normalizer * 2 - 1
    sampled = F.grid_sample(grid[None], positions[None, None], mode="bilinear", align_corners=False)
    return F.normalize(sampled[0, :, 0].T, dim=1)


def _select_nms_numpy(
    logits: torch.Tensor,
    *,
    threshold: float = 0.005,
    nms_radius: int = 4,
    max_points: int = 1024,
    border: int = 8,
    valid: torch.Tensor | None = None,
    dense_scores: torch.Tensor | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], int, int]:
    """Select integer keypoints from a dense score map using max-pool and greedy NMS."""
    scores = score_map(logits) if dense_scores is None else dense_scores
    n, height, width = scores.shape
    eligible = scores >= threshold
    if border:
        eligible[:, :border] = False
        eligible[:, height - border:] = False
        eligible[:, :, :border] = False
        eligible[:, :, width - border:] = False
    if valid is not None:
        eligible &= valid.bool()
    # Excluded pixels cannot suppress a valid keypoint.
    masked = scores.masked_fill(~eligible, float("-inf"))
    max_scores = F.max_pool2d(masked[:, None], 2 * nms_radius + 1, stride=1, padding=nms_radius)[:, 0]
    keep = eligible & (masked == max_scores)

    nz = torch.nonzero(keep, as_tuple=False)
    if nz.numel() == 0:
        empty_pts = [np.empty((0, 2), dtype=np.float32) for _ in range(n)]
        empty_sc = [np.empty((0,), dtype=np.float32) for _ in range(n)]
        return empty_pts, empty_sc, height, width

    vals = scores[nz[:, 0], nz[:, 1], nz[:, 2]]
    nz_cpu = nz.cpu().numpy()
    vals_cpu = vals.cpu().numpy()
    counts = np.bincount(nz_cpu[:, 0], minlength=n)
    starts = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    all_points: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    for index in range(n):
        s0, s1 = int(starts[index]), int(starts[index + 1])
        if s0 == s1:
            all_points.append(np.empty((0, 2), dtype=np.float32))
            all_scores.append(np.empty((0,), dtype=np.float32))
            continue
        coords = nz_cpu[s0:s1, 1:3]  # (y, x) in row-major order
        v = vals_cpu[s0:s1]
        order = np.argsort(-v, kind="stable")
        ordered_v = v[order]
        # Two surviving max-pool peaks within nms_radius must have equal scores.
        # When all surviving scores are distinct, no plateau ties exist and greedy NMS is a no-op.
        if len(ordered_v) <= 1 or not np.any(ordered_v[:-1] == ordered_v[1:]):
            sel_idx = order[:max_points]
        else:
            ordered_coords = coords[order]
            # Greedy tie handling retains spaced points across a plateau; choosing
            # each pixel's smallest neighbor index would erase its whole interior.
            suppressed = np.zeros((height, width), dtype=bool)
            selected = []
            for rank in range(len(ordered_coords)):
                if len(selected) >= max_points:
                    break
                cy = int(ordered_coords[rank, 0])
                cx = int(ordered_coords[rank, 1])
                if suppressed[cy, cx]:
                    continue
                selected.append(rank)
                y0 = cy - nms_radius if cy > nms_radius else 0
                x0 = cx - nms_radius if cx > nms_radius else 0
                suppressed[y0:cy + nms_radius + 1, x0:cx + nms_radius + 1] = True
            sel_idx = order[selected]
        sel_yx = coords[sel_idx]
        pts = np.stack((sel_yx[:, 1], sel_yx[:, 0]), axis=1).astype(np.float32)
        all_points.append(pts)
        all_scores.append(v[sel_idx].astype(np.float32, copy=False))
    return all_points, all_scores, height, width


def _refine_subpixel(scores: np.ndarray, points: np.ndarray, method: str) -> np.ndarray:
    """Refine interior peaks on their 3x3 neighborhoods, keeping border peaks fixed."""
    height, width = scores.shape
    x, y = points.astype(np.int32).T
    interior = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    x, y = x[interior], y[interior]
    steps = np.arange(-1, 2, dtype=np.int32)
    patch = scores[y[:, None, None] + steps[None, :, None], x[:, None, None] + steps[None, None, :]]
    if method.endswith("_log"):
        patch = np.log(patch + np.float32(1e-12))

    if method.startswith("softargmax"):
        if method == "softargmax_log":
            # Temperature 1.0, with a per-patch maximum subtracted for stability.
            patch = np.exp(patch - patch.max(axis=(1, 2), keepdims=True))
        total = patch.sum(axis=(1, 2))
        numerator = np.stack((patch[:, :, 2].sum(1) - patch[:, :, 0].sum(1),
                              patch[:, 2, :].sum(1) - patch[:, 0, :].sum(1)), axis=1)
        delta = np.divide(numerator, total[:, None], out=np.zeros_like(numerator), where=total[:, None] > 0)
        delta = np.clip(delta, -0.5, 0.5)
    else:
        center = patch[:, 1, 1]
        left, right, top, bottom = patch[:, 1, 0], patch[:, 1, 2], patch[:, 0, 1], patch[:, 2, 1]
        gx, gy = (right - left) * 0.5, (bottom - top) * 0.5
        hxx, hyy = left + right - 2 * center, top + bottom - 2 * center
        hxy = (patch[:, 0, 0] + patch[:, 2, 2] - patch[:, 0, 2] - patch[:, 2, 0]) * 0.25
        determinant = hxx * hyy - hxy * hxy
        peak = (hxx < 0) & (determinant > 0)
        numerator = np.stack((hxy * gy - hyy * gx, hxy * gx - hxx * gy), axis=1)
        # Check the half-pixel range before division and retain the integer peak on failure.
        in_range = (np.abs(numerator) <= 0.5 * determinant[:, None]).all(axis=1)
        delta = np.divide(numerator, determinant[:, None], out=np.zeros_like(numerator),
                          where=(peak & in_range)[:, None])

    refined = points.copy()
    refined[interior] += delta
    return refined


def extract_keypoints_numpy(
    logits: torch.Tensor,
    *,
    threshold: float = 0.005,
    nms_radius: int = 4,
    max_points: int = 1024,
    border: int = 8,
    valid: torch.Tensor | None = None,
    subpixel: str = "none",
) -> list[np.ndarray]:
    """Extract NMS keypoints directly as CPU float32 [K, 2] arrays without descriptor sampling."""
    if subpixel not in SUBPIXEL_METHODS:
        raise ValueError(f"unknown subpixel method: {subpixel!r}")
    dense = score_map(logits) if subpixel != "none" else None
    all_points, _, _, _ = _select_nms_numpy(
        logits, threshold=threshold, nms_radius=nms_radius, max_points=max_points, border=border,
        valid=valid, dense_scores=dense,
    )
    if dense is not None:
        return [_refine_subpixel(scores, points, subpixel)
                for scores, points in zip(dense.float().cpu().numpy(), all_points)]
    return all_points


def extract_features(
    logits: torch.Tensor,
    descriptors: torch.Tensor | None,
    *,
    threshold: float = 0.005,
    nms_radius: int = 4,
    max_points: int = 1024,
    border: int = 8,
    valid: torch.Tensor | None = None,
    crop_offset: tuple[float, float] = (0.0, 0.0),
    compute_descriptors: bool = True,
    subpixel: str = "none",
    points_only: bool = False,
) -> list[dict[str, torch.Tensor]]:
    """Extract features. With points_only, refine coordinates but sample at integer peaks."""
    if subpixel not in SUBPIXEL_METHODS:
        raise ValueError(f"unknown subpixel method: {subpixel!r}")
    dense = score_map(logits) if subpixel != "none" else None
    all_points, all_scores, height, width = _select_nms_numpy(
        logits, threshold=threshold, nms_radius=nms_radius, max_points=max_points, border=border,
        valid=valid, dense_scores=dense,
    )
    score_maps = dense.float().cpu().numpy() if dense is not None else None
    device = logits.device
    dtype = logits.dtype
    offset = logits.new_tensor(crop_offset)
    outputs = []
    for index, (pts_np, sc_np) in enumerate(zip(all_points, all_scores)):
        refined = pts_np if score_maps is None else _refine_subpixel(score_maps[index], pts_np, subpixel)
        points = torch.from_numpy(refined).to(device=device, dtype=dtype)
        item: dict[str, torch.Tensor] = {
            "points": points + offset,
            "scores": torch.from_numpy(sc_np).to(device=device, dtype=dtype),
        }
        if compute_descriptors and descriptors is not None:
            sample_points = points
            if points_only and score_maps is not None:
                sample_points = torch.from_numpy(pts_np).to(device=device, dtype=dtype)
            item["descriptors"] = sample_descriptors(descriptors[index], sample_points, height, width)
        outputs.append(item)
    return outputs
