"""COCO crops, independent sRGB appearance, shared-view warps, and online Raw pairs."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import kornia
import numpy as np
import torch
from torch.nn import functional as F

from .contract import (
    CANON_WB_G_NORM,
    apply_contract,
    estimate_gain,
    normalize_packed,
    pack_bayer_dn,
)
from .noise import CanonELD
from .sensor import (
    BLACK_LEVEL,
    CANON_BLUE_GAIN,
    CANON_RED_GAIN,
    SIGNAL_RANGE,
    WHITE_BALANCE,
    WHITE_LEVEL,
    anchored_white_balance,
    clean_gray,
    pack_student,
    sample_bayer,
    unprocess_to_sensor_rgb,
)


HEIGHT = 480
WIDTH = 640

_THREAD_LOCAL = threading.local()
_GEOMETRY_CACHE: dict[tuple[int, str], tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, float]] = {}
_FULL_VALID_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_COORD_GRID_CACHE: dict[tuple[int, torch.dtype, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def sample_online_hdr_params(
    crop_seed: int,
    geometry_seed: int,
    homography: np.ndarray,
    *,
    hdr_prob: float,
    height: int = HEIGHT,
    width: int = WIDTH,
) -> dict[str, Any] | None:
    """Sample independent anisotropic elliptical Moffat HDR light sources (training-only family)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(crop_seed), int(geometry_seed), 202606]))
    if float(rng.random()) >= hdr_prob:
        return None
    short_side = float(min(height, width))
    a_base = _log_uniform(rng, 0.18, 0.70)
    a_a = a_base * _log_uniform(rng, 0.85, 1.18)
    a_b = a_base * _log_uniform(rng, 0.85, 1.18)
    num_lights = int(rng.integers(1, 4))  # Uniform{1, 2, 3}

    def _sample_light() -> dict[str, float]:
        return {
            "x": float(rng.uniform(0.0, float(width))),
            "y": float(rng.uniform(0.0, float(height))),
            "s": _log_uniform(rng, 0.02, 0.12) * short_side,
            "ar": _log_uniform(rng, 0.5, 2.0),
            "theta": float(rng.uniform(0.0, math.pi)),
            "beta": float(rng.uniform(1.2, 2.5)),
            "A": _log_uniform(rng, 6.0, 180.0),
        }

    lights_a = [_sample_light() for _ in range(num_lights)]
    h_mat = np.asarray(homography, dtype=np.float64)
    lights_b: list[dict[str, float]] = []
    for light in lights_a:
        vec = h_mat @ np.array([light["x"], light["y"], 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-8 else 1e-8
        lights_b.append({
            "x": float(vec[0] / w),
            "y": float(vec[1] / w),
            "s": light["s"],
            "ar": light["ar"],
            "theta": light["theta"],
            "beta": light["beta"],
            "A": light["A"] * _log_uniform(rng, 0.75, 1.33),
        })

    b_event = "none"
    if float(rng.random()) < 0.25:
        if float(rng.random()) < 0.50:
            lights_b.append(_sample_light())
            b_event = "add"
        else:
            drop_idx = int(rng.integers(0, len(lights_b)))
            lights_b.pop(drop_idx)
            b_event = "remove"

    return {
        "a_base": a_base,
        "a_a": a_a,
        "a_b": a_b,
        "lights_a": lights_a,
        "lights_b": lights_b,
        "b_event": b_event,
    }


def render_moffat_lmap(
    ambient: float,
    lights: list[dict[str, float]],
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Render anisotropic elliptical Moffat Lmap = a * (1 + sum_k A_k * (1 + d_ellip^2)^(-beta))."""
    dev_key = device.index if device.type == "cuda" and device.index is not None else (-1 if device.type != "cuda" else torch.cuda.current_device())
    grid_key = (dev_key, dtype, height, width)
    grid = _COORD_GRID_CACHE.get(grid_key)
    if grid is None:
        ys = torch.arange(height, device=device, dtype=dtype).view(height, 1)
        xs = torch.arange(width, device=device, dtype=dtype).view(1, width)
        grid = (ys, xs)
        _COORD_GRID_CACHE[grid_key] = grid
    ys, xs = grid
    acc = torch.ones((height, width), device=device, dtype=dtype)
    for light in lights:
        dx = xs - float(light["x"])
        dy = ys - float(light["y"])
        cos_t = math.cos(float(light["theta"]))
        sin_t = math.sin(float(light["theta"]))
        u = dx * cos_t + dy * sin_t
        v = -dx * sin_t + dy * cos_t
        su = float(light["s"])
        sv = su * float(light["ar"])
        d_ellip_sq = (u / su).square() + (v / sv).square()
        acc = acc + float(light["A"]) * (1.0 + d_ellip_sq).pow(-float(light["beta"]))
    return acc * float(ambient)


def apply_student_soft_knee(packed: torch.Tensor, knee: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Luminance-coupled soft knee identical in formula to Contract V1; preserves negatives."""
    knee_f = float(knee)
    headroom = 1.0 - knee_f
    lum = packed.mean(dim=1, keepdim=True)
    lum_clamped = lum.clamp_min(knee_f)
    excess = lum_clamped - knee_f
    scale = (knee_f + headroom * excess / (excess + headroom)) / lum_clamped
    out = (scale * packed).clamp_max(1.0)
    return out, lum[:, 0] > knee_f


def sample_online_wb(
    crop_seed: int,
    appearance_a_seed: int,
    *,
    wb_random_prob: float,
    wb_red_range: tuple[float, float],
    wb_blue_range: tuple[float, float],
) -> tuple[float, float, bool]:
    """Deterministically sample shared pair white balance or fall back to Canon EOS 5D4 WB."""
    rng = np.random.default_rng(np.random.SeedSequence([int(crop_seed), int(appearance_a_seed), 202607]))
    if float(rng.random()) < wb_random_prob:
        wb_r = _log_uniform(rng, wb_red_range[0], wb_red_range[1])
        wb_b = _log_uniform(rng, wb_blue_range[0], wb_blue_range[1])
        return wb_r, wb_b, True
    return CANON_RED_GAIN, CANON_BLUE_GAIN, False


def _appearance_pipeline(noop_prob: float = 0.70) -> A.Compose:
    cache = getattr(_THREAD_LOCAL, "appearance_pipelines", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.appearance_pipelines = cache
    key = round(float(noop_prob), 4)
    pipe = cache.get(key)
    if pipe is None:
        rem = max(0.0, 1.0 - float(noop_prob)) / 6.0
        transforms = A.OneOf([
            A.NoOp(p=float(noop_prob)),
            A.ColorJitter(brightness=(0.9, 1.1), contrast=(1, 1), saturation=(1, 1), hue=(0, 0), p=rem),
            A.ColorJitter(brightness=(1, 1), contrast=(0.85, 1.15), saturation=(1, 1), hue=(0, 0), p=rem),
            A.RandomGamma(gamma_limit=(85, 115), p=rem),
            A.ColorJitter(brightness=(1, 1), contrast=(1, 1), saturation=(0.8, 1.2), hue=(0, 0), p=rem),
            A.PlasmaShadow(shadow_intensity_range=(0.1, 0.35), roughness=0.7, p=rem),
            A.OneOf([
                A.GaussianBlur(blur_limit=0, sigma_limit=(0.3, 1.0), p=0.5),
                A.MotionBlur(blur_limit=(3, 5), angle_range=(0, 180), direction_range=(0, 0), allow_shifted=False, p=0.5),
            ], p=rem),
        ], p=1)
        pipe = A.Compose([transforms], seed=0)
        cache[key] = pipe
    return pipe


def _geometry_modules(
    device: torch.device,
    preset: str = "v2",
) -> tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, float]:
    dev_key = device.index if device.type == "cuda" and device.index is not None else (-1 if device.type != "cuda" else torch.cuda.current_device())
    key = (dev_key, preset)
    cached = _GEOMETRY_CACHE.get(key)
    if cached is None:
        if preset == "v3b":
            affine = kornia.augmentation.RandomAffine(
                30.0, translate=(0.1, 0.1), scale=(0.65, 1.45), shear=(-20.0, 20.0, -20.0, 20.0), p=1.0
            ).to(device)
            dist_scale = 0.35
            min_cov = 0.35
        elif preset == "v2":
            affine = kornia.augmentation.RandomAffine(30.0, translate=(0.1, 0.1), scale=(0.8, 1.2), p=1.0).to(device)
            dist_scale = 0.15
            min_cov = 0.50
        else:
            raise ValueError(f"unsupported geometry_preset: {preset!r}")
        perspective = kornia.augmentation.RandomPerspective(
            distortion_scale=torch.tensor(dist_scale, device=device, dtype=torch.float32), p=1.0
        ).to(device)
        perspective.set_rng_device_and_dtype(device=device, dtype=torch.float32)
        dummy = torch.zeros((1, 1, HEIGHT, WIDTH), device=device)
        cached = (affine, perspective, dummy, min_cov)
        _GEOMETRY_CACHE[key] = cached
    return cached


@dataclass(frozen=True)
class PairRequest:
    image: str
    crop_seed: int
    appearance_a_seed: int
    appearance_b_seed: int
    geometry_seed: int
    noise_a_seed: int
    noise_b_seed: int
    ratio_a: float
    ratio_b: float
    clean: bool = False
    rgb_gain: float = 1.0
    rgb_gain_b: float | None = None
    contract_ref: int = 0


def image_paths(coco_root: str | Path, split: str | None = None) -> list[Path]:
    root = Path(coco_root)
    directory = root / split if split and (root / split).is_dir() else root
    paths = sorted(directory.glob("*.jpg"))
    if not paths:
        target = root / split if split else root
        raise FileNotFoundError(f"no JPEG images in {target}")
    return paths


def crop_rgb(path: str | Path, seed: int, *, fixed: bool = False) -> tuple[np.ndarray, dict]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read COCO image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    source_height, source_width = image.shape[:2]
    rng = np.random.default_rng(seed)
    extra = 1.0 if fixed else float(rng.uniform(1.0, 1.2))
    scale = max(HEIGHT / source_height, WIDTH / source_width) * extra
    resized_width = max(WIDTH, round(source_width * scale))
    resized_height = max(HEIGHT, round(source_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left = (resized_width - WIDTH) // 2 if fixed else int(rng.integers(0, resized_width - WIDTH + 1))
    top = (resized_height - HEIGHT) // 2 if fixed else int(rng.integers(0, resized_height - HEIGHT + 1))
    crop = resized[top:top + HEIGHT, left:left + WIDTH].copy()
    return crop, {"source_width": source_width, "source_height": source_height,
                  "resized_width": resized_width, "resized_height": resized_height,
                  "crop_left": left, "crop_top": top, "scale_x": resized_width / source_width,
                  "scale_y": resized_height / source_height}


def appearance(image: np.ndarray, seed: int, *, noop_prob: float = 0.70) -> np.ndarray:
    pipe = _appearance_pipeline(noop_prob)
    pipe.set_random_seed(seed)
    return pipe(image=image)["image"]


def prepare_pair_images(
    request: PairRequest,
    *,
    fixed_crop: bool = False,
    appearance_noop_prob: float = 0.70,
) -> tuple[np.ndarray, dict]:
    """Pure CPU deterministic crop + dual-view appearance synthesis."""
    base, crop = crop_rgb(request.image, request.crop_seed, fixed=fixed_crop)
    images = np.stack((
        appearance(base, request.appearance_a_seed, noop_prob=appearance_noop_prob),
        appearance(base, request.appearance_b_seed, noop_prob=appearance_noop_prob),
    ))
    return images, crop


def _full_valid_masks(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = device.index if device.type == "cuda" and device.index is not None else (-1 if device.type != "cuda" else torch.cuda.current_device())
    cached = _FULL_VALID_CACHE.get(key)
    if cached is None:
        full = torch.ones((1, 1, HEIGHT, WIDTH), device=device)
        eroded, cells = _erode_masks(full)
        cached = (eroded, cells)
        _FULL_VALID_CACHE[key] = cached
    return cached


def _erode_masks(region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary 17x17 all-ones erosion via exact separable 1D max-pooling."""
    padded = F.pad(region, (8, 8, 8, 8), value=0)
    inv = 1.0 - padded
    eroded_inv = F.max_pool2d(F.max_pool2d(inv, (1, 17), stride=1), (17, 1), stride=1)
    eroded = (1.0 - eroded_inv) > 0.5
    cells = F.avg_pool2d(eroded.float(), 8, 8) == 1
    return eroded, cells[:, 0]


def _sample_homography_attempt(
    seed: int,
    attempt: int,
    device: torch.device,
    *,
    preset: str = "v2",
) -> torch.Tensor:
    affine, perspective, dummy, _ = _geometry_modules(device, preset)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + attempt)
        p_aff = affine.generate_parameters(dummy.shape)
        m_aff = affine.compute_transformation(dummy, p_aff, flags=affine.flags)
        p_per = perspective.generate_parameters(dummy.shape)
        m_per = perspective.compute_transformation(dummy, p_per, flags=perspective.flags)
        return (m_per @ m_aff)[0]


def _valid_masks_batched(homographies: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute eroded view-B valid masks and cells for a batch of [N, 3, 3] homographies."""
    n = homographies.shape[0]
    ones = torch.ones((n, 1, HEIGHT, WIDTH), device=homographies.device, dtype=homographies.dtype)
    warped = kornia.geometry.transform.warp_perspective(ones, homographies, (HEIGHT, WIDTH), align_corners=True)
    return _erode_masks((warped >= 0.999).float())


def _geometry_matrix_with_masks(
    seed: int,
    device: torch.device,
    max_attempts: int = 30,
    start_attempt: int = 0,
    *,
    preset: str = "v2",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_eroded, full_cells = _full_valid_masks(device)
    _, _, _, min_cov = _geometry_modules(device, preset)
    for attempt in range(start_attempt, max_attempts):
        homography = _sample_homography_attempt(seed, attempt, device, preset=preset)
        both = torch.stack((homography, torch.linalg.inv(homography)), dim=0)
        eroded, cells = _valid_masks_batched(both)
        cov = eroded.flatten(1).float().mean(dim=1)
        if cov[0] >= min_cov and cov[1] >= min_cov:
            valid_pixels = torch.cat((full_eroded, eroded[0:1]), dim=0)
            valid_cells = torch.cat((full_cells, cells[0:1]), dim=0)
            return homography, valid_pixels, valid_cells
    raise RuntimeError(f"could not sample a geometric pair with >={min_cov:.0%} common coverage")


def _geometry_batch_with_masks(
    seeds: list[int],
    device: torch.device,
    max_attempts: int = 30,
    *,
    preset: str = "v2",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched attempt-0 homography + mask check with exact per-slot retry fallback."""
    b = len(seeds)
    full_eroded, full_cells = _full_valid_masks(device)
    affine, perspective, dummy, min_cov = _geometry_modules(device, preset)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    pas, pps = [], []
    with torch.random.fork_rng(devices=devices):
        for seed in seeds:
            torch.manual_seed(seed)
            pas.append(affine.generate_parameters(dummy.shape))
            pps.append(perspective.generate_parameters(dummy.shape))
    pa_b = {k: torch.cat([p[k] for p in pas], dim=0) for k in pas[0]}
    pp_b = {k: torch.cat([p[k] for p in pps], dim=0) for k in pps[0]}
    dummy_b = dummy.expand(b, -1, -1, -1)
    m_aff = affine.compute_transformation(dummy_b, pa_b, flags=affine.flags)
    m_per = perspective.compute_transformation(dummy_b, pp_b, flags=perspective.flags)
    h0 = m_per @ m_aff

    both = torch.cat((h0, torch.linalg.inv(h0)), dim=0)
    eroded_both, cells_both = _valid_masks_batched(both)
    cov = eroded_both.flatten(1).float().mean(dim=1)
    ok = ((cov[:b] >= min_cov) & (cov[b:] >= min_cov)).tolist()

    homographies = list(h0.unbind(0))
    eroded_b = list(eroded_both[:b].unbind(0))
    cells_b = list(cells_both[:b].unbind(0))
    for i, passed in enumerate(ok):
        if not passed:
            h_i, vp_i, vc_i = _geometry_matrix_with_masks(
                seeds[i], device, max_attempts=max_attempts, start_attempt=1, preset=preset
            )
            homographies[i] = h_i
            eroded_b[i] = vp_i[1]
            cells_b[i] = vc_i[1]

    valid_pixels = torch.stack(
        [t for eb in eroded_b for t in (full_eroded[0], eb)], dim=0
    )
    valid_cells = torch.stack(
        [t for cb in cells_b for t in (full_cells[0], cb)], dim=0
    )
    return torch.stack(homographies, dim=0), valid_pixels, valid_cells


def geometry_matrix(seed: int, device: torch.device, max_attempts: int = 30) -> torch.Tensor:
    """Kornia affine followed by distortion_scale=0.15 perspective."""
    homography, _, _ = _geometry_matrix_with_masks(seed, device, max_attempts=max_attempts)
    return homography


def warp_view(image: torch.Tensor, homography: torch.Tensor, *, fill: float = 0.0) -> torch.Tensor:
    if fill:
        ones = torch.ones_like(image[:, :1])
        warped_all = kornia.geometry.transform.warp_perspective(
            torch.cat((image, ones), dim=1), homography[None], (HEIGHT, WIDTH), align_corners=True
        )
        return warped_all[:, :-1] + (1.0 - warped_all[:, -1:]) * fill
    return kornia.geometry.transform.warp_perspective(image, homography[None], (HEIGHT, WIDTH), align_corners=True)


def valid_masks(homography: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    full_eroded, full_cells = _full_valid_masks(homography.device)
    eroded_b, cells_b = _valid_masks_batched(homography[None])
    return torch.cat((full_eroded, eroded_b), dim=0), torch.cat((full_cells, cells_b), dim=0)


class PairGenerator:
    def __init__(
        self,
        eld: CanonELD,
        device: torch.device,
        *,
        geometry_preset: str = "v2",
        appearance_noop_prob: float = 0.70,
        input_contract: str = "none",
        dark_raw: bool = False,
        eld_black_level_fix: bool = False,
        hdr_prob: float = 0.0,
        hdr_glare_cap: float = 0.0,
        student_soft_knee: float = 1.0,
        wb_random_prob: float = 0.0,
        wb_red_range: tuple[float, float] | list[float] = (1.10, 2.60),
        wb_blue_range: tuple[float, float] | list[float] = (1.10, 4.00),
    ):
        if device.type != "cuda":
            raise RuntimeError("Raw pair generation requires CUDA")
        if input_contract not in ("none", "v1"):
            raise ValueError(f"unsupported input_contract: {input_contract!r}")
        if eld_black_level_fix and (dark_raw or input_contract != "none"):
            raise ValueError("eld_black_level_fix cannot be combined with dark_raw or input_contract")
        if not (0.0 <= float(hdr_prob) <= 1.0):
            raise ValueError("hdr_prob must lie in [0, 1]")
        if not (math.isfinite(float(hdr_glare_cap)) and float(hdr_glare_cap) >= 0.0):
            raise ValueError("hdr_glare_cap must be finite and >= 0")
        if not (0.0 < float(student_soft_knee) <= 1.0):
            raise ValueError("student_soft_knee must lie in (0, 1]")
        if float(hdr_glare_cap) > 0.0 and not (float(hdr_prob) > 0.0 and float(student_soft_knee) < 1.0):
            raise ValueError("hdr_glare_cap > 0 requires hdr_prob > 0 and student_soft_knee < 1")
        if not (0.0 <= float(wb_random_prob) <= 1.0):
            raise ValueError("wb_random_prob must lie in [0, 1]")
        if len(wb_red_range) != 2 or not (0.0 < float(wb_red_range[0]) <= float(wb_red_range[1])):
            raise ValueError("wb_red_range must be [low, high] with 0 < low <= high")
        if len(wb_blue_range) != 2 or not (0.0 < float(wb_blue_range[0]) <= float(wb_blue_range[1])):
            raise ValueError("wb_blue_range must be [low, high] with 0 < low <= high")
        if float(hdr_prob) > 0.0 and not eld_black_level_fix:
            raise ValueError("hdr_prob > 0 requires eld_black_level_fix=True")
        if (float(hdr_prob) > 0.0 or float(student_soft_knee) < 1.0 or float(wb_random_prob) > 0.0) and (
            dark_raw or input_contract != "none"
        ):
            raise ValueError("hdr_prob, student_soft_knee, and wb_random_prob cannot be combined with dark_raw or input_contract")
        self.eld = eld
        self.device = device
        self.geometry_preset = geometry_preset
        self.appearance_noop_prob = appearance_noop_prob
        self.input_contract = input_contract
        self.dark_raw = bool(dark_raw or input_contract == "v1")
        self.eld_black_level_fix = bool(eld_black_level_fix)
        self.hdr_prob = float(hdr_prob)
        self.hdr_glare_cap = float(hdr_glare_cap)
        self.student_soft_knee = float(student_soft_knee)
        self.wb_random_prob = float(wb_random_prob)
        self.wb_red_range = (float(wb_red_range[0]), float(wb_red_range[1]))
        self.wb_blue_range = (float(wb_blue_range[0]), float(wb_blue_range[1]))

    def _finish_base(
        self,
        srgb: torch.Tensor,
        sensor: torch.Tensor,
        homography: torch.Tensor,
        crop: dict,
        image: str,
        *,
        precomputed_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
        white_balance: tuple[float, float, float, float] | None = None,
    ) -> dict:
        # Warp continuous RGB/sensor values first; Bayer sampling and noise follow.
        srgb = srgb.clone()
        sensor = sensor.clone()
        ones = torch.ones_like(sensor[1:2, :1])
        warped = kornia.geometry.transform.warp_perspective(
            torch.cat((srgb[1:2], sensor[1:2], ones), dim=1), homography[None], (HEIGHT, WIDTH), align_corners=True
        )
        srgb[1:2] = warped[:, 0:3]
        sensor[1:2] = warped[:, 3:6] + (1.0 - warped[:, 6:7]) * BLACK_LEVEL
        valid_pixels, valid_cells = valid_masks(homography) if precomputed_masks is None else precomputed_masks
        bayer = sample_bayer(sensor)
        gray_srgb = kornia.color.rgb_to_grayscale(srgb)
        c_gray = (
            clean_gray(sensor)
            if white_balance is None
            else clean_gray(sensor, white_balance=white_balance).clamp_max(1.0)
        )
        return {"clean_bayer_dn": bayer, "srgb_gray": gray_srgb,
                "clean_gray": c_gray, "valid_pixels": valid_pixels,
                "valid_cells": valid_cells, "homography": homography,
                "crop": crop, "image": image}

    @torch.no_grad()
    def generate_base(
        self,
        request: PairRequest,
        *,
        fixed_crop: bool = False,
        prepared_images: tuple[np.ndarray, dict] | None = None,
        red_gain: float | None = None,
        blue_gain: float | None = None,
    ) -> dict:
        if prepared_images is None:
            images, crop = prepare_pair_images(
                request, fixed_crop=fixed_crop, appearance_noop_prob=self.appearance_noop_prob
            )
        else:
            images, crop = prepared_images
        homography, valid_pixels, valid_cells = _geometry_matrix_with_masks(
            request.geometry_seed, self.device, preset=self.geometry_preset
        )
        srgb = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).contiguous().float() / 255
        gain_b = request.rgb_gain if request.rgb_gain_b is None else request.rgb_gain_b
        gains = torch.tensor([request.rgb_gain, gain_b], device=self.device, dtype=srgb.dtype)
        if red_gain is None and blue_gain is None:
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=gains)
            wb_anchor = None
        else:
            rg = CANON_RED_GAIN if red_gain is None else float(red_gain)
            bg = CANON_BLUE_GAIN if blue_gain is None else float(blue_gain)
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=gains, red_gain=rg, blue_gain=bg)
            wb_anchor = anchored_white_balance(rg, bg)
            assert isinstance(wb_anchor, tuple)
        return self._finish_base(
            srgb,
            sensor,
            homography,
            crop,
            request.image,
            precomputed_masks=(valid_pixels, valid_cells),
            white_balance=wb_anchor,
        )

    @torch.no_grad()
    def apply_noise(self, base: dict, request: PairRequest) -> dict:
        bayer = base["clean_bayer_dn"]
        if self.dark_raw:
            noisy = bayer.clone() if request.clean else torch.stack((
                self.eld.apply(bayer[0], request.ratio_a, request.noise_a_seed, black_level=BLACK_LEVEL, rescale=False),
                self.eld.apply(bayer[1], request.ratio_b, request.noise_b_seed, black_level=BLACK_LEVEL, rescale=False),
            ))
            if self.input_contract == "v1":
                p = normalize_packed(pack_bayer_dn(noisy), black_level=BLACK_LEVEL, white_level=WHITE_LEVEL)
                ref_idx = 1 if request.contract_ref else 0
                gain_info = estimate_gain(p[ref_idx : ref_idx + 1], CANON_WB_G_NORM)
                packed = apply_contract(p, CANON_WB_G_NORM, gain_info["g0"].expand(2))
                return {**base, "packed": packed, "noisy_bayer_dn": noisy,
                        "ratios": (request.ratio_a, request.ratio_b),
                        "contract_g0": float(gain_info["g0"].item())}
            return {**base, "noisy_bayer_dn": noisy, "ratios": (request.ratio_a, request.ratio_b)}
        if self.eld_black_level_fix:
            noisy = bayer.clone() if request.clean else torch.stack((
                self.eld.apply(bayer[0], request.ratio_a, request.noise_a_seed, black_level=BLACK_LEVEL, rescale=True),
                self.eld.apply(bayer[1], request.ratio_b, request.noise_b_seed, black_level=BLACK_LEVEL, rescale=True),
            ))
            return {**base, "packed": pack_student(noisy), "noisy_bayer_dn": noisy,
                    "ratios": (request.ratio_a, request.ratio_b)}
        noisy = bayer.clone() if request.clean else torch.stack((
            self.eld.apply(bayer[0], request.ratio_a, request.noise_a_seed),
            self.eld.apply(bayer[1], request.ratio_b, request.noise_b_seed),
        ))
        return {**base, "packed": pack_student(noisy), "noisy_bayer_dn": noisy,
                "ratios": (request.ratio_a, request.ratio_b)}

    def generate(self, request: PairRequest, *, fixed_crop: bool = False) -> dict:
        return self.apply_noise(self.generate_base(request, fixed_crop=fixed_crop), request)

    @torch.no_grad()
    def generate_batch(
        self,
        requests: list[PairRequest],
        *,
        prepared_images: list[tuple[np.ndarray, dict]] | None = None,
        fixed_crop: bool = False,
        return_clean_packed: bool = False,
    ) -> dict:
        """Batched GPU synthesis for a microbatch of pairs; mathematically identical to generate()."""
        if prepared_images is None:
            prepared_images = [
                prepare_pair_images(req, fixed_crop=fixed_crop, appearance_noop_prob=self.appearance_noop_prob)
                for req in requests
            ]
        b = len(requests)
        images_all = np.concatenate([imgs for imgs, _ in prepared_images], axis=0)
        homographies, valid_pixels, valid_cells = _geometry_batch_with_masks(
            [req.geometry_seed for req in requests], self.device, preset=self.geometry_preset
        )
        srgb = torch.from_numpy(images_all).to(self.device).permute(0, 3, 1, 2).contiguous().float() / 255
        rgb_gains = torch.tensor(
            [
                g
                for req in requests
                for g in (req.rgb_gain, req.rgb_gain if req.rgb_gain_b is None else req.rgb_gain_b)
            ],
            device=self.device,
            dtype=srgb.dtype,
        )
        wb_samples: list[tuple[float, float, bool]] | None = None
        wb_train: torch.Tensor | None = None
        if self.wb_random_prob > 0.0:
            wb_samples = [
                sample_online_wb(
                    req.crop_seed,
                    req.appearance_a_seed,
                    wb_random_prob=self.wb_random_prob,
                    wb_red_range=self.wb_red_range,
                    wb_blue_range=self.wb_blue_range,
                )
                for req in requests
            ]
            red_gains = torch.tensor(
                [wb_r for wb_r, _, _ in wb_samples for _ in range(2)],
                device=self.device,
                dtype=srgb.dtype,
            )
            blue_gains = torch.tensor(
                [wb_b for _, wb_b, _ in wb_samples for _ in range(2)],
                device=self.device,
                dtype=srgb.dtype,
            )
            wb_train_raw = anchored_white_balance(red_gains, blue_gains)
            assert isinstance(wb_train_raw, torch.Tensor)
            wb_train = wb_train_raw
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=rgb_gains, red_gain=red_gains, blue_gain=blue_gains)
        else:
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=rgb_gains)

        ones = torch.ones((b, 1, HEIGHT, WIDTH), device=self.device, dtype=srgb.dtype)
        warped = kornia.geometry.transform.warp_perspective(
            torch.cat((srgb[1::2], sensor[1::2], ones), dim=1),
            homographies,
            (HEIGHT, WIDTH),
            align_corners=True,
        )
        srgb = srgb.clone()
        sensor = sensor.clone()
        srgb[1::2] = warped[:, 0:3]
        sensor[1::2] = warped[:, 3:6] + (1.0 - warped[:, 6:7]) * BLACK_LEVEL
        gray_srgb = kornia.color.rgb_to_grayscale(srgb)

        valid_pixels_corr: torch.Tensor | None = None
        hdr_pairs = 0
        hdr_sat_pixels: torch.Tensor | None = None
        hdr_valid_pixels: torch.Tensor | None = None
        if self.hdr_prob > 0.0:
            orig_valid_pixels = valid_pixels
            orig_valid_cells = valid_cells
            homographies_np = homographies.detach().cpu().numpy()
            sat_masks = torch.zeros((2 * b, 1, HEIGHT, WIDTH), device=self.device, dtype=torch.bool)
            sensor_hdr = sensor.clone()
            for i, req in enumerate(requests):
                hdr_p = sample_online_hdr_params(
                    req.crop_seed,
                    req.geometry_seed,
                    homographies_np[i],
                    hdr_prob=self.hdr_prob,
                    height=HEIGHT,
                    width=WIDTH,
                )
                if hdr_p is None:
                    continue
                hdr_pairs += 1
                lmap_a = render_moffat_lmap(hdr_p["a_a"], hdr_p["lights_a"], device=self.device, dtype=sensor.dtype)
                lmap_b = render_moffat_lmap(hdr_p["a_b"], hdr_p["lights_b"], device=self.device, dtype=sensor.dtype)
                for offset, lmap_v, ratio_raw in ((0, lmap_a, req.ratio_a), (1, lmap_b, req.ratio_b)):
                    v = 2 * i + offset
                    r_v = 1.0 if req.clean else float(ratio_raw)
                    sig_clean = (sensor[v] - BLACK_LEVEL).clamp_min(0.0)
                    sig_exposed = (sig_clean * lmap_v.unsqueeze(0)) / r_v
                    adc_sat = sig_exposed.amax(dim=0, keepdim=True) >= SIGNAL_RANGE
                    sig_sat = sig_exposed.clamp_max(SIGNAL_RANGE)
                    if self.hdr_glare_cap > 0.0:
                        sig_norm = (sig_sat * r_v) / SIGNAL_RANGE
                        if wb_train is not None:
                            w_r, w_g, w_b = wb_train[v, 0], wb_train[v, 1], wb_train[v, 3]
                        else:
                            w_r, w_g, w_b = WHITE_BALANCE[0], WHITE_BALANCE[1], WHITE_BALANCE[3]
                        lum_pre_knee = 0.25 * (w_r * sig_norm[0] + 2.0 * w_g * sig_norm[1] + w_b * sig_norm[2])
                        sat_masks[v] = adc_sat | (lum_pre_knee.unsqueeze(0) >= self.hdr_glare_cap)
                    else:
                        sat_masks[v] = adc_sat
                    sensor_hdr[v] = sig_sat * r_v + BLACK_LEVEL
            sensor = sensor_hdr
            cell_sat_frac = F.avg_pool2d(sat_masks.float(), 8, 8)[:, 0]
            dead_cells = cell_sat_frac > 0.5
            cand_cells = orig_valid_cells & (~dead_cells)
            keep_cand = cand_cells.flatten(1).sum(dim=1) >= 16
            valid_cells = torch.where(keep_cand[:, None, None], cand_cells, orig_valid_cells)
            applied_dead_cells = dead_cells & keep_cand[:, None, None]
            dead_pixels = applied_dead_cells[:, None].repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
            valid_pixels_corr = orig_valid_pixels & (~dead_pixels)
            hdr_sat_pixels = (sat_masks & orig_valid_pixels).sum()
            hdr_valid_pixels = orig_valid_pixels.sum()

        bayer = sample_bayer(sensor)
        use_contract = self.input_contract == "v1"
        if use_contract:
            c_gray = None
        elif wb_train is not None:
            c_gray = clean_gray(sensor, white_balance=wb_train).clamp_max(1.0)
        else:
            c_gray = clean_gray(sensor)

        noisy_views = []
        ratios: list[float] = []
        for i, req in enumerate(requests):
            if req.clean:
                noisy_views.append(bayer[2 * i].clone())
                noisy_views.append(bayer[2 * i + 1].clone())
            elif self.dark_raw:
                noisy_views.append(
                    self.eld.apply(bayer[2 * i], req.ratio_a, req.noise_a_seed, black_level=BLACK_LEVEL, rescale=False)
                )
                noisy_views.append(
                    self.eld.apply(bayer[2 * i + 1], req.ratio_b, req.noise_b_seed, black_level=BLACK_LEVEL, rescale=False)
                )
            elif self.eld_black_level_fix:
                noisy_views.append(
                    self.eld.apply(bayer[2 * i], req.ratio_a, req.noise_a_seed, black_level=BLACK_LEVEL, rescale=True)
                )
                noisy_views.append(
                    self.eld.apply(bayer[2 * i + 1], req.ratio_b, req.noise_b_seed, black_level=BLACK_LEVEL, rescale=True)
                )
            else:
                noisy_views.append(self.eld.apply(bayer[2 * i], req.ratio_a, req.noise_a_seed))
                noisy_views.append(self.eld.apply(bayer[2 * i + 1], req.ratio_b, req.noise_b_seed))
            ratios.extend((req.ratio_a, req.ratio_b))
        noisy = torch.stack(noisy_views, dim=0)
        contract_stats = None
        if use_contract:
            p = normalize_packed(pack_bayer_dn(noisy), black_level=BLACK_LEVEL, white_level=WHITE_LEVEL)
            ref_indices = torch.tensor(
                [2 * i + (1 if req.contract_ref else 0) for i, req in enumerate(requests)],
                device=self.device,
                dtype=torch.long,
            )
            gain_info = estimate_gain(p[ref_indices], CANON_WB_G_NORM)
            g0_pairs = gain_info["g0"]
            g0_views = g0_pairs.repeat_interleave(2)
            packed, knee_stats = apply_contract(p, CANON_WB_G_NORM, g0_views, return_stats=True)
            view_ratios = torch.tensor(
                [1.0 if req.clean else r for req in requests for r in (req.ratio_a, req.ratio_b)],
                device=self.device,
                dtype=sensor.dtype,
            ).view(-1, 1, 1, 1)
            p_clean_4ch = ((sensor[:, (0, 1, 1, 2)] - BLACK_LEVEL) / SIGNAL_RANGE) / view_ratios
            contracted_clean = apply_contract(p_clean_4ch, CANON_WB_G_NORM, g0_views)
            c_gray = (
                0.299 * contracted_clean[:, 0:1]
                + 0.587 * 0.5 * (contracted_clean[:, 1:2] + contracted_clean[:, 2:3])
                + 0.114 * contracted_clean[:, 3:4]
            )
            quantiles = torch.quantile(packed.reshape(-1), packed.new_tensor([0.50, 0.99]))
            valid_packed = valid_pixels[:, 0, 0::2, 0::2]
            view_p50 = torch.stack([
                torch.median(packed[v][:, valid_packed[v]])
                if valid_packed[v].any()
                else torch.median(packed[v])
                for v in range(2 * b)
            ])
            nonref_indices = torch.tensor(
                [2 * i + (0 if req.contract_ref else 1) for i, req in enumerate(requests)],
                device=self.device,
                dtype=torch.long,
            )
            ref_p50 = view_p50[ref_indices]
            nonref_p50 = view_p50[nonref_indices]
            nonref_ref_p50_ratio = nonref_p50 / ref_p50.clamp_min(1e-4)
            ref_ratios = [
                1.0 if req.clean else (req.ratio_b if req.contract_ref else req.ratio_a)
                for req in requests
            ]
            contract_stats = {
                "ref_ratios": ref_ratios,
                "g0": g0_pairs,
                "g_sig": gain_info["g_sig"],
                "g_noise": gain_info["g_noise"],
                "knee_active_pixels": knee_stats["knee_active_pixels"],
                "knee_total_pixels": knee_stats["knee_total_pixels"],
                "p50": quantiles[0],
                "p99": quantiles[1],
                "ref_p50": ref_p50,
                "nonref_p50": nonref_p50,
                "nonref_ref_p50_ratio": nonref_ref_p50_ratio,
            }
        else:
            packed = pack_student(noisy, white_balance=wb_train) if wb_train is not None else pack_student(noisy)
        valid_pixels_gray: torch.Tensor | None = None
        knee_active_mask: torch.Tensor | None = None
        if not use_contract and self.student_soft_knee < 1.0:
            packed, knee_active_mask = apply_student_soft_knee(packed, self.student_soft_knee)
            assert c_gray is not None
            cand_gray = valid_pixels & (c_gray <= self.student_soft_knee)
            keep_gray = cand_gray.flatten(1).sum(dim=1) >= 64
            valid_pixels_gray = torch.where(keep_gray[:, None, None, None], cand_gray, valid_pixels)
        batch = {
            "packed": packed,
            "clean_gray": c_gray,
            "valid_cells": valid_cells,
            "valid_pixels": valid_pixels,
            "srgb_gray": gray_srgb,
            "homographies": homographies,
            "ratios": ratios,
        }
        if valid_pixels_corr is not None:
            batch["valid_pixels_corr"] = valid_pixels_corr
        if valid_pixels_gray is not None:
            batch["valid_pixels_gray"] = valid_pixels_gray
        if self.hdr_prob > 0.0 or self.student_soft_knee < 1.0:
            batch["hdr_stats"] = {
                "hdr_pairs": hdr_pairs,
                "total_pairs": b,
                "hdr_sat_pixels": hdr_sat_pixels,
                "hdr_valid_pixels": hdr_valid_pixels,
                "knee_active_pixels": knee_active_mask.sum() if knee_active_mask is not None else None,
                "knee_total_pixels": int(knee_active_mask.numel()) if knee_active_mask is not None else 0,
            }
        if wb_samples is not None:
            batch["wb_stats"] = {
                "randomized_pairs": sum(1 for _, _, flag in wb_samples if flag),
                "total_pairs": b,
                "wb_red": [float(wb_r) for wb_r, _, _ in wb_samples],
                "wb_blue": [float(wb_b) for _, wb_b, _ in wb_samples],
            }
        if contract_stats is not None:
            batch["contract_stats"] = contract_stats
        if return_clean_packed:
            if use_contract:
                p_clean_packed = (
                    normalize_packed(pack_bayer_dn(bayer), black_level=BLACK_LEVEL, white_level=WHITE_LEVEL)
                    / view_ratios
                )
                batch["clean_packed"] = apply_contract(p_clean_packed, CANON_WB_G_NORM, g0_views)
            else:
                clean_p = pack_student(bayer, white_balance=wb_train) if wb_train is not None else pack_student(bayer)
                if self.student_soft_knee < 1.0:
                    clean_p, _ = apply_student_soft_knee(clean_p, self.student_soft_knee)
                batch["clean_packed"] = clean_p
        return batch
