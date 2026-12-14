"""Pure V4 online training/evaluation pair synthesis (v3b geometry, Moffat HDR, WB, ELD)."""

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

from .contract import apply_soft_knee
from .noise import CanonELD
from .sensor import (
    BLACK_LEVEL,
    CANON_BLUE_GAIN,
    CANON_RED_GAIN,
    SIGNAL_RANGE,
    WHITE_BALANCE,
    anchored_white_balance,
    clean_gray,
    pack_student,
    sample_bayer,
    unprocess_to_sensor_rgb,
)


HEIGHT = 480
WIDTH = 640
V3_RGB_GAIN = {"mean": 0.75, "std": 0.25, "min_inv_gain": 0.15, "max_inv_gain": 1.25}

_THREAD_LOCAL = threading.local()
_GEOMETRY_CACHE: dict[int, tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, float]] = {}
_FULL_VALID_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_COORD_GRID_CACHE: dict[tuple[int, torch.dtype, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_KERNEL_17 = np.ones((17, 17), dtype=np.uint8)
_ONES_F32 = np.ones((HEIGHT, WIDTH), dtype=np.float32)
_FULL_ERODED_CPU = np.zeros((1, HEIGHT, WIDTH), dtype=bool)
_FULL_ERODED_CPU[:, 8 : HEIGHT - 8, 8 : WIDTH - 8] = True
_FULL_CELLS_CPU = np.zeros((HEIGHT // 8, WIDTH // 8), dtype=bool)
_FULL_CELLS_CPU[1 : HEIGHT // 8 - 1, 1 : WIDTH // 8 - 1] = True


def _device_key(device: torch.device) -> int:
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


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
    """Sample independent anisotropic elliptical Moffat HDR light sources for training."""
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
    grid_key = (_device_key(device), dtype, height, width)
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


def render_moffat_lmaps_batch(
    hdr_params: list[dict[str, Any] | None],
    *,
    height: int = HEIGHT,
    width: int = WIDTH,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[int], torch.Tensor | None]:
    """Batch-render Moffat Lmaps for all active HDR views in one vectorized GPU pass."""
    active_views: list[int] = []
    ambients: list[float] = []
    slots: list[int] = []
    lx, ly, l_inv_su, l_inv_sv, l_cos, l_sin, l_beta, l_amp = [], [], [], [], [], [], [], []
    for pair_idx, hdr_p in enumerate(hdr_params):
        if hdr_p is None:
            continue
        for offset, amb_key, lights_key in ((0, "a_a", "lights_a"), (1, "a_b", "lights_b")):
            slot = len(active_views)
            active_views.append(2 * pair_idx + offset)
            ambients.append(float(hdr_p[amb_key]))
            for light in hdr_p[lights_key]:
                su = float(light["s"])
                sv = su * float(light["ar"])
                theta = float(light["theta"])
                slots.append(slot)
                lx.append(float(light["x"]))
                ly.append(float(light["y"]))
                l_inv_su.append(1.0 / su)
                l_inv_sv.append(1.0 / sv)
                l_cos.append(math.cos(theta))
                l_sin.append(math.sin(theta))
                l_beta.append(float(light["beta"]))
                l_amp.append(float(light["A"]))
    if not active_views:
        return active_views, None

    grid_key = (_device_key(device), dtype, height, width)
    grid = _COORD_GRID_CACHE.get(grid_key)
    if grid is None:
        ys = torch.arange(height, device=device, dtype=dtype).view(height, 1)
        xs = torch.arange(width, device=device, dtype=dtype).view(1, width)
        grid = (ys, xs)
        _COORD_GRID_CACHE[grid_key] = grid
    ys, xs = grid

    m = len(active_views)
    lmaps = torch.ones((m, height, width), device=device, dtype=dtype)
    if slots:
        lp = torch.tensor(
            [lx, ly, l_inv_su, l_inv_sv, l_cos, l_sin, l_beta, l_amp], dtype=dtype
        ).to(device=device, non_blocking=True)
        slot_t = torch.tensor(slots, dtype=torch.long).to(device=device, non_blocking=True)
        dx = xs.unsqueeze(0) - lp[0][:, None, None]
        dy = ys.unsqueeze(0) - lp[1][:, None, None]
        u = (dx * lp[4][:, None, None] + dy * lp[5][:, None, None]) * lp[2][:, None, None]
        v = (-dx * lp[5][:, None, None] + dy * lp[4][:, None, None]) * lp[3][:, None, None]
        contrib = lp[7][:, None, None] * (1.0 + u.square() + v.square()).pow(-lp[6][:, None, None])
        lmaps.index_add_(0, slot_t, contrib)
    amb_t = torch.tensor(ambients, dtype=dtype).to(device=device, non_blocking=True)
    lmaps.mul_(amb_t[:, None, None])
    return active_views, lmaps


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


def _appearance_pipeline(noop_prob: float = 0.40) -> A.Compose:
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


def _geometry_modules(device: torch.device) -> tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, float]:
    """V4 (v3b) geometry augmentation modules: wide affine + distortion_scale=0.35 perspective."""
    dev_key = _device_key(device)
    cached = _GEOMETRY_CACHE.get(dev_key)
    if cached is None:
        affine = kornia.augmentation.RandomAffine(
            30.0, translate=(0.1, 0.1), scale=(0.65, 1.45), shear=(-20.0, 20.0, -20.0, 20.0), p=1.0
        ).to(device)
        perspective = kornia.augmentation.RandomPerspective(
            distortion_scale=torch.tensor(0.35, device=device, dtype=torch.float32), p=1.0
        ).to(device)
        perspective.set_rng_device_and_dtype(device=device, dtype=torch.float32)
        dummy = torch.zeros((1, 1, HEIGHT, WIDTH), device=device)
        cached = (affine, perspective, dummy, 0.35)
        _GEOMETRY_CACHE[dev_key] = cached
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


def image_paths(coco_root: str | Path, split: str | None = None) -> list[Path]:
    root = Path(coco_root)
    directory = root / split if split and (root / split).is_dir() else root
    paths = sorted(directory.glob("*.jpg"))
    if not paths:
        target = root / split if split else root
        raise FileNotFoundError(f"no JPEG images in {target}")
    return paths


def crop_rgb(path: str | Path, seed: int, *, fixed: bool = False) -> np.ndarray:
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
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    left = (resized_width - WIDTH) // 2 if fixed else int(rng.integers(0, resized_width - WIDTH + 1))
    top = (resized_height - HEIGHT) // 2 if fixed else int(rng.integers(0, resized_height - HEIGHT + 1))
    return resized[top : top + HEIGHT, left : left + WIDTH].copy()


def appearance(image: np.ndarray, seed: int, *, noop_prob: float = 0.40) -> np.ndarray:
    pipe = _appearance_pipeline(noop_prob)
    pipe.set_random_seed(seed)
    return pipe(image=image)["image"]


def prepare_pair_images(
    request: PairRequest,
    *,
    fixed_crop: bool = False,
    appearance_noop_prob: float = 0.40,
) -> np.ndarray:
    """Pure CPU deterministic crop + dual-view appearance synthesis."""
    base = crop_rgb(request.image, request.crop_seed, fixed=fixed_crop)
    return np.stack((
        appearance(base, request.appearance_a_seed, noop_prob=appearance_noop_prob),
        appearance(base, request.appearance_b_seed, noop_prob=appearance_noop_prob),
    ))


def _erode_masks(region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary 17x17 all-ones erosion via exact separable 1D max-pooling."""
    padded = F.pad(region, (8, 8, 8, 8), value=0)
    inv = 1.0 - padded
    eroded_inv = F.max_pool2d(F.max_pool2d(inv, (1, 17), stride=1), (17, 1), stride=1)
    eroded = (1.0 - eroded_inv) > 0.5
    cells = F.avg_pool2d(eroded.float(), 8, 8) == 1
    return eroded, cells[:, 0]


def _full_valid_masks(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = _device_key(device)
    cached = _FULL_VALID_CACHE.get(key)
    if cached is None:
        full = torch.ones((1, 1, HEIGHT, WIDTH), device=device)
        cached = _erode_masks(full)
        _FULL_VALID_CACHE[key] = cached
    return cached


def _sample_homography_attempt(seed: int, attempt: int, device: torch.device) -> torch.Tensor:
    affine, perspective, dummy, _ = _geometry_modules(device)
    devices = [_device_key(device)] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + attempt)
        p_aff = affine.generate_parameters(dummy.shape)
        m_aff = affine.compute_transformation(dummy, p_aff, flags=affine.flags)
        p_per = perspective.generate_parameters(dummy.shape)
        m_per = perspective.compute_transformation(dummy, p_per, flags=perspective.flags)
        return (m_per @ m_aff)[0]


def _valid_masks_batched(homographies: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = homographies.shape[0]
    ones = torch.ones((n, 1, HEIGHT, WIDTH), device=homographies.device, dtype=homographies.dtype)
    warped = kornia.geometry.transform.warp_perspective(ones, homographies, (HEIGHT, WIDTH), align_corners=True)
    return _erode_masks((warped >= 0.999).float())


def _geometry_matrix_with_masks(
    seed: int,
    device: torch.device,
    max_attempts: int = 30,
    start_attempt: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full_eroded, full_cells = _full_valid_masks(device)
    _, _, _, min_cov = _geometry_modules(device)
    for attempt in range(start_attempt, max_attempts):
        homography = _sample_homography_attempt(seed, attempt, device)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched attempt-0 homography + mask check with exact per-slot retry fallback."""
    b = len(seeds)
    full_eroded, full_cells = _full_valid_masks(device)
    affine, perspective, dummy, min_cov = _geometry_modules(device)
    devices = [_device_key(device)] if device.type == "cuda" else []
    pas, pps = [], []
    with torch.random.fork_rng(devices=devices):
        for seed in seeds:
            torch.manual_seed(seed)
            pas.append(affine.generate_parameters(dummy.shape))
            pps.append(perspective.generate_parameters(dummy.shape))
    pa_b = {k: torch.cat([p[k] for p in pas], dim=0) for k in pas[0]}
    pp_b = {k: torch.cat([p[k] for p in pps], dim=0) for k in pps[0]}
    dummy_b = dummy.expand(b, -1, -1, -1)
    h0 = perspective.compute_transformation(dummy_b, pp_b, flags=perspective.flags) @ affine.compute_transformation(
        dummy_b, pa_b, flags=affine.flags
    )

    both = torch.cat((h0, torch.linalg.inv(h0)), dim=0)
    eroded_both, cells_both = _valid_masks_batched(both)
    cov = eroded_both.flatten(1).float().mean(dim=1)
    ok = ((cov[:b] >= min_cov) & (cov[b:] >= min_cov)).tolist()

    homographies = list(h0.unbind(0))
    eroded_b = list(eroded_both[:b].unbind(0))
    cells_b = list(cells_both[:b].unbind(0))
    for i, passed in enumerate(ok):
        if not passed:
            h_i, vp_i, vc_i = _geometry_matrix_with_masks(seeds[i], device, max_attempts=max_attempts, start_attempt=1)
            homographies[i] = h_i
            eroded_b[i] = vp_i[1]
            cells_b[i] = vc_i[1]

    valid_pixels = torch.stack([t for eb in eroded_b for t in (full_eroded[0], eb)], dim=0)
    valid_cells = torch.stack([t for cb in cells_b for t in (full_cells[0], cb)], dim=0)
    return torch.stack(homographies, dim=0), valid_pixels, valid_cells


def geometry_matrix_with_masks_cpu(
    seed: int,
    max_attempts: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CPU-only Kornia v3b homography + float32 >=0.999 warp and 17x17 eroded valid masks."""
    cpu = torch.device("cpu")
    affine, perspective, dummy, min_cov = _geometry_modules(cpu)
    for attempt in range(max_attempts):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + attempt)
            p_aff = affine.generate_parameters(dummy.shape)
            m_aff = affine.compute_transformation(dummy, p_aff, flags=affine.flags)
            p_per = perspective.generate_parameters(dummy.shape)
            m_per = perspective.compute_transformation(dummy, p_per, flags=perspective.flags)
            h_f32 = (m_per @ m_aff)[0].numpy().astype(np.float32, copy=False)
        h_f64 = h_f32.astype(np.float64)
        try:
            h_inv_f64 = np.linalg.inv(h_f64)
        except np.linalg.LinAlgError:
            continue
        w_fwd = cv2.warpPerspective(
            _ONES_F32, h_f64, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        e_fwd = cv2.erode(
            (w_fwd >= 0.999).astype(np.uint8), _KERNEL_17, borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)
        if float(e_fwd.mean()) < min_cov:
            continue
        w_inv = cv2.warpPerspective(
            _ONES_F32, h_inv_f64, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        e_inv = cv2.erode(
            (w_inv >= 0.999).astype(np.uint8), _KERNEL_17, borderType=cv2.BORDER_CONSTANT, borderValue=0
        ).astype(bool)
        if float(e_inv.mean()) < min_cov:
            continue
        cells_fwd = e_fwd.reshape(HEIGHT // 8, 8, WIDTH // 8, 8).all(axis=(1, 3))
        valid_pixels = np.stack((_FULL_ERODED_CPU, e_fwd[None]), axis=0)
        valid_cells = np.stack((_FULL_CELLS_CPU, cells_fwd), axis=0)
        return h_f32, valid_pixels, valid_cells
    raise RuntimeError(f"could not sample a geometric pair with >={min_cov:.0%} common coverage")


class PairGenerator:
    """V4 online synthetic Raw pair generator for GPU training and 0-cache evaluation."""

    def __init__(
        self,
        eld: CanonELD,
        device: torch.device,
        *,
        appearance_noop_prob: float = 0.40,
        hdr_prob: float = 0.30,
        hdr_glare_cap: float = 2.5,
        student_soft_knee: float = 0.35,
        wb_random_prob: float = 0.35,
        wb_red_range: tuple[float, float] | list[float] = (1.10, 2.60),
        wb_blue_range: tuple[float, float] | list[float] = (1.10, 4.00),
    ):
        if device.type != "cuda":
            raise RuntimeError("Raw pair generation requires CUDA")
        self.eld = eld
        self.device = device
        self.appearance_noop_prob = float(appearance_noop_prob)
        self.hdr_prob = float(hdr_prob)
        self.hdr_glare_cap = float(hdr_glare_cap)
        self.student_soft_knee = float(student_soft_knee)
        self.wb_random_prob = float(wb_random_prob)
        self.wb_red_range = (float(wb_red_range[0]), float(wb_red_range[1]))
        self.wb_blue_range = (float(wb_blue_range[0]), float(wb_blue_range[1]))

    @torch.no_grad()
    def generate_base(
        self,
        request: PairRequest,
        *,
        fixed_crop: bool = True,
        prepared_images: np.ndarray | None = None,
        red_gain: float | None = None,
        blue_gain: float | None = None,
    ) -> dict[str, Any]:
        """Generate clean warped pair base for 0-cache synthetic evaluation."""
        images = (
            prepare_pair_images(request, fixed_crop=fixed_crop, appearance_noop_prob=self.appearance_noop_prob)
            if prepared_images is None
            else prepared_images
        )
        homography, valid_pixels, valid_cells = _geometry_matrix_with_masks(request.geometry_seed, self.device)
        srgb = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).contiguous().float() / 255
        gain_b = request.rgb_gain if request.rgb_gain_b is None else request.rgb_gain_b
        gains = torch.tensor([request.rgb_gain, gain_b], device=self.device, dtype=srgb.dtype)
        if red_gain is None and blue_gain is None:
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=gains)
        else:
            rg = CANON_RED_GAIN if red_gain is None else float(red_gain)
            bg = CANON_BLUE_GAIN if blue_gain is None else float(blue_gain)
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=gains, red_gain=rg, blue_gain=bg)

        ones = torch.ones_like(sensor[1:2, :1])
        warped = kornia.geometry.transform.warp_perspective(
            torch.cat((sensor[1:2], ones), dim=1), homography[None], (HEIGHT, WIDTH), align_corners=True
        )
        sensor = sensor.clone()
        sensor[1:2] = warped[:, 0:3] + (1.0 - warped[:, 3:4]) * BLACK_LEVEL
        return {
            "clean_bayer_dn": sample_bayer(sensor),
            "valid_pixels": valid_pixels,
            "valid_cells": valid_cells,
            "homography": homography,
            "image": request.image,
        }

    @torch.no_grad()
    def apply_dark_noise(self, clean_bayer_dn: torch.Tensor, request: PairRequest) -> torch.Tensor:
        """Apply physical un-rescaled (dark-raw) ELD noise for Contract V1 evaluation."""
        if request.clean:
            return clean_bayer_dn.clone()
        return torch.stack((
            self.eld.apply(clean_bayer_dn[0], request.ratio_a, request.noise_a_seed, black_level=BLACK_LEVEL, rescale=False),
            self.eld.apply(clean_bayer_dn[1], request.ratio_b, request.noise_b_seed, black_level=BLACK_LEVEL, rescale=False),
        ))

    @torch.no_grad()
    def _synthesize_batch(
        self,
        srgb: torch.Tensor,
        homographies: torch.Tensor,
        valid_pixels: torch.Tensor,
        valid_cells: torch.Tensor,
        rgb_gains: torch.Tensor,
        wb_red: torch.Tensor | None,
        wb_blue: torch.Tensor | None,
        hdr_params: list[dict[str, Any] | None] | None,
        ratios: list[float],
        noise_seeds: list[int],
        clean_flags: list[bool],
    ) -> dict[str, Any]:
        b = homographies.shape[0]
        wb_train: torch.Tensor | None = None
        if wb_red is not None and wb_blue is not None:
            wb_train_raw = anchored_white_balance(wb_red, wb_blue)
            assert isinstance(wb_train_raw, torch.Tensor)
            wb_train = wb_train_raw
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=rgb_gains, red_gain=wb_red, blue_gain=wb_blue)
        else:
            sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=rgb_gains)

        ones = torch.ones((b, 1, HEIGHT, WIDTH), device=self.device, dtype=srgb.dtype)
        warped = kornia.geometry.transform.warp_perspective(
            torch.cat((srgb[1::2], sensor[1::2], ones), dim=1), homographies, (HEIGHT, WIDTH), align_corners=True
        )
        srgb[1::2] = warped[:, 0:3]
        sensor[1::2] = warped[:, 3:6] + (1.0 - warped[:, 6:7]) * BLACK_LEVEL
        gray_srgb = kornia.color.rgb_to_grayscale(srgb)

        valid_pixels_corr: torch.Tensor | None = None
        if hdr_params is not None:
            orig_valid_pixels = valid_pixels
            orig_valid_cells = valid_cells
            active_views, lmaps = render_moffat_lmaps_batch(hdr_params, device=self.device, dtype=sensor.dtype)
            if lmaps is not None:
                m = len(active_views)
                v_idx = torch.tensor(active_views, dtype=torch.long).to(device=self.device, non_blocking=True)
                r_active_list = [1.0 if clean_flags[v // 2] else float(ratios[v]) for v in active_views]
                r_active = torch.tensor(r_active_list, dtype=sensor.dtype).to(
                    device=self.device, non_blocking=True
                ).view(m, 1, 1, 1)
                sig_clean = (sensor[v_idx] - BLACK_LEVEL).clamp_min(0.0)
                sig_exposed = (sig_clean * lmaps.unsqueeze(1)) / r_active
                adc_sat = sig_exposed.amax(dim=1, keepdim=True) >= SIGNAL_RANGE
                sig_sat = sig_exposed.clamp_max(SIGNAL_RANGE)
                if self.hdr_glare_cap > 0.0:
                    sig_norm = (sig_sat * r_active) / SIGNAL_RANGE
                    if wb_train is not None:
                        wb_a = wb_train[v_idx]
                        w_r, w_g, w_b = wb_a[:, 0:1, None, None], wb_a[:, 1:2, None, None], wb_a[:, 3:4, None, None]
                    else:
                        w_r, w_g, w_b = WHITE_BALANCE[0], WHITE_BALANCE[1], WHITE_BALANCE[3]
                    lum_pre_knee = 0.25 * (w_r * sig_norm[:, 0:1] + 2.0 * w_g * sig_norm[:, 1:2] + w_b * sig_norm[:, 2:3])
                    sat_active = adc_sat | (lum_pre_knee >= self.hdr_glare_cap)
                else:
                    sat_active = adc_sat
                sat_masks = torch.zeros((2 * b, 1, HEIGHT, WIDTH), device=self.device, dtype=torch.bool)
                sat_masks[v_idx] = sat_active
                sensor[v_idx] = sig_sat * r_active + BLACK_LEVEL

                cell_sat_frac = F.avg_pool2d(sat_masks.float(), 8, 8)[:, 0]
                dead_cells = cell_sat_frac > 0.5
                cand_cells = orig_valid_cells & (~dead_cells)
                keep_cand = cand_cells.flatten(1).sum(dim=1) >= 16
                valid_cells = torch.where(keep_cand[:, None, None], cand_cells, orig_valid_cells)
                applied_dead_cells = dead_cells & keep_cand[:, None, None]
                dead_pixels = applied_dead_cells[:, None].repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                valid_pixels_corr = orig_valid_pixels & (~dead_pixels)
            else:
                valid_pixels_corr = orig_valid_pixels

        bayer = sample_bayer(sensor)
        c_gray = clean_gray(sensor, white_balance=wb_train).clamp_max(1.0) if wb_train is not None else clean_gray(sensor)

        if not any(clean_flags):
            noisy = self.eld.apply_batch(bayer, ratios, noise_seeds, black_level=BLACK_LEVEL, rescale=True)
        elif all(clean_flags):
            noisy = bayer
        else:
            noisy = bayer.clone()
            noisy_idx = [v for v in range(2 * b) if not clean_flags[v // 2]]
            idx_t = torch.tensor(noisy_idx, dtype=torch.long).to(device=self.device, non_blocking=True)
            noisy[idx_t] = self.eld.apply_batch(
                bayer[idx_t],
                [ratios[v] for v in noisy_idx],
                [noise_seeds[v] for v in noisy_idx],
                black_level=BLACK_LEVEL,
                rescale=True,
            )
        packed = pack_student(noisy, white_balance=wb_train) if wb_train is not None else pack_student(noisy)

        valid_pixels_gray: torch.Tensor | None = None
        if self.student_soft_knee < 1.0:
            packed, _ = apply_soft_knee(packed, self.student_soft_knee)
            cand_gray = valid_pixels & (c_gray <= self.student_soft_knee)
            keep_gray = cand_gray.flatten(1).sum(dim=1) >= 64
            valid_pixels_gray = torch.where(keep_gray[:, None, None, None], cand_gray, valid_pixels)

        batch: dict[str, Any] = {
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
        return batch

    @torch.no_grad()
    def generate_from_cpu_batch(self, cpu_batch: dict[str, Any]) -> dict[str, Any]:
        """Zero-sync GPU synthesis from pinned CPU tensors prepared in DataLoader workers."""
        srgb = cpu_batch["images"].to(self.device, non_blocking=True).permute(0, 3, 1, 2).contiguous().float() * (
            1.0 / 255.0
        )
        homographies = cpu_batch["homographies"].to(self.device, non_blocking=True)
        valid_pixels = cpu_batch["valid_pixels"].to(self.device, non_blocking=True)
        valid_cells = cpu_batch["valid_cells"].to(self.device, non_blocking=True)
        rgb_gains = cpu_batch["rgb_gains"].to(self.device, non_blocking=True)
        wb_red = cpu_batch["wb_red"].to(self.device, non_blocking=True) if self.wb_random_prob > 0.0 else None
        wb_blue = cpu_batch["wb_blue"].to(self.device, non_blocking=True) if self.wb_random_prob > 0.0 else None
        hdr_params = cpu_batch["hdr_params"] if self.hdr_prob > 0.0 else None
        return self._synthesize_batch(
            srgb,
            homographies,
            valid_pixels,
            valid_cells,
            rgb_gains,
            wb_red,
            wb_blue,
            hdr_params,
            cpu_batch["ratios"],
            cpu_batch["noise_seeds"],
            cpu_batch["clean_flags"],
        )

    @torch.no_grad()
    def generate_batch(
        self,
        requests: list[PairRequest],
        *,
        prepared_images: list[np.ndarray] | None = None,
        fixed_crop: bool = False,
    ) -> dict[str, Any]:
        """Batched GPU synthesis for a V4 training microbatch."""
        if prepared_images is None:
            prepared_images = [
                prepare_pair_images(req, fixed_crop=fixed_crop, appearance_noop_prob=self.appearance_noop_prob)
                for req in requests
            ]
        images_all = np.concatenate(prepared_images, axis=0)
        homographies, valid_pixels, valid_cells = _geometry_batch_with_masks(
            [req.geometry_seed for req in requests], self.device
        )
        srgb = torch.from_numpy(images_all).to(self.device).permute(0, 3, 1, 2).contiguous().float() * (1.0 / 255.0)
        rgb_gains = torch.tensor(
            [g for req in requests for g in (req.rgb_gain, req.rgb_gain if req.rgb_gain_b is None else req.rgb_gain_b)],
            device=self.device,
            dtype=srgb.dtype,
        )
        wb_red = wb_blue = None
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
            wb_red = torch.tensor([r for r, _, _ in wb_samples for _ in range(2)], device=self.device, dtype=srgb.dtype)
            wb_blue = torch.tensor([bl for _, bl, _ in wb_samples for _ in range(2)], device=self.device, dtype=srgb.dtype)
        hdr_params: list[dict[str, Any] | None] | None = None
        if self.hdr_prob > 0.0:
            homographies_np = homographies.detach().cpu().numpy()
            hdr_params = [
                sample_online_hdr_params(
                    req.crop_seed, req.geometry_seed, homographies_np[i], hdr_prob=self.hdr_prob, height=HEIGHT, width=WIDTH
                )
                for i, req in enumerate(requests)
            ]
        ratios = [r for req in requests for r in (req.ratio_a, req.ratio_b)]
        noise_seeds = [s for req in requests for s in (req.noise_a_seed, req.noise_b_seed)]
        clean_flags = [req.clean for req in requests]
        return self._synthesize_batch(
            srgb,
            homographies,
            valid_pixels,
            valid_cells,
            rgb_gains,
            wb_red,
            wb_blue,
            hdr_params,
            ratios,
            noise_seeds,
            clean_flags,
        )
