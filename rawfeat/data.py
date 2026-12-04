"""COCO crops, independent sRGB appearance, shared-view warps, and online Raw pairs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import kornia
import numpy as np
import torch
from torch.nn import functional as F

from .noise import CanonELD
from .sensor import BLACK_LEVEL, clean_gray, pack_student, sample_bayer, unprocess_to_sensor_rgb


HEIGHT = 480
WIDTH = 640

_THREAD_LOCAL = threading.local()
_GEOMETRY_CACHE: dict[tuple[int, str], tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, float]] = {}
_FULL_VALID_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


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
    ):
        if device.type != "cuda":
            raise RuntimeError("Raw pair generation requires CUDA")
        self.eld = eld
        self.device = device
        self.geometry_preset = geometry_preset
        self.appearance_noop_prob = appearance_noop_prob

    def _finish_base(
        self,
        srgb: torch.Tensor,
        sensor: torch.Tensor,
        homography: torch.Tensor,
        crop: dict,
        image: str,
        *,
        precomputed_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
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
        return {"clean_bayer_dn": bayer, "srgb_gray": gray_srgb,
                "clean_gray": clean_gray(sensor), "valid_pixels": valid_pixels,
                "valid_cells": valid_cells, "homography": homography,
                "crop": crop, "image": image}

    @torch.no_grad()
    def generate_base(self, request: PairRequest, *, fixed_crop: bool = False) -> dict:
        images, crop = prepare_pair_images(
            request, fixed_crop=fixed_crop, appearance_noop_prob=self.appearance_noop_prob
        )
        homography, valid_pixels, valid_cells = _geometry_matrix_with_masks(
            request.geometry_seed, self.device, preset=self.geometry_preset
        )
        srgb = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).contiguous().float() / 255
        gain_b = request.rgb_gain if request.rgb_gain_b is None else request.rgb_gain_b
        gains = torch.tensor([request.rgb_gain, gain_b], device=self.device, dtype=srgb.dtype)
        sensor = unprocess_to_sensor_rgb(srgb, rgb_gain=gains)
        return self._finish_base(
            srgb, sensor, homography, crop, request.image, precomputed_masks=(valid_pixels, valid_cells)
        )

    @torch.no_grad()
    def apply_noise(self, base: dict, request: PairRequest) -> dict:
        bayer = base["clean_bayer_dn"]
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

        bayer = sample_bayer(sensor)
        gray_srgb = kornia.color.rgb_to_grayscale(srgb)
        c_gray = clean_gray(sensor)

        noisy_views = []
        ratios: list[float] = []
        for i, req in enumerate(requests):
            if req.clean:
                noisy_views.append(bayer[2 * i].clone())
                noisy_views.append(bayer[2 * i + 1].clone())
            else:
                noisy_views.append(self.eld.apply(bayer[2 * i], req.ratio_a, req.noise_a_seed))
                noisy_views.append(self.eld.apply(bayer[2 * i + 1], req.ratio_b, req.noise_b_seed))
            ratios.extend((req.ratio_a, req.ratio_b))
        noisy = torch.stack(noisy_views, dim=0)
        return {
            "packed": pack_student(noisy),
            "clean_gray": c_gray,
            "valid_cells": valid_cells,
            "valid_pixels": valid_pixels,
            "srgb_gray": gray_srgb,
            "homographies": homographies,
            "ratios": ratios,
        }
