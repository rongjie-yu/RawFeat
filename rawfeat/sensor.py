"""Brooks Unprocessing (CVPR 2019) and calibrated Canon EOS 5D4 sensor domain."""

from __future__ import annotations

import numpy as np
import torch


BLACK_LEVEL = 2048.0
WHITE_LEVEL = 16383.0
SIGNAL_RANGE = WHITE_LEVEL - BLACK_LEVEL

# Canon EOS 5D Mark IV white balance ratios (R:G:B = 2020:1024:1458).
CANON_RED_GAIN = 2020.0 / 1024.0
CANON_BLUE_GAIN = 1458.0 / 1024.0
# Normalized by max gain (R) so clean white-balanced student inputs stay in [0, 1].
WHITE_BALANCE = (1.0, 1024.0 / 2020.0, 1024.0 / 2020.0, 1458.0 / 2020.0)
WB_ANCHOR = 1.0 / CANON_RED_GAIN


def anchored_white_balance(
    red_gain: float | torch.Tensor,
    blue_gain: float | torch.Tensor,
) -> tuple[float, float, float, float] | torch.Tensor:
    """Construct brightness-anchored 4-channel RGGB white balance WB_ANCHOR * (wb_R, 1, 1, wb_B)."""
    if isinstance(red_gain, torch.Tensor) or isinstance(blue_gain, torch.Tensor):
        red_t = torch.as_tensor(red_gain)
        blue_t = torch.as_tensor(blue_gain, device=red_t.device, dtype=red_t.dtype)
        ones = torch.ones_like(red_t)
        return torch.stack((red_t * WB_ANCHOR, ones * WB_ANCHOR, ones * WB_ANCHOR, blue_t * WB_ANCHOR), dim=-1)
    return (
        WB_ANCHOR * float(red_gain),
        WB_ANCHOR,
        WB_ANCHOR,
        WB_ANCHOR * float(blue_gain),
    )

# Standard sRGB -> CIE XYZ (D65) matrix used in Brooks et al., CVPR 2019.
SRGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)

# Official LibRaw D65 XYZ -> Camera matrix for Canon EOS 5D Mark IV (scaled by 1e-4).
CANON_EOS_5D4_XYZ2CAM = (
    (0.6446, -0.0366, -0.0864),
    (-0.4436, 1.2204, 0.2513),
    (-0.0952, 0.2496, 0.6348),
)


def make_rgb2cam(
    xyz2cam: torch.Tensor | tuple[tuple[float, ...], ...],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute row-normalized sRGB -> Camera RGB color correction matrix."""
    xyz2cam_t = torch.as_tensor(xyz2cam, device=device, dtype=dtype)
    rgb2xyz_t = torch.as_tensor(SRGB_TO_XYZ, device=xyz2cam_t.device, dtype=xyz2cam_t.dtype)
    rgb2cam = xyz2cam_t @ rgb2xyz_t
    return rgb2cam / rgb2cam.sum(dim=-1, keepdim=True)


def canon_rgb2cam(
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Row-normalized sRGB -> Camera RGB matrix for Canon EOS 5D Mark IV."""
    return make_rgb2cam(CANON_EOS_5D4_XYZ2CAM, device=device, dtype=dtype)


def sample_rgb_gain(
    seed: int,
    *,
    mean: float = 0.8,
    std: float = 0.1,
    min_inv_gain: float = 0.4,
    max_inv_gain: float = 1.2,
) -> float:
    """Sample Unprocessing global brightening gain 1 / N(0.8, 0.1) with safe clamping."""
    rng = np.random.default_rng(seed)
    inv_gain = float(np.clip(rng.normal(mean, std), min_inv_gain, max_inv_gain))
    return 1.0 / inv_gain


def inverse_smoothstep(image: torch.Tensor) -> torch.Tensor:
    """Approximately invert a global S-curve tone mapping operator."""
    clamped = image.clamp(0.0, 1.0)
    return 0.5 - torch.sin(torch.asin((1.0 - 2.0 * clamped).clamp(-1.0, 1.0)) / 3.0)


def gamma_expansion(image: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
    """Invert gamma compression from sRGB to linear light space."""
    return image.clamp_min(1e-8).pow(gamma)


def apply_ccm(image: torch.Tensor, rgb2cam: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 color correction matrix to NCHW RGB tensors."""
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("apply_ccm expects an NCHW tensor with 3 channels")
    matrix = rgb2cam.to(device=image.device, dtype=image.dtype)
    if matrix.ndim == 2:
        return torch.einsum("ij,njhw->nihw", matrix, image)
    if matrix.ndim == 3:
        return torch.einsum("nij,njhw->nihw", matrix, image)
    raise ValueError("rgb2cam must have shape (3, 3) or (N, 3, 3)")


def safe_invert_gains(
    image: torch.Tensor,
    rgb_gain: float | torch.Tensor = 1.0,
    red_gain: float | torch.Tensor = CANON_RED_GAIN,
    blue_gain: float | torch.Tensor = CANON_BLUE_GAIN,
    *,
    inflection: float = 0.9,
) -> torch.Tensor:
    """Invert global and white-balance gains while preserving saturated highlights."""
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("safe_invert_gains expects an NCHW tensor with 3 channels")
    rgb_t = torch.as_tensor(rgb_gain, device=image.device, dtype=image.dtype)
    red_t = torch.as_tensor(red_gain, device=image.device, dtype=image.dtype)
    blue_t = torch.as_tensor(blue_gain, device=image.device, dtype=image.dtype)
    ones = torch.ones_like(red_t)
    gains = torch.stack((1.0 / red_t, ones, 1.0 / blue_t), dim=-1) / rgb_t[..., None]
    if gains.ndim == 1:
        gains = gains[None, :, None, None]
    elif gains.ndim == 2:
        gains = gains[:, :, None, None]
    else:
        raise ValueError("gains must broadcast to (3,) or (N, 3)")

    gray = image.mean(dim=1, keepdim=True)
    mask = ((gray - inflection).clamp_min(0.0) / (1.0 - inflection)).square()
    safe_gains = torch.maximum(mask + (1.0 - mask) * gains, gains)
    return image * safe_gains


def unprocess_to_sensor_rgb(
    srgb: torch.Tensor,
    *,
    rgb_gain: float | torch.Tensor = 1.0,
    red_gain: float | torch.Tensor = CANON_RED_GAIN,
    blue_gain: float | torch.Tensor = CANON_BLUE_GAIN,
    rgb2cam: torch.Tensor | None = None,
    black_level: float = BLACK_LEVEL,
    white_level: float = WHITE_LEVEL,
) -> torch.Tensor:
    """Unprocess [0, 1] NCHW sRGB images into continuous linear sensor RGB DN."""
    if srgb.ndim != 4 or srgb.shape[1] != 3:
        raise ValueError("srgb input must be NCHW RGB")
    matrix = canon_rgb2cam(device=srgb.device, dtype=srgb.dtype) if rgb2cam is None else rgb2cam
    linear = inverse_smoothstep(srgb)
    linear = gamma_expansion(linear)
    camera_rgb = apply_ccm(linear, matrix)
    camera_rgb = safe_invert_gains(camera_rgb, rgb_gain=rgb_gain, red_gain=red_gain, blue_gain=blue_gain)
    signal_range = white_level - black_level
    return camera_rgb.clamp(0.0, 1.0) * signal_range + black_level


def sample_bayer(sensor_rgb: torch.Tensor) -> torch.Tensor:
    """RGGB sampling at fixed phase, without warping the mosaic."""
    n, channels, height, width = sensor_rgb.shape
    if channels != 3 or height % 2 or width % 2:
        raise ValueError("sensor RGB must have three channels and even spatial dimensions")
    bayer = torch.empty((n, height, width), dtype=sensor_rgb.dtype, device=sensor_rgb.device)
    bayer[:, 0::2, 0::2] = sensor_rgb[:, 0, 0::2, 0::2]
    bayer[:, 0::2, 1::2] = sensor_rgb[:, 1, 0::2, 1::2]
    bayer[:, 1::2, 0::2] = sensor_rgb[:, 1, 1::2, 0::2]
    bayer[:, 1::2, 1::2] = sensor_rgb[:, 2, 1::2, 1::2]
    return bayer


def pack_student(
    noisy_bayer_dn: torch.Tensor,
    *,
    white_balance: tuple[float, float, float, float] | torch.Tensor = WHITE_BALANCE,
    black_level: float = BLACK_LEVEL,
    white_level: float = WHITE_LEVEL,
) -> torch.Tensor:
    """Black subtraction, level normalization and WB scaling; preserve negatives."""
    normalized = (noisy_bayer_dn - black_level) / (white_level - black_level)
    packed = torch.stack(
        (
            normalized[:, 0::2, 0::2],
            normalized[:, 0::2, 1::2],
            normalized[:, 1::2, 0::2],
            normalized[:, 1::2, 1::2],
        ),
        dim=1,
    )
    wb = torch.as_tensor(white_balance, device=packed.device, dtype=packed.dtype)
    if wb.ndim == 1:
        wb = wb[None, :, None, None]
    elif wb.ndim == 2:
        wb = wb[:, :, None, None]
    return packed * wb


def clean_gray(
    sensor_rgb: torch.Tensor,
    *,
    white_balance: tuple[float, float, float, float] | torch.Tensor = WHITE_BALANCE,
    black_level: float = BLACK_LEVEL,
    white_level: float = WHITE_LEVEL,
) -> torch.Tensor:
    """Full Bayer-resolution linear gray after the same level and WB mapping."""
    wb_full = torch.as_tensor(white_balance, device=sensor_rgb.device, dtype=sensor_rgb.dtype)
    if wb_full.ndim == 1 and wb_full.shape[0] == 4:
        wb = torch.stack((wb_full[0], wb_full[1], wb_full[3]))[None, :, None, None]
    elif wb_full.ndim == 2 and wb_full.shape[1] == 4:
        wb = torch.stack((wb_full[:, 0], wb_full[:, 1], wb_full[:, 3]), dim=1)[:, :, None, None]
    elif wb_full.ndim == 1 and wb_full.shape[0] == 3:
        wb = wb_full[None, :, None, None]
    else:
        raise ValueError("white_balance must have 3 or 4 channels")
    linear = (sensor_rgb - black_level) / (white_level - black_level) * wb
    weights = sensor_rgb.new_tensor((0.299, 0.587, 0.114))[None, :, None, None]
    return (linear * weights).sum(dim=1, keepdim=True)
