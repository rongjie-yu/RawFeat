"""Causal deterministic input normalization contract (V1) for RawFeat."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .sensor import BLACK_LEVEL, CANON_BLUE_GAIN, CANON_RED_GAIN, WHITE_LEVEL


CONTRACT_V1: dict[str, Any] = {
    "version": "v1",
    "L_target": 0.08,
    "sigma_max": 0.012,
    "knee": 0.35,
    "eps_L": 2.5e-4,
    "g_min": 0.25,
    "stride": 8,
    "inv_sqrt6": 0.40824829,
    "bot25_scale": 6.337,
    "nz_bot50_scale": 1.25,
    "nz_min_count": 64,
    "nz_thresh": 1e-7,
}

# Canon EOS 5D Mark IV white balance normalized by G (R/G, 1, 1, B/G).
CANON_WB_G_NORM: tuple[float, float, float, float] = (
    CANON_RED_GAIN,
    1.0,
    1.0,
    CANON_BLUE_GAIN,
)


def contract_v1_json_spec() -> dict[str, Any]:
    """Return a JSON-serializable specification of Contract V1 constants and formulas."""
    return {
        "name": "rawfeat.contract.v1",
        "constants": dict(CONTRACT_V1),
        "canon_domain": {
            "bayer_order": ["R", "Gr", "Gb", "B"],
            "black_level": BLACK_LEVEL,
            "white_level": WHITE_LEVEL,
            "white_balance_g_norm": list(CANON_WB_G_NORM),
        },
        "formulas": {
            "normalize": "p_c = (DN_c - B) / (W - B)  # negatives preserved",
            "luminance": "L = mean_c(w_c * p_c) sampled at stride=8",
            "logavg": "logavg = exp(mean(log(max(L, eps_L))))",
            "g_sig": "g_sig = L_target / max(logavg, eps_L)",
            "diff2": "d_c = w_c * inv_sqrt6 * |p_c(y, x-1) - 2*p_c(y, x) + p_c(y, x+1)| at y[::stride], x[1:-1:stride]",
            "sigma_all": "sigma_all_c = bot25_scale * mean(smallest 25% of d_c)",
            "sigma_nz": "sigma_nz_c = nz_bot50_scale * mean(smallest 50% of d_c > nz_thresh) if count > nz_min_count else eps_L * inv_sqrt6",
            "sigma_hat": "sigma_hat = max_c max(sigma_all_c, sigma_nz_c)",
            "g_noise": "g_noise = sigma_max / max(sigma_hat, 1e-6)",
            "g0": "g0 = max(g_min, min(g_sig, g_noise))",
            "apply_u": "u_c = g0 * w_c * p_c; l = mean_c(u_c)",
            "soft_knee": "s = 1 if l <= knee else (knee + (1 - knee) * (l - knee) / ((l - knee) + (1 - knee))) / l",
            "output": "min(1, s * u_c)  # negatives preserved",
        },
    }


_WB_CACHE: dict[tuple[tuple[float, ...], torch.device, torch.dtype], torch.Tensor] = {}
_IDX_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _as_wb_tensor(
    w: tuple[float, float, float, float] | list[float] | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> torch.Tensor:
    if not isinstance(w, torch.Tensor):
        key_w = tuple(float(x) for x in w)
        if len(key_w) != 4:
            raise ValueError(f"white balance must have 4 elements, got {len(key_w)}")
        cache_key = (key_w, device, dtype)
        cached = _WB_CACHE.get(cache_key)
        if cached is None:
            cached = torch.tensor(key_w, device=device, dtype=dtype).view(1, 4, 1, 1)
            _WB_CACHE[cache_key] = cached
        return cached.expand(batch_size, 4, 1, 1)
    wb = w.to(device=device, dtype=dtype)
    if wb.ndim == 1 and wb.shape[0] == 4:
        return wb.view(1, 4, 1, 1).expand(batch_size, 4, 1, 1)
    if wb.ndim == 2 and wb.shape == (batch_size, 4):
        return wb.view(batch_size, 4, 1, 1)
    raise ValueError(f"white balance must have shape (4,) or ({batch_size}, 4), got {tuple(wb.shape)}")


def _as_gain_tensor(
    g0: float | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
) -> torch.Tensor:
    gain = torch.as_tensor(g0, device=device, dtype=dtype)
    if gain.ndim == 0:
        return gain.view(1, 1, 1, 1).expand(batch_size, 1, 1, 1)
    if gain.ndim == 1 and gain.shape[0] == batch_size:
        return gain.view(batch_size, 1, 1, 1)
    raise ValueError(f"gain g0 must be scalar or shape ({batch_size},), got {tuple(gain.shape)}")


def pack_bayer_dn(bayer_dn: torch.Tensor) -> torch.Tensor:
    """Pack RGGB Bayer DN [H, W] or [N, H, W] into 4-channel [4, H/2, W/2] or [N, 4, H/2, W/2]."""
    squeeze = bayer_dn.ndim == 2
    x = bayer_dn.unsqueeze(0) if squeeze else bayer_dn
    if x.ndim != 3:
        raise ValueError(f"expected 2D or 3D Bayer DN tensor, got {tuple(bayer_dn.shape)}")
    packed = torch.stack(
        (
            x[:, 0::2, 0::2],
            x[:, 0::2, 1::2],
            x[:, 1::2, 0::2],
            x[:, 1::2, 1::2],
        ),
        dim=1,
    )
    return packed[0] if squeeze else packed


def normalize_packed(
    dn_packed: torch.Tensor,
    *,
    black_level: float = BLACK_LEVEL,
    white_level: float = WHITE_LEVEL,
) -> torch.Tensor:
    """Normalize packed DN by black and white levels while preserving negatives."""
    return (dn_packed - float(black_level)) / float(white_level - black_level)


@torch.no_grad()
def estimate_gain(
    p: torch.Tensor,
    w: tuple[float, float, float, float] | list[float] | torch.Tensor = CANON_WB_G_NORM,
    *,
    constants: dict[str, Any] = CONTRACT_V1,
) -> dict[str, torch.Tensor]:
    """Estimate causal per-frame gain g0 and diagnostics on normalized packed frames."""
    squeeze = p.ndim == 3
    p_b = p.unsqueeze(0) if squeeze else p
    if p_b.ndim != 4 or p_b.shape[1] != 4:
        raise ValueError(f"expected shape (4, H, W) or (N, 4, H, W), got {tuple(p.shape)}")
    n, _, h, width = p_b.shape
    if width < 3 or h < 1:
        raise ValueError(f"packed spatial dimensions must be at least 1x3, got {h}x{width}")

    stride = int(constants["stride"])
    eps_l = float(constants["eps_L"])
    l_target = float(constants["L_target"])
    inv_sqrt6 = float(constants["inv_sqrt6"])
    bot25_scale = float(constants["bot25_scale"])
    nz_bot50_scale = float(constants["nz_bot50_scale"])
    nz_min_count = int(constants["nz_min_count"])
    nz_thresh = float(constants["nz_thresh"])
    sigma_max = float(constants["sigma_max"])
    g_min = float(constants["g_min"])

    wb = _as_wb_tensor(w, p_b.device, p_b.dtype, n)
    p_sampled = p_b[:, :, ::stride, ::stride]
    lum = (p_sampled * wb).mean(dim=1)
    logavg = torch.exp(torch.log(lum.clamp_min(eps_l)).mean(dim=(-2, -1)))
    g_sig = l_target / logavg.clamp_min(eps_l)

    p_rows = p_b[:, :, ::stride, :]
    diff2 = (p_rows[:, :, :, :-2] - 2.0 * p_rows[:, :, :, 1:-1] + p_rows[:, :, :, 2:]).abs()
    d_c = (diff2[:, :, :, ::stride] * (wb * inv_sqrt6)).reshape(n, 4, -1)
    m = d_c.shape[-1]
    d_sorted, _ = torch.sort(d_c, dim=-1)

    k_all = max(1, m // 4)
    sigma_all = bot25_scale * d_sorted[..., :k_all].mean(dim=-1)

    nz_count = (d_c > nz_thresh).sum(dim=-1)
    n_zero = (m - nz_count).unsqueeze(-1)
    k_nz = (nz_count // 2).clamp_min(1).unsqueeze(-1)
    idx_key = (m, d_c.device)
    idx = _IDX_CACHE.get(idx_key)
    if idx is None:
        idx = torch.arange(m, device=d_c.device).view(1, 1, m)
        _IDX_CACHE[idx_key] = idx
    sel = (idx >= n_zero) & (idx < n_zero + k_nz)
    mean_nz = (d_sorted * sel.to(d_sorted.dtype)).sum(dim=-1) / k_nz.squeeze(-1).to(d_sorted.dtype)
    fallback = eps_l * inv_sqrt6
    sigma_nz = torch.where(
        nz_count > nz_min_count,
        nz_bot50_scale * mean_nz,
        fallback,
    )

    sigma_hat = torch.maximum(sigma_all, sigma_nz).max(dim=-1).values
    g_noise = sigma_max / sigma_hat.clamp_min(1e-6)
    g0 = torch.clamp(torch.minimum(g_sig, g_noise), min=g_min)

    result = {
        "g0": g0,
        "g_sig": g_sig,
        "g_noise": g_noise,
        "logavg": logavg,
        "sigma_hat": sigma_hat,
        "sigma_all": sigma_all,
        "sigma_nz": sigma_nz,
    }
    if squeeze:
        return {k: v[0] for k, v in result.items()}
    return result


@torch.no_grad()
def apply_contract(
    p: torch.Tensor,
    w: tuple[float, float, float, float] | list[float] | torch.Tensor = CANON_WB_G_NORM,
    g0: float | torch.Tensor = 1.0,
    *,
    constants: dict[str, Any] = CONTRACT_V1,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply gain, white balance, and luminance-coupled soft knee; preserve negatives."""
    squeeze = p.ndim == 3
    p_b = p.unsqueeze(0) if squeeze else p
    if p_b.ndim != 4 or p_b.shape[1] != 4:
        raise ValueError(f"expected shape (4, H, W) or (N, 4, H, W), got {tuple(p.shape)}")
    n = p_b.shape[0]
    knee = float(constants["knee"])
    headroom = 1.0 - knee

    wb = _as_wb_tensor(w, p_b.device, p_b.dtype, n)
    gain = _as_gain_tensor(g0, p_b.device, p_b.dtype, n)
    u = p_b * (gain * wb)
    lum = u.mean(dim=1, keepdim=True)
    lum_clamped = lum.clamp_min(knee)
    excess = lum_clamped - knee
    scale = (knee + headroom * excess / (excess + headroom)) / lum_clamped
    out = (scale * u).clamp_max(1.0)
    result = out[0] if squeeze else out
    if not return_stats:
        return result
    knee_mask = lum[:, 0] > knee
    stats = {
        "knee_active_pixels": knee_mask.sum(),
        "knee_total_pixels": torch.tensor(knee_mask.numel(), device=p_b.device, dtype=torch.int64),
        "knee_active_fraction": knee_mask.float().mean(),
    }
    return result, stats


@torch.no_grad()
def contract_from_bayer(
    bayer_dn: torch.Tensor,
    ref_bayer_dn: torch.Tensor | None = None,
    *,
    black_level: float = BLACK_LEVEL,
    white_level: float = WHITE_LEVEL,
    white_balance: tuple[float, float, float, float] | list[float] | torch.Tensor = CANON_WB_G_NORM,
    constants: dict[str, Any] = CONTRACT_V1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Pack Bayer DN [H, W] or [N, H, W], estimate g0 on ref (or self), and apply contract."""
    packed_dn = pack_bayer_dn(bayer_dn)
    p = normalize_packed(packed_dn, black_level=black_level, white_level=white_level)
    if ref_bayer_dn is None:
        p_ref = p
    else:
        p_ref = normalize_packed(pack_bayer_dn(ref_bayer_dn), black_level=black_level, white_level=white_level)
    gain_info = estimate_gain(p_ref, white_balance, constants=constants)
    g0 = gain_info["g0"]
    if p.ndim == 4 and g0.ndim == 0:
        g0 = g0.expand(p.shape[0])
    elif p.ndim == 4 and g0.shape[0] == 1 and p.shape[0] > 1:
        g0 = g0.expand(p.shape[0])
    out = apply_contract(p, white_balance, g0, constants=constants)
    return out, gain_info


def estimate_gain_numpy(
    p: np.ndarray,
    w: tuple[float, float, float, float] | np.ndarray = CANON_WB_G_NORM,
    *,
    constants: dict[str, Any] = CONTRACT_V1,
) -> dict[str, np.ndarray]:
    """NumPy reference implementation of estimate_gain."""
    p_arr = np.asarray(p, dtype=np.float32)
    squeeze = p_arr.ndim == 3
    p_b = p_arr[None] if squeeze else p_arr
    if p_b.ndim != 4 or p_b.shape[1] != 4:
        raise ValueError(f"expected shape (4, H, W) or (N, 4, H, W), got {p_arr.shape}")
    n, _, h, width = p_b.shape
    if width < 3 or h < 1:
        raise ValueError(f"packed spatial dimensions must be at least 1x3, got {h}x{width}")

    stride = int(constants["stride"])
    eps_l = np.float32(constants["eps_L"])
    l_target = np.float32(constants["L_target"])
    inv_sqrt6 = np.float32(constants["inv_sqrt6"])
    bot25_scale = np.float32(constants["bot25_scale"])
    nz_bot50_scale = np.float32(constants["nz_bot50_scale"])
    nz_min_count = int(constants["nz_min_count"])
    nz_thresh = np.float32(constants["nz_thresh"])
    sigma_max = np.float32(constants["sigma_max"])
    g_min = np.float32(constants["g_min"])

    wb = np.asarray(w, dtype=np.float32)
    if wb.ndim == 1:
        wb = wb[None, :, None, None]
    else:
        wb = wb[:, :, None, None]

    lum = (p_b[:, :, ::stride, ::stride] * wb).mean(axis=1)
    logavg = np.exp(np.log(np.maximum(lum, eps_l)).mean(axis=(-2, -1)))
    g_sig = l_target / np.maximum(logavg, eps_l)

    p_rows = p_b[:, :, ::stride, :]
    diff2 = np.abs(p_rows[:, :, :, :-2] - np.float32(2.0) * p_rows[:, :, :, 1:-1] + p_rows[:, :, :, 2:])
    d_c = (diff2[:, :, :, ::stride] * (wb * inv_sqrt6)).reshape(n, 4, -1)
    m = d_c.shape[-1]
    k_all = max(1, m // 4)

    sigma_all = np.empty((n, 4), dtype=np.float32)
    sigma_nz = np.empty((n, 4), dtype=np.float32)
    fallback = np.float32(eps_l * inv_sqrt6)
    for i in range(n):
        for c in range(4):
            vals = d_c[i, c]
            sorted_vals = np.sort(vals)
            sigma_all[i, c] = bot25_scale * sorted_vals[:k_all].mean()
            pos = sorted_vals[sorted_vals > nz_thresh]
            if len(pos) > nz_min_count:
                k_nz = max(1, len(pos) // 2)
                sigma_nz[i, c] = nz_bot50_scale * pos[:k_nz].mean()
            else:
                sigma_nz[i, c] = fallback

    sigma_hat = np.maximum(sigma_all, sigma_nz).max(axis=-1)
    g_noise = sigma_max / np.maximum(sigma_hat, np.float32(1e-6))
    g0 = np.maximum(g_min, np.minimum(g_sig, g_noise))

    result = {
        "g0": g0,
        "g_sig": g_sig,
        "g_noise": g_noise,
        "logavg": logavg,
        "sigma_hat": sigma_hat,
        "sigma_all": sigma_all,
        "sigma_nz": sigma_nz,
    }
    if squeeze:
        return {k: v[0] for k, v in result.items()}
    return result


def apply_contract_numpy(
    p: np.ndarray,
    w: tuple[float, float, float, float] | np.ndarray = CANON_WB_G_NORM,
    g0: float | np.ndarray = 1.0,
    *,
    constants: dict[str, Any] = CONTRACT_V1,
    return_intermediates: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """NumPy reference implementation of apply_contract."""
    p_arr = np.asarray(p, dtype=np.float32)
    squeeze = p_arr.ndim == 3
    p_b = p_arr[None] if squeeze else p_arr
    if p_b.ndim != 4 or p_b.shape[1] != 4:
        raise ValueError(f"expected shape (4, H, W) or (N, 4, H, W), got {p_arr.shape}")
    n = p_b.shape[0]
    knee = np.float32(constants["knee"])
    headroom = np.float32(1.0) - knee

    wb = np.asarray(w, dtype=np.float32)
    wb = wb[None, :, None, None] if wb.ndim == 1 else wb[:, :, None, None]
    gain = np.asarray(g0, dtype=np.float32)
    gain = gain.reshape(1, 1, 1, 1) if gain.ndim == 0 else gain.reshape(n, 1, 1, 1)

    u = gain * wb * p_b
    lum = u.mean(axis=1, keepdims=True)
    excess = np.maximum(lum - knee, np.float32(0.0))
    compressed = knee + headroom * excess / (excess + headroom)
    scale = np.where(lum <= knee, np.float32(1.0), compressed / np.maximum(lum, knee))
    out = np.minimum(np.float32(1.0), scale * u)
    if squeeze:
        out, u, lum, scale = out[0], u[0], lum[0], scale[0]
    if not return_intermediates:
        return out
    return out, {"u": u, "l": lum, "s": scale}
