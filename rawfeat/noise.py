"""Calibrated Canon ELD shot, Tukey read, row, and quantization noise."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .sensor import BLACK_LEVEL


class CanonELD:
    def __init__(self, calibration: str | Path):
        self.calibration = Path(calibration)
        profile = np.load(self.calibration, allow_pickle=True).item()
        self.k_min = float(profile["Kmin"])
        self.k_max = float(profile["Kmax"])
        self.g_shape = np.asarray(profile["G_shape"], dtype=np.float64)
        self.g_scale = profile["Profile-1"]["G_scale"]
        self.row_scale = profile["Profile-1"]["R_scale"]
        histogram, edges = np.histogram(self.g_shape, bins=10, range=(-0.25, 0.25))
        self.shape_probabilities = histogram / histogram.sum()
        self.shape_edges = edges
        self._log_k_min = math.log(self.k_min)
        self._log_k_max = math.log(self.k_max)
        self._gen_cache: dict[tuple[str, int], tuple[torch.Generator, ...]] = {}

    def _batch_generators(self, device: torch.device) -> tuple[torch.Generator, ...]:
        key = (device.type, -1 if device.index is None else int(device.index))
        gens = self._gen_cache.get(key)
        if gens is None:
            gens = tuple(torch.Generator(device=device) for _ in range(4))
            self._gen_cache[key] = gens
        return gens

    @staticmethod
    def _scale(parameters: dict, log_k: float, rng: np.random.Generator) -> float:
        return math.exp(
            float(parameters["slope"]) * log_k
            + float(parameters["bias"])
            + float(parameters["sigma"]) * rng.standard_normal()
        )

    def apply(
        self,
        clean_bayer_dn: torch.Tensor,
        ratio: float,
        seed: int,
        *,
        black_level: float = BLACK_LEVEL,
        rescale: bool = True,
        white_level: float | None = None,
        clip_saturation: bool = False,
    ) -> torch.Tensor:
        """Apply calibrated physical ELD noise with black-level subtraction and explicit rescale switch."""
        if clean_bayer_dn.ndim != 2 or ratio < 1:
            raise ValueError("ELD expects one full-resolution Bayer frame and ratio >= 1")
        rng = np.random.default_rng(seed)
        # Poisson can consume more than PyTorch CUDA's reserved Philox offset.
        # Separate streams prevent overlap with the other independent ELD terms.
        generator = torch.Generator(device=clean_bayer_dn.device).manual_seed(seed)
        component_seeds = np.random.SeedSequence([seed, 1]).generate_state(3, dtype=np.uint64)
        read_generator, row_generator, quant_generator = [
            torch.Generator(device=clean_bayer_dn.device).manual_seed(int(value))
            for value in component_seeds
        ]
        log_k = rng.uniform(self._log_k_min, self._log_k_max)
        k = math.exp(log_k)
        shape_index = rng.choice(len(self.shape_probabilities), p=self.shape_probabilities)
        tukey_shape = rng.uniform(self.shape_edges[shape_index], self.shape_edges[shape_index + 1])
        g_scale = self._scale(self.g_scale, log_k, rng)
        row_scale = self._scale(self.row_scale, log_k, rng)

        bl = float(black_level)
        low = (clean_bayer_dn - bl) / ratio
        shot = torch.poisson(low.clamp_min(0) / k, generator=generator) * k
        uniform = torch.rand(low.shape, device=low.device, dtype=low.dtype, generator=read_generator).clamp(
            1e-7, 1 - 1e-7
        )
        if abs(tukey_shape) < 1e-5:
            read = torch.log(uniform) - torch.log1p(-uniform)
        else:
            read = (uniform.pow(tukey_shape) - (1 - uniform).pow(tukey_shape)) / tukey_shape
        row = torch.randn((low.shape[0], 1), device=low.device, dtype=low.dtype, generator=row_generator) * row_scale
        quant = torch.rand(low.shape, device=low.device, dtype=low.dtype, generator=quant_generator) - 0.5
        noisy_low = shot + read * g_scale + row + quant

        out = noisy_low * ratio + bl if rescale else noisy_low + bl
        if clip_saturation:
            if white_level is None:
                raise ValueError("clip_saturation=True requires white_level")
            out = out.clamp_max(float(white_level))
        return out

    def apply_batch(
        self,
        clean_bayer_dn: torch.Tensor,
        ratios: list[float] | np.ndarray | torch.Tensor,
        seeds: list[int] | np.ndarray | torch.Tensor,
        *,
        black_level: float = BLACK_LEVEL,
        rescale: bool = True,
        white_level: float | None = None,
        clip_saturation: bool = False,
    ) -> torch.Tensor:
        """Apply calibrated physical ELD noise to a batch [N, H, W] in one GPU pass."""
        if clean_bayer_dn.ndim != 3:
            raise ValueError("apply_batch expects a 3D tensor [N, H, W]")
        n, height, _ = clean_bayer_dn.shape
        ratio_list = [float(r) for r in (ratios.tolist() if isinstance(ratios, torch.Tensor) else ratios)]
        seed_list = [int(s) for s in (seeds.tolist() if isinstance(seeds, torch.Tensor) else seeds)]
        if len(ratio_list) != n or len(seed_list) != n or any(r < 1.0 for r in ratio_list):
            raise ValueError("ELD apply_batch requires N ratios >= 1 and N seeds")

        k_list, tukey_list, g_list, row_list = [], [], [], []
        has_small_shape = False
        n_bins = len(self.shape_probabilities)
        for seed in seed_list:
            rng = np.random.default_rng(seed)
            log_k = rng.uniform(self._log_k_min, self._log_k_max)
            k_list.append(math.exp(log_k))
            shape_index = int(rng.choice(n_bins, p=self.shape_probabilities))
            ts = float(rng.uniform(self.shape_edges[shape_index], self.shape_edges[shape_index + 1]))
            if abs(ts) < 1e-5:
                has_small_shape = True
            tukey_list.append(ts)
            g_list.append(self._scale(self.g_scale, log_k, rng))
            row_list.append(self._scale(self.row_scale, log_k, rng))

        params = torch.tensor(
            [ratio_list, k_list, tukey_list, g_list, row_list],
            dtype=clean_bayer_dn.dtype,
        ).to(device=clean_bayer_dn.device, non_blocking=True)
        ratio_v = params[0].view(n, 1, 1)
        k_v = params[1].view(n, 1, 1)
        tukey_v = params[2].view(n, 1, 1)
        g_v = params[3].view(n, 1, 1)
        row_v = params[4].view(n, 1, 1)

        batch_seeds = np.random.SeedSequence(seed_list).generate_state(4, dtype=np.uint64)
        shot_gen, read_gen, row_gen, quant_gen = self._batch_generators(clean_bayer_dn.device)
        shot_gen.manual_seed(int(batch_seeds[0]))
        read_gen.manual_seed(int(batch_seeds[1]))
        row_gen.manual_seed(int(batch_seeds[2]))
        quant_gen.manual_seed(int(batch_seeds[3]))

        bl = float(black_level)
        low = (clean_bayer_dn - bl) / ratio_v
        shot = torch.poisson(low.clamp_min(0) / k_v, generator=shot_gen) * k_v
        uniform = torch.rand(low.shape, device=low.device, dtype=low.dtype, generator=read_gen).clamp(1e-7, 1 - 1e-7)
        if not has_small_shape:
            read = (uniform.pow(tukey_v) - (1.0 - uniform).pow(tukey_v)) / tukey_v
        else:
            small = tukey_v.abs() < 1e-5
            safe = torch.where(small, torch.ones_like(tukey_v), tukey_v)
            read = torch.where(
                small,
                torch.log(uniform) - torch.log1p(-uniform),
                (uniform.pow(safe) - (1.0 - uniform).pow(safe)) / safe,
            )
        row = torch.randn((n, height, 1), device=low.device, dtype=low.dtype, generator=row_gen) * row_v
        quant = torch.rand(low.shape, device=low.device, dtype=low.dtype, generator=quant_gen) - 0.5
        noisy_low = shot + read * g_v + row + quant

        out = noisy_low * ratio_v + bl if rescale else noisy_low + bl
        if clip_saturation:
            if white_level is None:
                raise ValueError("clip_saturation=True requires white_level")
            out = out.clamp_max(float(white_level))
        return out
