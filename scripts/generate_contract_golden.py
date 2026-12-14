"""Generate Contract V1 golden test vectors for deployment C++/CUDA alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rawfeat.contract import (
    CANON_WB_G_NORM,
    CONTRACT_V1,
    apply_contract,
    apply_contract_numpy,
    contract_v1_json_spec,
    estimate_gain,
    estimate_gain_numpy,
    normalize_packed,
)
from rawfeat.sensor import BLACK_LEVEL, WHITE_LEVEL


GOLDEN_SEED = 20261211
HEIGHT = 240
WIDTH = 320


def build_golden_cases(seed: int = GOLDEN_SEED) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    b, w = np.float32(BLACK_LEVEL), np.float32(WHITE_LEVEL)
    canon_wb = np.asarray(CANON_WB_G_NORM, dtype=np.float32)

    def make_scene(base_low: float, base_high: float, noise_std: float) -> np.ndarray:
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32),
            np.linspace(0.0, 1.0, WIDTH, dtype=np.float32),
            indexing="ij",
        )
        pattern = 0.5 + 0.5 * np.sin(6.0 * xx) * np.cos(4.0 * yy)
        signal = base_low + (base_high - base_low) * pattern
        ch_scale = np.array([0.85, 1.0, 1.0, 0.9], dtype=np.float32)[:, None, None]
        clean = b + signal[None, :, :] * ch_scale
        noise = rng.normal(0.0, noise_std, size=(4, HEIGHT, WIDTH)).astype(np.float32)
        return clean + noise

    hdr = make_scene(40.0, 220.0, 6.0)
    hdr[:, 40:100, 60:140] = b + 12000.0
    hdr[:, 130:190, 180:260] = b + 20000.0

    cases = {
        "bright": {
            "dn_packed": make_scene(1500.0, 11000.0, 4.0),
            "wb": canon_wb,
            "black_level": b,
            "white_level": w,
        },
        "dark": {
            "dn_packed": make_scene(30.0, 320.0, 12.0),
            "wb": canon_wb,
            "black_level": b,
            "white_level": w,
        },
        "very_dark": {
            "dn_packed": make_scene(0.0, 25.0, 16.0),
            "wb": canon_wb,
            "black_level": b,
            "white_level": w,
        },
        "high_wb_b": {
            "dn_packed": make_scene(80.0, 900.0, 10.0),
            "wb": np.array([1.6, 1.0, 1.0, 3.2], dtype=np.float32),
            "black_level": b,
            "white_level": w,
        },
        "hdr": {
            "dn_packed": hdr,
            "wb": canon_wb,
            "black_level": b,
            "white_level": w,
        },
        "zeros": {
            "dn_packed": np.full((4, HEIGHT, WIDTH), b, dtype=np.float32),
            "wb": canon_wb,
            "black_level": b,
            "white_level": w,
        },
    }
    return cases


def generate_golden_npz(output_path: Path) -> dict[str, float]:
    cases = build_golden_cases()
    arrays: dict[str, np.ndarray] = {
        "case_names": np.asarray(list(cases.keys())),
    }
    max_diffs: dict[str, float] = {}
    for name, spec in cases.items():
        dn = spec["dn_packed"]
        wb = spec["wb"]
        b = float(spec["black_level"])
        w = float(spec["white_level"])

        p_np = ((dn - np.float32(b)) / np.float32(w - b)).astype(np.float32)
        gain_np = estimate_gain_numpy(p_np, wb, constants=CONTRACT_V1)
        out_np, inter_np = apply_contract_numpy(
            p_np, wb, gain_np["g0"], constants=CONTRACT_V1, return_intermediates=True
        )

        dn_t = torch.from_numpy(dn)
        wb_t = torch.from_numpy(wb)
        p_t = normalize_packed(dn_t, black_level=b, white_level=w)
        gain_t = estimate_gain(p_t, wb_t, constants=CONTRACT_V1)
        out_t = apply_contract(p_t, wb_t, gain_t["g0"], constants=CONTRACT_V1)

        diff = float(np.max(np.abs(out_t.numpy() - out_np)))
        if diff >= 1e-6:
            raise RuntimeError(f"Torch vs NumPy output mismatch on {name}: {diff}")
        for k in ("logavg", "sigma_hat", "sigma_all", "sigma_nz"):
            d = float(np.max(np.abs(gain_t[k].numpy() - gain_np[k])))
            diff = max(diff, d)
            if d >= 1e-6:
                raise RuntimeError(f"Torch vs NumPy {k} mismatch on {name}: {d}")
        for k in ("g0", "g_sig", "g_noise"):
            if not np.allclose(gain_t[k].numpy(), gain_np[k], rtol=1e-6, atol=1e-6):
                raise RuntimeError(f"Torch vs NumPy {k} mismatch on {name}")
        max_diffs[name] = diff

        arrays[f"{name}__dn_packed"] = dn
        arrays[f"{name}__wb"] = wb
        arrays[f"{name}__black_level"] = np.array(b, dtype=np.float32)
        arrays[f"{name}__white_level"] = np.array(w, dtype=np.float32)
        arrays[f"{name}__p"] = p_np
        for key in ("g0", "g_sig", "g_noise", "logavg", "sigma_hat", "sigma_all", "sigma_nz"):
            arrays[f"{name}__{key}"] = np.asarray(gain_np[key], dtype=np.float32)
        for key in ("u", "l", "s"):
            arrays[f"{name}__{key}"] = np.asarray(inter_np[key], dtype=np.float32)
        arrays[f"{name}__contracted"] = out_np

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(output_path)
    return max_diffs


def main() -> None:
    root = Path("outputs/v4_prep/step4")
    diffs = generate_golden_npz(root / "contract_golden.npz")
    spec_path = root / "contract_v1.json"
    spec_path.write_text(json.dumps(contract_v1_json_spec(), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"golden": str((root / "contract_golden.npz").resolve()), "max_torch_numpy_diffs": diffs}, indent=2))


if __name__ == "__main__":
    main()
