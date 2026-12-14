# RawFeat v4 weights

Fourth trained version (**v4**), from the completed 100,000-update formal run (`outputs/formal_v4_100k`, config [`configs/formal_v4.yaml`](../../configs/formal_v4.yaml)) on Brooks Unprocessing (`Canon EOS 5D Mark IV`) + ELD physical noise. Compared with v3, v4 introduces five coordinated upgrades validated across Steps 4–7:

1. **ELD black-level calibration fix (`eld_black_level_fix=true`)**: removes the systematic DC offset bias in synthetic noisy RAW data so low-light detector/descriptor representations match physical sensor black-level subtraction.
2. **Dual-head Stage 2 skip connections (`s2_skip_mode="dual"`)**: independent `1×1 Conv + BN` skip bridges from Stage 2 (`1/4` resolution) to both the detector and descriptor heads, fused cleanly at deployment (`632,161` params vs v3 `595,105`; `4.210` vs `4.034` GMACs at `480×640`).
3. **HDR glare synthesis with glare-core supervision masking (`hdr_prob=0.30, hdr_glare_cap=2.5, student_soft_knee=0.35`)**: synthesizes physical Moffat highlight glares, masks saturated glare cores (`lum_pre_knee >= 2.5`) out of detector/gray supervision, and trains the student with soft-knee `0.35` matching `Contract V1` (`knee=0.35`).
4. **Wide-gamut white-balance randomization (`wb_random_prob=0.35`, `wb_red_range=[1.10, 2.60]`, `wb_blue_range=[1.10, 4.00]`)**: suppresses over-reliance on the noisy blue channel (`B` channel L2 fraction reduced from `18.67%` in v3 to `16.07%` in v4; energy fraction `12.49% → 9.06%`).
5. **Production inference contract (`Contract V1` + `deploy` selection/matching)**: single-image `Contract V1` (`contract_v1.json`) input normalization paired with `threshold=0.0005`, `max_points=1024`, mutual nearest neighbors, and `Lowe's ratio = 0.9` (`subpixel="none"`).

## Recommended deployment weights

- **Primary preferred deployment (recommended for production & Blackfly HDR / HighWB `HDR-SLAM`)**: **[deployment_step_100000.onnx](deployment_step_100000.onnx)** and **[deployment_step_100000.pt](deployment_step_100000.pt)** (exported from **[checkpoint_step_100000.pt](checkpoint_step_100000.pt)**, `V4_100k_raw_0`). Across all `4 benchmarks × 3 protocols = 12` cells, `V4_100k_raw_0` wins **10/12** and ties **2/12** against `V4_100k_0` (`step100000_bnrecal`), and outperforms `bnrecal` by **`+0.760 pp`** (`95% CI [+0.200, +1.331]`) on `COCO-V4N-HighWB` because the converged `bn_momentum=0.01` EMA statistics avoid the shallow-layer `running_var` inflation (`+10.3%–11.4%`) introduced by unweighted 512-pair recalibration on heavy-tailed `wb_B≤4.0 × ratio≤100 × Moffat` batches.
- **Standard BN-recalibrated reference**: **[deployment_step_100000_bnrecal.onnx](deployment_step_100000_bnrecal.onnx)** and **[deployment_step_100000_bnrecal.pt](deployment_step_100000_bnrecal.pt)** (exported from **[checkpoint_step_100000_bnrecal.pt](checkpoint_step_100000_bnrecal.pt)**, `V4_100k_0`) are archived alongside for direct A/B comparison. The Phase C online validation peak (`checkpoint_step_080000.pt` + `checkpoint_step_080000_bnrecal.pt`) is also preserved.

## 4-Benchmark × 3-Protocol Acceptance Scores (`Contract V1`, `cv2.USAC_MAGSAC`, FP32)

### Primary deployment protocol `deploy` (`threshold=0.0005, max_points=1024, lowe_ratio=0.9`)

| Checkpoint / Baseline | COCO-V4N-sym Noisy@5 (Clean) | COCO-V4N-HDR Noisy@5 (Clean) | COCO-V4N-HighWB Noisy@5 (Clean) | HPatches All M@5 (Clean) | HPatches Viewpoint (Clean) | HPatches Illum (Clean) |
|---|---:|---:|---:|---:|---:|---:|
| **[checkpoint_step_100000.pt](checkpoint_step_100000.pt)** (`V4_100k_raw_0`, **Preferred**) | **73.79%** (**89.23%**) | **66.67%** (**88.46%**) | **72.43%** (**89.27%**) | **64.52%** (72.24%) | **59.65%** (65.53%) | **69.57%** (79.19%) |
| [checkpoint_step_100000_bnrecal.pt](checkpoint_step_100000_bnrecal.pt) (`V4_100k_0`, BN-recal ref) | 73.38% (89.09%) | **66.71%** (88.45%) | 71.67% (89.16%) | 64.38% (**72.51%**) | 59.49% (**66.03%**) | 69.44% (**79.22%**) |
| [checkpoint_step_080000_bnrecal.pt](checkpoint_step_080000_bnrecal.pt) (`V4_best_0`) | 73.66% (88.89%) | 66.32% (88.62%) | 71.56% (88.97%) | 64.44% (72.04%) | 59.34% (65.38%) | 69.72% (78.94%) |
| *Reference: RawFeat v3-100k (`B0_prime`)* | *71.54% (87.25%)* | *62.80% (85.44%)* | *68.74% (87.13%)* | *62.92% (70.59%)* | *57.79% (63.55%)* | *68.22% (77.88%)* |
| **Δ `V4_100k_raw_0 − V3_100k` (pp)** | **+2.25** (+1.98) | **+3.86** (+3.03) | **+3.68** (+2.14) | **+1.61** (+1.65) | **+1.86** (+1.98) | **+1.35** (+1.31) |
| Δ `V4_100k_0 − V3_100k` (pp) | +1.84 (+1.84) | +3.91 (+3.01) | +2.92 (+2.03) | +1.47 (+1.92) | +1.70 (+2.48) | +1.23 (+1.34) |

### Cross-protocol consistency (`V4_100k_raw_0` / `V4_100k_0` vs `V3_100k`, 5-Ratio Noisy Mean)

| Protocol | Model | COCO-sym @5 | COCO-HDR @5 | COCO-HighWB @5 | HPatches All M@5 |
|---|---|---:|---:|---:|---:|
| `deploy` (`0.0005`, `ratio=0.9`) | **`V4_100k_raw_0`** | **73.79%** (+2.25 pp) | **66.67%** (+3.86 pp) | **72.43%** (+3.68 pp) | **64.52%** (+1.61 pp) |
| `deploy` (`0.0005`, `ratio=0.9`) | `V4_100k_0` (bnrecal) | 73.38% (+1.84 pp) | 66.71% (+3.91 pp) | 71.67% (+2.92 pp) | 64.38% (+1.47 pp) |
| `top1024` (`-inf`, `ratio=None`) | **`V4_100k_raw_0`** | **73.10%** (+2.68 pp) | **66.34%** (+4.57 pp) | **71.28%** (+3.84 pp) | **65.05%** (+0.97 pp) |
| `top1024` (`-inf`, `ratio=None`) | `V4_100k_0` (bnrecal) | 73.03% (+2.62 pp) | 65.46% (+3.69 pp) | 70.74% (+3.29 pp) | 64.93% (+0.86 pp) |
| `default` (`0.005`, `ratio=None`) | **`V4_100k_raw_0`** | **72.50%** (+1.09 pp) | **64.86%** (+3.02 pp) | **70.66%** (+2.76 pp) | **64.81%** (+1.22 pp) |
| `default` (`0.005`, `ratio=None`) | `V4_100k_0` (bnrecal) | 72.17% (+0.76 pp) | 64.87% (+3.03 pp) | 70.38% (+2.49 pp) | 64.72% (+1.14 pp) |

## Deployment exports (fused RepVGG + fused dual S2 skips, gray-free)

| Artifact | Role | Format | Params | Parity vs Training / ORT | Notes |
|---|---|---|---:|---|---|
| **[deployment_step_100000.pt](deployment_step_100000.pt)** | **Preferred PyTorch** | `rawfeat.deployment.v1` | 632,161 | `logits ≤ 2.29e-5`, `desc ≤ 2.35e-6` (`deploy_copy ≤ 1.76e-5`) | 11/11 fused RepVGG + 2/2 fused S2 skips, 0 residual BN, 0 gray nodes; `4.210 GMACs` (`480×640`) / `24.210 GMACs` (`1104×1600`) |
| **[deployment_step_100000.onnx](deployment_step_100000.onnx)** | **Preferred ONNX** | `rawfeat.onnx.v1` (opset 17) | 632,161 | ORT `logits ≤ 1.38e-5`, `desc ≤ 2.24e-6` | Dynamic `(batch, H, W)` axes, 45 graph nodes, `2.54 MB` |
| [deployment_step_100000_bnrecal.pt](deployment_step_100000_bnrecal.pt) | Reference BN-recal PyTorch | `rawfeat.deployment.v1` | 632,161 | `logits ≤ 2.19e-5`, `desc ≤ 2.75e-6` (`deploy_copy ≤ 1.53e-5`) | Same fused architecture, exported from 512-pair BN-recalibrated checkpoint |
| [deployment_step_100000_bnrecal.onnx](deployment_step_100000_bnrecal.onnx) | Reference BN-recal ONNX | `rawfeat.onnx.v1` (opset 17) | 632,161 | ORT `logits ≤ 1.34e-5`, `desc ≤ 1.07e-6` | Dynamic `(batch, H, W)` axes, 45 graph nodes, `2.54 MB` |
| [contract_v1.json](contract_v1.json) | Input contract spec | `rawfeat.contract.v1` | — | — | Exact single-image Contract V1 input normalization parameters (`knee=0.35`) |

[manifest.json](manifest.json) records SHA256 checksums, byte sizes, parameter counts, benchmark scores, deployment parity, and strict load/finite verification flags for every file. Full training, diagnostic, BN variance-inflation audit, and paired Bootstrap analysis are in [docs/formal_v4_training_and_evaluation_report_20261213.md](../../docs/formal_v4_training_and_evaluation_report_20261213.md).

## Loading examples

### 1. Load fused deployment PyTorch model (recommended for inference)

```python
import torch
from rawfeat.contract import contract_from_bayer
from rawfeat.export import load_export
from rawfeat.features import extract_features
from rawfeat.metrics import mutual_nearest
from rawfeat.runtime import configure_fp32

configure_fp32()  # strict FP32 (TF32 disabled)
model = load_export("weights/v4/deployment_step_100000.pt", device="cuda")

# bayer_dn: raw RGGB Bayer DN tensor [N, H, W], float32 (H, W multiples of 16)
# For custom cameras, pass black_level, white_level, and G-normalized white_balance=(R/G, 1, 1, B/G).
packed_v1, gain_info = contract_from_bayer(bayer_dn.to("cuda"))
with torch.no_grad():
    out = model(packed_v1)  # {"logits": [N, 65, H/8, W/8], "descriptors": [N, 128, H/8, W/8]}

# Production deploy selection & matching contract:
# threshold=0.0005, max_points=1024, subpixel="none", mutual nearest + lowe_ratio=0.9
feats = extract_features(
    out["logits"],
    out["descriptors"],
    threshold=0.0005,
    max_points=1024,
    subpixel="none",
)
matches = mutual_nearest(
    feats[0]["descriptors"].cpu().numpy(),
    feats[1]["descriptors"].cpu().numpy(),
    lowe_ratio=0.9,
)
```

### 2. Load ONNX model with ONNX Runtime

```python
import onnxruntime as ort

session = ort.InferenceSession("weights/v4/deployment_step_100000.onnx")
# Feed Contract V1 normalized packed 4-channel Bayer array [N, 4, H/2, W/2], float32
logits, descriptors = session.run(None, {"packed": packed_v1.cpu().numpy()})
```

### 3. Load unfused training checkpoint (for inspection or resuming)

> **Important**: V4 uses `s2_skip_mode="dual"`. Pass `s2_skip_mode="dual"` (or read it from `checkpoint["config"]["s2_skip_mode"]`) when instantiating `RawFeatureExtractor`.

```python
import torch
from rawfeat.model import RawFeatureExtractor

checkpoint = torch.load(
    "weights/v4/checkpoint_step_100000.pt",
    map_location="cpu",
    weights_only=False,
)
model = RawFeatureExtractor(
    bn_momentum=float(checkpoint["config"].get("bn_momentum", 0.01)),
    s2_skip_mode=str(checkpoint["config"].get("s2_skip_mode", "dual")),
)
model.load_state_dict(checkpoint["student"], strict=True)
model = model.eval().to("cuda")
```
