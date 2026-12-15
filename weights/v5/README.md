# RawFeat v5 weights

Fifth trained version (**v5**), from the completed 100,000-update strict-FP32 full-batch run (`outputs/v5_100k`, config [`configs/v5.yaml`](../../configs/v5.yaml), `8h 16m 17s` wall-clock) on Brooks Unprocessing (`Canon EOS 5D Mark IV`) + ELD physical noise + HDR glare + wide-gamut WB randomization.

Compared with v4 (`batch_pairs=4, accumulation=4`), v5 keeps the exact same fused deployment architecture (`632,161` params, `45` ONNX nodes, zero latency overhead) and upgrades training dynamics to **true full-batch strict-FP32 updates (`batch_pairs=16, accumulation=1`, 32 images per BatchNorm forward pass)** in the refactored accelerated pipeline. Larger single-pass batches yield cleaner BatchNorm statistics across mixed noise ratios, HDR glares, and wide-gamut WB draws, delivering:

- **12/12 wins vs v4-100k** across all `4 synthetic benchmarks × 3 evaluation protocols` for both `step_085000` and `step_100000`.
- **Strong extreme-dark tail gains** (`100×` ratio: `+2.25` to `+2.94 pp` on `COCO-V4N-sym` and `COCO-V4N-HDR`, statistically significant).
- **Significant real-data dark-field gains on 16-scene MID (`hdr_slam_auto`, 768 pairs)**: `All N@5°` jumps from `49.22%` (v4) to **`52.08%`** (`+2.86 pp`, `95% CI [+0.39, +5.34]`) for `step_085000` and `51.43%` (`+2.21 pp`, Indoor `+4.43 pp` `95% CI [+1.56, +7.29]`) for `step_100000`.

## Recommended deployment weights

- **Primary preferred deployment (`step_085000`, `best.pt`)**: **[deployment_step_085000.onnx](deployment_step_085000.onnx)** and **[deployment_step_085000.pt](deployment_step_085000.pt)** (exported from **[checkpoint_step_085000.pt](checkpoint_step_085000.pt)**). Selected because it is the online validation peak (`0.746645`), beats `v4-100k` **12/12** and `v5-100k` **9/12** across the 4-benchmark × 3-protocol matrix, and achieves the highest real-data MID `All N@5°` (`52.08%`, `+2.86 pp` over v4), `Outdoor N@5°` (`60.68%`), `All N@20°` (`66.80%`), and `All N@30°` (`69.53%`).
- **Final 100k checkpoint (`step_100000`)**: **[deployment_step_100000.onnx](deployment_step_100000.onnx)** and **[deployment_step_100000.pt](deployment_step_100000.pt)** (exported from **[checkpoint_step_100000.pt](checkpoint_step_100000.pt)**) are packaged alongside; `step_100000` also beats `v4-100k` **12/12** and achieves the highest real-data MID `Indoor N@5°` (`44.27%`, `+4.43 pp` over v4) and `All N@10°` (`61.33%`).

## 4-Benchmark × 3-Protocol Acceptance Scores (`Contract V1`, `cv2.USAC_MAGSAC`, Strict FP32)

### Primary deployment protocol `deploy` (`threshold=0.0005, max_points=1024, lowe_ratio=0.9`)

| Checkpoint | COCO-sym Noisy@5 (Clean) | COCO-HDR Noisy@5 (Clean) | COCO-HighWB Noisy@5 (Clean) | HPatches All M@5 (Clean) | HPatches Viewpoint (Clean) | HPatches Illum (Clean) |
|---|---:|---:|---:|---:|---:|---:|
| **[deployment_step_085000.pt](deployment_step_085000.pt)** (`V5-best`, **Preferred**) | **74.66%** (**89.72%**) | **67.48%** (88.10%) | 72.54% (**89.65%**) | **65.16%** (72.90%) | 60.51% (66.41%) | **69.96%** (**79.63%**) |
| [deployment_step_100000.pt](deployment_step_100000.pt) (`V5-100k`, Final) | 74.50% (89.45%) | 67.26% (87.71%) | **72.62%** (89.48%) | 65.12% (**73.05%**) | **60.78%** (**66.79%**) | 69.61% (79.53%) |
| *Baseline: V4-100k (`weights/v4/deployment_step_100000.pt`)* | *73.79% (89.23%)* | *66.67% (**88.46%**)* | *72.43% (89.27%)* | *64.53% (72.23%)* | *59.65% (65.52%)* | *69.58% (79.19%)* |
| **Δ `V5-best − V4-100k` (pp) [95% CI]** | **+0.87** `[+0.13, +1.64]` | **+0.81** `[-0.02, +1.65]` | **+0.11** `[-0.68, +0.87]` | **+0.63** `[+0.15, +1.11]` | **+0.86** `[+0.14, +1.61]` | **+0.38** `[-0.26, +1.03]` |
| Δ `V5-100k − V4-100k` (pp) [95% CI] | +0.71 `[-0.05, +1.49]` | +0.59 `[-0.24, +1.44]` | +0.20 `[-0.58, +0.94]` | +0.59 `[+0.10, +1.09]` | +1.13 `[+0.37, +1.89]` | +0.03 `[-0.59, +0.67]` |

### Cross-protocol consistency (`V5-best` / `V5-100k` vs `V4-100k`, 5-Ratio Noisy Mean)

| Protocol | Model | COCO-sym @5 | COCO-HDR @5 | COCO-HighWB @5 | HPatches All M@5 |
|---|---|---:|---:|---:|---:|
| `deploy` (`0.0005`, `ratio=0.9`) | **`V5-best` (85k)** | **74.66%** (+0.87 pp) | **67.48%** (+0.81 pp) | 72.54% (+0.11 pp) | **65.16%** (+0.63 pp) |
| `deploy` (`0.0005`, `ratio=0.9`) | `V5-100k` | 74.50% (+0.71 pp) | 67.26% (+0.59 pp) | **72.62%** (+0.20 pp) | 65.12% (+0.59 pp) |
| `top1024` (`-inf`, `ratio=None`) | **`V5-best` (85k)** | **74.16%** (+1.04 pp) | **67.34%** (+1.03 pp) | 72.24% (+0.96 pp) | 65.69% (+0.63 pp) |
| `top1024` (`-inf`, `ratio=None`) | `V5-100k` | 73.95% (+0.83 pp) | 66.92% (+0.60 pp) | **72.26%** (+0.97 pp) | **65.70%** (+0.64 pp) |
| `default` (`0.005`, `ratio=None`) | **`V5-best` (85k)** | **73.54%** (+1.04 pp) | **65.62%** (+0.76 pp) | **71.09%** (+0.44 pp) | **65.52%** (+0.73 pp) |
| `default` (`0.005`, `ratio=None`) | `V5-100k` | 73.17% (+0.67 pp) | 65.43% (+0.56 pp) | 70.92% (+0.28 pp) | 65.49% (+0.70 pp) |

## Real-Data 16-Scene Dark-Field MID Evaluation (Strict FP32, `hdr_slam_auto`)

| Model | Split | $N_{5^\circ}$ | $N_{10^\circ}$ | $N_{20^\circ}$ | $N_{30^\circ}$ | Mean Matches | Mean Inliers | Ref $N_{5^\circ}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`V5-best` (85k, Preferred)** | Indoor (384) | 43.49% (+3.65 pp) | 50.26% | 55.47% | 58.07% | 274.2 | 105.8 | 87.50% |
| **`V5-best` (85k, Preferred)** | Outdoor (384) | **60.68%** (+2.08 pp) | 70.57% | **78.12%** | **80.99%** | **284.0** | 100.4 | 100.00% |
| **`V5-best` (85k, Preferred)** | **All (768)** | **52.08%** (**+2.86 pp**) | 60.42% | **66.80%** | **69.53%** | **279.1** | **103.1** | 93.75% |
| `V5-100k` (Final) | Indoor (384) | **44.27%** (**+4.43 pp**) | **51.56%** | 55.21% | 57.81% | 274.0 | 104.5 | 87.50% |
| `V5-100k` (Final) | Outdoor (384) | 58.59% (+0.00 pp) | 71.09% | 77.34% | 79.95% | 281.2 | 100.6 | 100.00% |
| `V5-100k` (Final) | **All (768)** | 51.43% (+2.21 pp) | **61.33%** | 66.28% | 68.88% | 277.6 | 102.5 | 93.75% |
| *Baseline: V4-100k* | Indoor (384) | *39.84%* | *50.52%* | *54.69%* | *56.25%* | *266.4* | *100.8* | *100.00%* |
| *Baseline: V4-100k* | Outdoor (384) | *58.59%* | *71.88%* | *75.78%* | *79.95%* | *283.4* | *100.6* | *100.00%* |
| *Baseline: V4-100k* | **All (768)** | *49.22%* | *61.20%* | *65.23%* | *68.10%* | *274.9* | *100.7* | *100.00%* |

## Deployment Exports & Strict-FP32 Latency (`RTX 5090`, TF32=False)

| Artifact | Role | Format | Params | Parity vs Training / ORT (`1104×1600`) | Blackfly `1104×1600` Latency |
|---|---|---|---:|---|---:|
| **[deployment_step_085000.pt](deployment_step_085000.pt)** | **Preferred PyTorch** | `rawfeat.deployment.v1` | 632,161 | `logits ≤ 1.24e-5`, `desc ≤ 1.16e-6` | **2.064 ms** median (`0.876 ms` @ `480×640`) |
| **[deployment_step_085000.onnx](deployment_step_085000.onnx)** | **Preferred ONNX** | `rawfeat.onnx.v1` (opset 17) | 632,161 | ORT `logits ≤ 1.00e-5`, `desc ≤ 9.28e-7` | Dynamic `(N, 4, H/2, W/2)`, 45 nodes, `2.54 MB` |
| [deployment_step_100000.pt](deployment_step_100000.pt) | Final 100k PyTorch | `rawfeat.deployment.v1` | 632,161 | `logits ≤ 1.24e-5`, `desc ≤ 1.25e-6` | **2.068 ms** median (`0.882 ms` @ `480×640`) |
| [deployment_step_100000.onnx](deployment_step_100000.onnx) | Final 100k ONNX | `rawfeat.onnx.v1` (opset 17) | 632,161 | ORT `logits ≤ 9.54e-6`, `desc ≤ 9.09e-7` | Dynamic `(N, 4, H/2, W/2)`, 45 nodes, `2.54 MB` |
| [contract_v1.json](contract_v1.json) | Input contract spec | `rawfeat.contract.v1` | — | — | Exact single-image Contract V1 spec (`knee=0.35`) |

Reference V4-100k latency under identical conditions: `2.067 ms` median (`1104×1600`), `0.864 ms` (`480×640`) — zero overhead.
[manifest.json](manifest.json) records complete SHA256 checksums, byte sizes, parameter counts, benchmark & MID tables, paired bootstrap CIs, and parity/latency measurements.

## Loading Examples

```python
import torch
from rawfeat.contract import contract_from_bayer
from rawfeat.features import extract_features
from rawfeat.metrics import mutual_nearest
from rawfeat.model import configure_fp32, load_model

configure_fp32()  # strict FP32 (TF32 disabled)
model = load_model("weights/v5/deployment_step_085000.pt", device="cuda")

# bayer_dn: raw RGGB Bayer DN tensor [N, H, W], float32 (H, W multiples of 16)
packed_v1, gain_info = contract_from_bayer(bayer_dn.to("cuda"))
with torch.no_grad():
    out = model(packed_v1)  # {"logits": [N, 65, H/8, W/8], "descriptors": [N, 128, H/8, W/8]}

feats = extract_features(out["logits"], out["descriptors"], threshold=0.0005, max_points=1024, subpixel="none")
matches = mutual_nearest(feats[0]["descriptors"].cpu().numpy(), feats[1]["descriptors"].cpu().numpy(), lowe_ratio=0.9)
```
