# RawFeat v6 weights

Sixth trained version (**v6**), replacing all student `ReLU` activations (11 RepVGG blocks + 1 auxiliary `gray_conv`) with **`SiLU`** (`configs/v6.yaml`, 100k strict-FP32 `16×1` full-batch run, `8h 24m 54s` wall-clock). Parameter count (`632,161`), `s2_skip_mode=dual`, `Contract V1` input spec, and training schedule remain identical to v5.

## Recommended deployment weights

- **Primary preferred deployment (`step_090000`, `best.pt`)**: **[deployment_step_090000.onnx](deployment_step_090000.onnx)** and **[deployment_step_090000.pt](deployment_step_090000.pt)** (from **[checkpoint_step_090000.pt](checkpoint_step_090000.pt)**).
- **Final 100k checkpoint (`step_100000`)**: **[deployment_step_100000.onnx](deployment_step_100000.onnx)** and **[deployment_step_100000.pt](deployment_step_100000.pt)** (from **[checkpoint_step_100000.pt](checkpoint_step_100000.pt)**).

## Real-Data 16-Scene Dark-Field MID Evaluation (Strict FP32, `hdr_slam_auto`, 768 pairs)

| Model | Split | $N_{5^\circ}$ | $N_{10^\circ}$ | $N_{20^\circ}$ | $N_{30^\circ}$ | Mean Matches | Mean Inliers |
|---|---|---:|---:|---:|---:|---:|---:|
| **`V6-best` (`90k`, Preferred)** | Indoor (384) | 43.23% | **52.60%** | 55.21% | 57.29% | 278.0 | **107.9** |
| **`V6-best` (`90k`, Preferred)** | Outdoor (384) | **61.20%** | **74.22%** | **79.43%** | **80.99%** | **288.1** | **102.6** |
| **`V6-best` (`90k`, Preferred)** | **All (768)** | **52.21%** | **63.41%** | **67.32%** | 69.14% | **283.0** | **105.3** |
| `V6-100k` (Final) | All (768) | 50.00% | 61.20% | 66.80% | 68.10% | 281.7 | 104.7 |
| *Baseline: V5-best (`85k`, ReLU)* | Indoor (384) | *43.49%* | *50.26%* | *55.47%* | *58.07%* | *274.2* | *105.8* |
| *Baseline: V5-best (`85k`, ReLU)* | Outdoor (384) | *60.68%* | *70.57%* | *78.12%* | *80.99%* | *284.0* | *100.4* |
| *Baseline: V5-best (`85k`, ReLU)* | **All (768)** | *52.08%* | *60.42%* | *66.80%* | *69.53%* | *279.1* | *103.1* |

- Paired Bootstrap (`V6-best − V5-best`, All 768 pairs): $N_{5^\circ}$ `+0.13 pp [-2.47, +2.60]`, $N_{10^\circ}$ **`+2.99 pp [+0.78, +5.21]`**, $N_{20^\circ}$ `+0.52 pp [-1.69, +2.73]`, $N_{30^\circ}$ `-0.39 pp [-2.47, +1.69]`.

## Synthetic 4-Benchmark Scores (`Contract V1`, `deploy`, H-AUC@5 Noisy / Clean)

| Checkpoint | COCO-sym | COCO-HDR | COCO-HighWB | HPatches All |
|---|---:|---:|---:|---:|
| **`V6-best` (`90k`, Preferred)** | **74.83%** (89.06%) | **68.37%** (88.91%) | **73.42%** (88.99%) | 65.40% (73.24%) |
| `V6-100k` (Final) | 74.71% (88.95%) | 68.24% (88.20%) | 73.10% (89.03%) | **65.56%** (72.96%) |
| *Baseline: V5-best (`85k`, ReLU)* | *74.66% (89.72%)* | *67.48% (88.10%)* | *72.54% (89.65%)* | *65.16% (72.90%)* |
| **Δ `V6-best − V5-best` [95% CI]** | `+0.17 pp [-0.62, +0.94]` | **`+0.90 pp [+0.05, +1.75]`** | **`+0.88 pp [+0.08, +1.69]`** | `+0.24 pp [-0.23, +0.72]` |

## Deployment Exports & Strict-FP32 Latency (Idle RTX 5090, TF32=False)

| Artifact | Format | Params | ONNX Nodes | Blackfly `1104×1600` | `480×640` |
|---|---|---:|---:|---:|---:|
| **[deployment_step_090000.pt](deployment_step_090000.pt)** / **[.onnx](deployment_step_090000.onnx)** | `rawfeat.deployment.v1` / opset 17 | 632,161 | 56 | **2.463 ms** (V5: `2.283 ms`) | **1.216 ms** (V5: `0.939 ms`) |
| [deployment_step_100000.pt](deployment_step_100000.pt) / [.onnx](deployment_step_100000.onnx) | `rawfeat.deployment.v1` / opset 17 | 632,161 | 56 | 2.463 ms | 1.216 ms |

Full SHA256 checksums, parity tolerances, cross-protocol scores, and paired CIs are recorded in [manifest.json](manifest.json). `load_model()` automatically detects `activation="silu"` from checkpoint config/metadata while keeping v1–v5 checkpoints defaulting to `relu`.
