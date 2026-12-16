# RawFeat V7 weights

**Use step 80,000 for deployment.** The trainer selected this checkpoint in phase C by the highest noisy H-AUC@5 on the fixed 256-image COCO-sym validation set. MID was evaluated after training and had no role in selection.

| Checkpoint | Training validation | Training state | Fused PyTorch | Dynamic ONNX |
|---|---:|---|---|---|
| **80k · training best** | **75.27%** | [PT](checkpoint_step_080000.pt) | [PT](deployment_step_080000.pt) | [ONNX](deployment_step_080000.onnx) |
| 100k · final | 74.87% | [PT](checkpoint_step_100000.pt) | [PT](deployment_step_100000.pt) | [ONNX](deployment_step_100000.onnx) |

Use the same [Contract V1](contract_v1.json) preprocessing as V6. Both exports contain 632,161 parameters, 11 fused RepVGG blocks, SiLU and dual Stage 2 skips. ONNX uses opset 17 with dynamic dimensions. The [manifest](manifest.json) records SHA-256 hashes, export checks and evaluation settings.

## Training

The [V7 config](../../configs/v7.yaml) reproduces the training settings with a new output directory. The original run used `outputs/v6_muon_100k`. Training used seed 42, 100,000 updates, 16 pairs per batch, strict FP32 and the V6 learning rate schedule.

[Moonlight Muon](https://github.com/MoonshotAI/Moonlight/blob/master/examples/toy_train.py) updates 24 hidden convolution weights. Each update is flattened by output channel and uses Nesterov momentum 0.95, five FP32 Newton–Schulz iterations and RMS scaling by `0.2 × sqrt(max(rows, columns))`. AdamW updates the input block, final projections, biases and BatchNorm parameters. Both optimizers skip frozen parameters.

## MID evaluation

The evaluation used 16 full-resolution scenes, 48 exposure pairs per scene, `hdr_slam_auto`, a 2,000-point cap and a mutual ratio threshold of 0.9.

| Step | Split | Pairs | N@5° | N@10° | N@20° | N@30° |
|---|---|---:|---:|---:|---:|---:|
| 80k | Indoor | 384 | 43.49% | 52.86% | 55.99% | 57.81% |
| 80k | Outdoor | 384 | 61.46% | 73.44% | 80.99% | 81.77% |
| **80k** | **All** | **768** | **52.47%** | **63.15%** | **68.49%** | **69.79%** |
| 100k | Indoor | 384 | 44.27% | 53.13% | 55.73% | 58.07% |
| 100k | Outdoor | 384 | 60.68% | 71.35% | 79.43% | 82.55% |
| 100k | All | 768 | 52.47% | 62.24% | 67.58% | 70.31% |

The training validation scores above cover the fixed subset only. Full synthetic benchmark results are available for [V6](../v6/README.md).
