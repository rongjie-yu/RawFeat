# RawFeat V5

**RawFeat** is a lightweight RepVGG-based local feature extractor operating directly on **single-frame 4-channel packed Bayer RAW** images (`[N, 4, H/2, W/2]`) without an external ISP. It predicts SuperPoint-compatible 65-channel detector logits and 128-D L2-normalized descriptors at `1/8` full-Bayer resolution (`1/4` packed resolution).

![RawFeat Architecture](docs/figures/rawfeat_architecture.png)

## Highlights (V5)

- **Multi-Scale RepVGG Architecture**: 11 RepVGG blocks + dual Stage 2 (`1/4` res) `pixel_unshuffle` skip projections (`detector_skip`, `descriptor_skip`) that fuse cleanly into `632,161` FP32 deployment parameters (`45` ONNX nodes, `2.54 MB`, 0 residual BN, 0 gray head, `2.06 ms` @ Blackfly `1104×1600`).
- **Full-Batch Strict-FP32 Training (`16×1`)**: Keeps the exact V4 architecture, physical Raw synthesis (Brooks Unprocessing, black-level-fixed `CanonELD`, Moffat HDR glare, soft-knee `0.35`, online WB randomization, `v3b` homographies), and losses, upgrading training to full-batch strict FP32 (`batch_pairs=16, accumulation=1`, 32 views per BN pass) with multi-process DataLoader, batched `matching_loss`/`CanonELD`, and C++ correspondence sampling (`8h 16m` for 100k steps, `67 MB` total disk footprint).
- **Causal Single-Frame Input Contract (`Contract V1`)**: Deterministic log-average luminance gain + 2nd-difference noise ceiling + C1 Reinhard soft knee (`rawfeat/contract.py`, `weights/v5/contract_v1.json`).
- **Zero-Cache GPU Evaluation**: All 4 synthetic benchmarks (`coco-sym`, `coco-hdr`, `coco-highwb`, `hpatches`) run deterministically on-the-fly with **0 GB disk cache**, alongside full-resolution real-camera **MID** CR2 evaluation.

## Verified V5 vs V4 Benchmark Results

Evaluated in strict FP32 (`TF32` disabled) using the preferred release checkpoint `weights/v5/deployment_step_085000.pt` (see [weights/v5/README.md](weights/v5/README.md) for `step_100000`, `top1024`/`default` protocols, and full manifest):

### Real Camera Dark-Field MID (16 scenes / 768 CR2 pairs, `hdr_slam_auto`, strict FP32)

| Split | V4-100k ($N_{5^\circ}$) | V5-85k ($N_{5^\circ}$) | V5-100k ($N_{5^\circ}$) | `V5-85k − V4` (95% CI) |
|---|---:|---:|---:|---:|
| **Indoor** (8 scenes / 384 pairs) | 39.84% | **43.49%** | **44.27%** | `+3.65 pp [+0.52, +6.77]` |
| **Outdoor** (8 scenes / 384 pairs) | 58.59% | **60.68%** | 58.59% | `+2.08 pp [-1.82, +5.99]` |
| **All** (16 scenes / 768 pairs) | 49.22% | **52.08%** | 51.43% | `+2.86 pp [+0.39, +5.34]` |

### Synthetic Benchmarks (`Contract V1` + `deploy`: `threshold=0.0005`, `max_points=1024`, `lowe_ratio=0.9`, `USAC_MAGSAC`)

| Benchmark (5-ratio Noisy H-AUC@5) | V4-100k | V5-85k (Preferred) | V5-100k | `V5-85k − V4` (95% CI) |
|---|---:|---:|---:|---:|
| **COCO-V4N-sym** | 73.79% | **74.66%** | 74.50% | `+0.87 pp [+0.13, +1.64]` |
| **COCO-V4N-HDR** | 66.67% | **67.48%** | 67.26% | `+0.81 pp [-0.02, +1.65]` |
| **COCO-V4N-HighWB** | 72.43% | 72.54% | **72.62%** | `+0.12 pp [-0.68, +0.87]` |
| **HPatches-V4N All** | 64.53% | **65.16%** | 65.12% | `+0.63 pp [+0.15, +1.11]` |

See [weights/v5/README.md](weights/v5/README.md) for V5 release details and [docs/formal_v4_training_and_evaluation_report_20261213.md](docs/formal_v4_training_and_evaluation_report_20261213.md) for the historical V4 ablation report.

## Setup

```bash
conda env create -f environment.yml
conda activate rawfeat
bash scripts/fetch_assets.sh   # SuperPoint teacher + Canon EOS 5D4 ELD calibration
```

## CLI Usage

All workflows are unified under `python -m rawfeat`:

```bash
# 1. Train V5 (100k formal or fast smoke; supports --resume auto)
python -m rawfeat train --config configs/v5.yaml
python -m rawfeat train --config configs/smoke.yaml

# 2. Evaluate on 4 synthetic benchmarks (0 GB disk cache)
python -m rawfeat eval \
  --checkpoint weights/v5/deployment_step_085000.pt \
  --benchmark all \
  --protocol deploy

# 3. Evaluate on real full-resolution MID CR2 scenes
python -m rawfeat eval-mid \
  --checkpoint weights/v5/deployment_step_085000.pt \
  --mid-root /homes/rongjie/datasets/mid \
  --output-dir outputs/mid_eval

# 4. Export fused deployment .pt, dynamic ONNX (opset 17), and contract_v1.json
python -m rawfeat export \
  --checkpoint weights/v5/checkpoint_step_085000.pt \
  --output-dir outputs/deploy_v5 \
  --onnx --check-ort --force

# 5. Rebuild evaluation manifests (already committed under manifests/)
python -m rawfeat manifest --dataset coco --output manifests/coco_val2017_seed2027_sym.json
python -m rawfeat manifest --dataset hpatches --output manifests/hpatches_synthetic_raw_v1.json
```

## Repository Layout

```text
rawfeat/          Core package (model, sensor, noise, contract, data, losses, schedules, train, export, eval_synthetic, eval_mid, cli)
configs/          v5.yaml (100k formal, 16x1), v4.yaml (100k, 4x4), and smoke.yaml (short GPU smoke)
manifests/        Deterministic evaluation manifests (COCO-sym, HPatches)
weights/          Released checkpoints and fused exports (v1–v5; load_model auto-detects s2_skip_mode)
scripts/          fetch_assets.sh and download_mid.py
tests/            6 focused unit & integration test suites
docs/             Architecture figures and V4 evaluation report
```
