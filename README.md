# RawFeat V6

**RawFeat** is a lightweight RepVGG-based local feature extractor operating directly on **single-frame 4-channel packed Bayer RAW** images (`[N, 4, H/2, W/2]`) without an external ISP. It predicts SuperPoint-compatible 65-channel detector logits and 128-D L2-normalized descriptors at `1/8` full-Bayer resolution (`1/4` packed resolution).

![RawFeat Architecture](docs/figures/rawfeat_architecture.png)

## Highlights (V6)

- **Multi-Scale RepVGG + SiLU Architecture**: 11 RepVGG blocks (`SiLU` activation, replacing `ReLU` from V5) + dual Stage 2 (`1/4` res) `pixel_unshuffle` skip projections (`detector_skip`, `descriptor_skip`) that fuse cleanly into `632,161` FP32 deployment parameters (`56` ONNX nodes, `2.54 MB`, 0 residual BN, 0 gray head, `2.46 ms` @ Blackfly `1104×1600` vs V5 `2.28 ms`). Backward-compatible `load_model()` auto-detects `activation` (`relu` for v1–v5, `silu` for v6) and `s2_skip_mode`.
- **Full-Batch Strict-FP32 Training (`16×1`)**: Keeps the exact physical Raw synthesis (Brooks Unprocessing, black-level-fixed `CanonELD`, Moffat HDR glare, soft-knee `0.35`, online WB randomization, `v3b` homographies) and losses, trained for 100k steps in strict FP32 (`batch_pairs=16, accumulation=1`, `8h 25m`, `67 MB` disk footprint).
- **Causal Single-Frame Input Contract (`Contract V1`)**: Deterministic log-average luminance gain + 2nd-difference noise ceiling + C1 Reinhard soft knee (`rawfeat/contract.py`, `weights/v6/contract_v1.json`).
- **Zero-Cache GPU Evaluation**: All 4 synthetic benchmarks (`coco-sym`, `coco-hdr`, `coco-highwb`, `hpatches`) run deterministically on-the-fly with **0 GB disk cache**, alongside full-resolution real-camera **MID** CR2 evaluation.

## Verified V6 vs V5 Benchmark Results

Evaluated in strict FP32 (`TF32` disabled) using the preferred release checkpoint `weights/v6/deployment_step_090000.pt` (see [weights/v6/README.md](weights/v6/README.md) for `step_100000`, `top1024`/`default` protocols, and full manifest):

### Real Camera Dark-Field MID (16 scenes / 768 CR2 pairs, `hdr_slam_auto`, strict FP32)

| Split | V5-85k ($N_{5^\circ}$ / $N_{10^\circ}$) | V6-90k ($N_{5^\circ}$ / $N_{10^\circ}$) | `V6-90k − V5-85k` $N_{10^\circ}$ (95% CI) |
|---|---:|---:|---:|
| **Indoor** (8 scenes / 384 pairs) | **43.49%** / 50.26% | 43.23% / **52.60%** | `+2.34 pp [-0.78, +5.47]` |
| **Outdoor** (8 scenes / 384 pairs) | 60.68% / 70.57% | **61.20%** / **74.22%** | `+3.65 pp [+0.52, +7.03]` |
| **All** (16 scenes / 768 pairs) | 52.08% / 60.42% | **52.21%** / **63.41%** | **`+2.99 pp [+0.78, +5.21]`** |

### Synthetic Benchmarks (`Contract V1` + `deploy`: `threshold=0.0005`, `max_points=1024`, `lowe_ratio=0.9`, `USAC_MAGSAC`)

| Benchmark (5-ratio Noisy H-AUC@5) | V5-85k | V6-90k (Preferred) | V6-100k | `V6-90k − V5-85k` (95% CI) |
|---|---:|---:|---:|---:|
| **COCO-V4N-sym** | 74.66% | **74.83%** | 74.71% | `+0.17 pp [-0.62, +0.94]` |
| **COCO-V4N-HDR** | 67.48% | **68.37%** | 68.24% | **`+0.90 pp [+0.05, +1.75]`** |
| **COCO-V4N-HighWB** | 72.54% | **73.42%** | 73.10% | **`+0.88 pp [+0.08, +1.69]`** |
| **HPatches-V4N All** | 65.16% | 65.40% | **65.56%** | `+0.24 pp [-0.23, +0.72]` |

See [weights/v6/README.md](weights/v6/README.md), [weights/v5/README.md](weights/v5/README.md), and [docs/formal_v4_training_and_evaluation_report_20261213.md](docs/formal_v4_training_and_evaluation_report_20261213.md) for release histories and ablations.

## Setup

```bash
conda env create -f environment.yml
conda activate rawfeat
bash scripts/fetch_assets.sh   # SuperPoint teacher + Canon EOS 5D4 ELD calibration
```

## CLI Usage

All workflows are unified under `python -m rawfeat`:

```bash
# 1. Train V6 (100k formal, SiLU + 16x1) or fast smoke; supports --resume auto
python -m rawfeat train --config configs/v6.yaml
python -m rawfeat train --config configs/smoke.yaml

# 2. Evaluate on 4 synthetic benchmarks (0 GB disk cache)
python -m rawfeat eval \
  --checkpoint weights/v6/deployment_step_090000.pt \
  --benchmark all \
  --protocol deploy

# 3. Evaluate on real full-resolution MID CR2 scenes
python -m rawfeat eval-mid \
  --checkpoint weights/v6/deployment_step_090000.pt \
  --mid-root /homes/rongjie/datasets/mid \
  --output-dir outputs/mid_eval

# 4. Export fused deployment .pt, dynamic ONNX (opset 17), and contract_v1.json
python -m rawfeat export \
  --checkpoint weights/v6/checkpoint_step_090000.pt \
  --output outputs/deploy_v6/deployment.pt \
  --force

# 5. Rebuild evaluation manifests (already committed under manifests/)
python -m rawfeat manifest --dataset coco --output manifests/coco_val2017_seed2027_sym.json
python -m rawfeat manifest --dataset hpatches --output manifests/hpatches_synthetic_raw_v1.json
```

## Repository Layout

```text
rawfeat/          Core package (model, sensor, noise, contract, data, losses, schedules, train, export, eval_synthetic, eval_mid, cli)
configs/          v6.yaml (100k, SiLU + 16x1), v5.yaml (100k, ReLU + 16x1), v4.yaml (100k, 4x4), and smoke.yaml
manifests/        Deterministic evaluation manifests (COCO-sym, HPatches)
weights/          Released checkpoints and fused exports (v1–v6; load_model auto-detects activation & s2_skip_mode)
scripts/          fetch_assets.sh and download_mid.py
tests/            6 focused unit & integration test suites
docs/             Architecture figures and V4 evaluation report
```
