# RawFeat V4

**RawFeat** is a lightweight RepVGG-based local feature extractor operating directly on **single-frame 4-channel packed Bayer RAW** images (`[N, 4, H/2, W/2]`) without an external ISP. It predicts SuperPoint-compatible 65-channel detector logits and 128-D L2-normalized descriptors at `1/8` full-Bayer resolution (`1/4` packed resolution).

![RawFeat Architecture](docs/figures/rawfeat_architecture.png)

## Highlights (V4)

- **Multi-Scale RepVGG Architecture**: 11 RepVGG blocks + dual Stage 2 (`1/4` res) `pixel_unshuffle` skip projections (`detector_skip`, `descriptor_skip`) that fuse cleanly into `632,161` FP32 deployment parameters (`45` ONNX nodes, `2.54 MB`, 0 residual BN, 0 gray head).
- **Physical Raw Training Pipeline**: Brooks Unprocessing (`Canon EOS 5D4` CCM), calibrated physical `CanonELD` noise with black-level fix and tied pair ratios, anisotropic Moffat HDR glare synthesis (`hdr_prob=0.30`, `hdr_glare_cap=2.5`), luminance-coupled soft-knee (`knee=0.35`), online white-balance randomization (`wb_random_prob=0.35`), and `v3b` homographies.
- **Causal Single-Frame Input Contract (`Contract V1`)**: Deterministic log-average luminance gain + 2nd-difference noise ceiling + C1 Reinhard soft knee (`rawfeat/contract.py`, `weights/v4/contract_v1.json`).
- **Zero-Cache GPU Evaluation & Lean Training**: All 4 synthetic benchmarks (`coco-sym`, `coco-hdr`, `coco-highwb`, `hpatches`) run deterministically on-the-fly with **0 GB disk cache**, and full 100k training writes `< 80 MB` to disk.

## Verified V4 Benchmark Results

Evaluated in strict FP32 (`TF32` disabled) under `Contract V1` + `deploy` protocol (`threshold=0.0005`, `max_points=1024`, `lowe_ratio=0.9`, `USAC_MAGSAC`) using `weights/v4/deployment_step_100000.pt`:

| Benchmark | V4-100k (Preferred) | V3-100k | Gain (95% CI) |
|---|---:|---:|---:|
| **COCO-V4N-sym** (5-ratio H-AUC@5) | **73.79%** | 71.54% | `+2.25 pp [+1.45, +3.04]` |
| **COCO-V4N-HDR** (5-ratio H-AUC@5) | **66.67%** | 62.80% | `+3.86 pp [+2.85, +4.89]` |
| **COCO-V4N-HighWB** (5-ratio H-AUC@5) | **72.43%** | 68.74% | `+3.68 pp [+2.87, +4.51]` |
| **HPatches-V4N All** (5-ratio H-AUC@5) | **64.52%** | 62.92% | `+1.61 pp [+0.94, +2.29]` |
| **MID Real Dark-Field (16 scenes, $N_{5^\circ}$)**\* | **Indoor 0.422 / Outdoor 0.589 / All 0.505** | — | Full-res CR2, `hdr_slam_auto` |

\*MID Dec 14 reference numbers above were recorded with PyTorch default TF32; `python -m rawfeat eval-mid` now defaults to strict FP32 (`configure_fp32()`).

See [docs/formal_v4_training_and_evaluation_report_20261213.md](docs/formal_v4_training_and_evaluation_report_20261213.md) for the full ablation, training audit, and deployment report.

## Setup

```bash
conda env create -f environment.yml
conda activate rawfeat
bash scripts/fetch_assets.sh   # SuperPoint teacher + Canon EOS 5D4 ELD calibration
```

## CLI Usage

All workflows are unified under `python -m rawfeat`:

```bash
# 1. Train V4 (100k formal or fast smoke; supports --resume auto)
python -m rawfeat train --config configs/v4.yaml
python -m rawfeat train --config configs/smoke.yaml

# 2. Evaluate on 4 synthetic benchmarks (0 GB disk cache)
python -m rawfeat eval \
  --checkpoint weights/v4/deployment_step_100000.pt \
  --benchmark all \
  --protocol deploy

# 3. Evaluate on real full-resolution MID CR2 scenes
python -m rawfeat eval-mid \
  --checkpoint weights/v4/deployment_step_100000.pt \
  --mid-root /homes/rongjie/datasets/mid \
  --output-dir outputs/mid_eval

# 4. Export fused deployment .pt, dynamic ONNX (opset 17), and contract_v1.json
python -m rawfeat export \
  --checkpoint weights/v4/checkpoint_step_100000.pt \
  --output outputs/deploy_v4 \
  --force

# 5. Rebuild evaluation manifests (already committed under manifests/)
python -m rawfeat manifest --dataset coco --output manifests/coco_val2017_seed2027_sym.json
python -m rawfeat manifest --dataset hpatches --output manifests/hpatches_synthetic_raw_v1.json
```

## Repository Layout

```text
rawfeat/          Core package (model, sensor, noise, contract, data, losses, schedules, train, export, eval_synthetic, eval_mid, cli)
configs/          v4.yaml (100k formal) and smoke.yaml (short GPU smoke)
manifests/        Deterministic evaluation manifests (COCO-sym, HPatches)
weights/          Released checkpoints and fused exports (v1–v4; load_model auto-detects s2_skip_mode)
scripts/          fetch_assets.sh and download_mid.py
tests/            6 focused unit & integration test suites
docs/             Architecture figures and V4 evaluation report
```
