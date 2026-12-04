# RawFeat v3 weights

Third trained version (**v3**), from the completed 100,000-update run (`outputs/formal_v3_100k`, config [`configs/formal_v3.yaml`](../../configs/formal_v3.yaml)) on Brooks Unprocessing (`Canon EOS 5D Mark IV`) + ELD physical noise. Compared with v2, v3 upgrades homography evaluation to `cv2.USAC_MAGSAC`, stabilizes BatchNorm (`bn_momentum=0.01` + post-training 512-pair BN recalibration), adds Phase B1 frozen-backbone descriptor warmup (`25k–28k`), replaces plain MSE `gray` loss with dark-weighted edge-aware `gray_v3`, and broadens training geometry (`v3b`) and independent dark-lighting augmentation (`independent_rgb_gain`, `40% NoOp`).

The preferred model is **[checkpoint_step_100000_bnrecal.pt](checkpoint_step_100000_bnrecal.pt)** (100,000 updates + 512-pair BN recalibration), which leads across all HPatches Viewpoint OOD distortion strata, achieves statistically significant Clean HPatches gains over `step 70000`, and surpasses SuperPoint on HPatches Viewpoint Clean as well as all 5 noisy levels.

## Training checkpoints (`rawfeat.checkpoint.v2`, unfused)

All scores below use `cv2.USAC_MAGSAC` (`rawfeat.coco.unprocessing.v1`, 256 sources / 1,536 pairs; HPatches 116 sequences / 580 pairs, single-image FP32).

| Checkpoint | Role | COCO 5-Noise `H-AUC@5` | COCO Clean | HPatches All `M@5` (Clean) | HPatches Viewpoint (Clean) | HPatches Illum (Clean) |
|---|---|---:|---:|---:|---:|---:|
| [checkpoint_step_100000_bnrecal.pt](checkpoint_step_100000_bnrecal.pt) | **Preferred final + BN recal** | **81.50%** (+6.44 pp) | **92.31%** | **62.27%** (**72.11%**) | **59.36%** (**66.23%**) | 65.28% (**78.20%**) |
| [checkpoint_step_070000.pt](checkpoint_step_070000.pt) | C-phase COCO peak (`best_geometry`) | **82.15%** (+7.09 pp) | **92.47%** | 62.26% (71.30%) | 59.07% (65.05%) | **65.55%** (77.77%) |
| [checkpoint_step_100000.pt](checkpoint_step_100000.pt) | Raw 100k endpoint (pre-recal) | 81.31% (+6.25 pp) | 92.07% | 62.08% (71.86%) | 59.13% (66.00%) | 65.13% (77.93%) |

Reference baselines under the identical `USAC_MAGSAC` protocol:
* **MeanAD+SuperPoint**: COCO `75.06%` (clean `91.59%`); HPatches All `57.53%` (clean `72.80%`), Viewpoint `54.18%` (clean `65.97%`), Illumination `61.00%` (clean `79.88%`).
* **RawFeat v2 (`step 76000`)**: COCO `81.90%` (clean `92.44%`); HPatches All `60.22%` (clean `70.03%`), Viewpoint `56.30%` (clean `63.35%`), Illumination `64.27%` (clean `76.94%`).

## Deployment exports (fused RepVGG, gray-free, from `step 100000_bnrecal`)

| Artifact | Format | Params | Parity vs Training | Notes |
|---|---|---:|---|---|
| [deployment_step_100000_bnrecal.pt](deployment_step_100000_bnrecal.pt) | `rawfeat.deployment.v1` | 595,105 | `logits ≤ 3.81e-5`, `desc ≤ 4.68e-6` | 11/11 fused RepVGG blocks, `0.824 ms` median / `0.828 ms` mean (`[1,4,240,320]`, RTX 5090, 4.03G MACs) |
| [deployment_step_100000_bnrecal.onnx](deployment_step_100000_bnrecal.onnx) | `rawfeat.onnx.v1` (opset 17) | 595,105 | ORT `logits ≤ 8.58e-6`, `desc ≤ 4.17e-7` | Dynamic `(batch, H, W)` axes, 30 graph nodes |

[manifest.json](manifest.json) records each file's SHA256, byte size, step, validation scores, deployment parity, and hashes for all archived evidence in [docs/results/v3](../../docs/results/v3/) and [docs/results/hpatches_v3](../../docs/results/hpatches_v3/). Full analysis is in [docs/formal_v3_training_and_evaluation_report_20261204.md](../../docs/formal_v3_training_and_evaluation_report_20261204.md).

## Loading examples

### 1. Load fused deployment PyTorch model (recommended for inference)

```python
from rawfeat.export import load_export

model = load_export("weights/v3/deployment_step_100000_bnrecal.pt", device="cuda")
# Input: packed 4-channel Bayer tensor [N, 4, H/2, W/2], FP32
out = model(packed)  # {"logits": [N, 65, H/8, W/8], "descriptors": [N, 128, H/8, W/8]}
```

### 2. Load ONNX model with ONNX Runtime

```python
import onnxruntime as ort

session = ort.InferenceSession("weights/v3/deployment_step_100000_bnrecal.onnx")
logits, descriptors = session.run(None, {"packed": packed_np})
```

### 3. Load unfused training checkpoint (for inspection or resuming)

```python
import torch
from rawfeat.model import RawFeatureExtractor

checkpoint = torch.load(
    "weights/v3/checkpoint_step_100000_bnrecal.pt",
    map_location="cpu",
    weights_only=False,
)
model = RawFeatureExtractor()
model.load_state_dict(checkpoint["student"], strict=True)
model = model.eval().to("cuda")
```
