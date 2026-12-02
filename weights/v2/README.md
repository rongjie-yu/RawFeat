# RawFeat v2 weights

Second trained version (**Unprocessing** edition), from the completed 100000-update run (`outputs/formal_unprocessing_100k`) using Brooks Unprocessing (CVPR 2019, Canon EOS 5D Mark IV D65 CCM + fixed Canon WB) instead of Canon InvISP, with identical architecture, losses, Canon ELD physical noise, and staged training schedule (50000 detector+gray, 5000 matching ramp, 45000 joint training; ~23.95 h total on RTX 5090).

The preferred model is the **76000-update C-phase checkpoint**, selected by the predefined five-noise COCO validation score rule (`rawfeat.coco.unprocessing.v1`, 256 sources / 1536 pairs).

## Training checkpoints (`rawfeat.checkpoint.v2`, unfused)

| Checkpoint | Role | Five-noise H-AUC@5 | Clean H-AUC@5 | Delta vs Baseline |
|---|---|---:|---:|---:|
| [checkpoint_step_076000.pt](checkpoint_step_076000.pt) | **Preferred C-phase best** | **68.8401%** | **88.6224%** | **+3.7632 pp** |
| [checkpoint_step_055000.pt](checkpoint_step_055000.pt) | Matching-ramp boundary reference | 68.3672% | 87.4532% | +3.2904 pp |
| [checkpoint_step_100000.pt](checkpoint_step_100000.pt) | Final budget endpoint | 66.7621% | 88.8299% | +1.6853 pp |

MeanAD+SuperPoint scores **65.0769%** (clean **87.2506%**) on the same fixed 256-source / 1536-pair Unprocessing COCO validation protocol.

Per-bucket H-AUC@5 for preferred `step 76000` vs MeanAD+SuperPoint:

| Bucket | RawFeat v2 (`step 76000`) | MeanAD+SuperPoint | Delta |
|---|---:|---:|---:|
| `clean` | 88.62% | 87.25% | +1.37 pp |
| `1×` | 85.69% | 84.18% | +1.51 pp |
| `4×` | 81.45% | 79.16% | +2.29 pp |
| `16×` | 71.78% | 68.40% | +3.37 pp |
| `64×` | 55.75% | 50.44% | +5.31 pp |
| `100×` | 49.54% | 43.20% | +6.34 pp |

## Deployment exports (fused RepVGG, gray-free, from `step 76000`)

| Artifact | Format | Params | Parity vs Training | Notes |
|---|---|---:|---|---|
| [deployment_step_076000.pt](deployment_step_076000.pt) | `rawfeat.deployment.v1` | 595,105 | `logits ≤ 3.53e-5`, `desc ≤ 2.64e-6` | 11/11 fused RepVGG blocks, `1.086 ms/img` (`[1,4,240,320]`, RTX 5090) |
| [deployment_step_076000.onnx](deployment_step_076000.onnx) | `rawfeat.onnx.v1` (opset 17) | 595,105 | ORT `logits ≤ 4.77e-6`, `desc ≤ 5.40e-7` | Dynamic `(batch, H, W)` axes, 30 graph nodes |

[manifest.json](manifest.json) records each file's SHA256, byte size, step, validation score, deployment parity, and hashes for all archived evidence in [docs/results/v2](../../docs/results/v2/).

## Loading examples

### 1. Load fused deployment PyTorch model (recommended for inference)

```python
from rawfeat.export import load_export

model = load_export("weights/v2/deployment_step_076000.pt", device="cuda")
# Input: packed 4-channel Bayer tensor [N, 4, H/2, W/2], FP32
out = model(packed)  # {"logits": [N, 65, H/8, W/8], "descriptors": [N, 128, H/8, W/8]}
```

### 2. Load ONNX model with ONNX Runtime

```python
import onnxruntime as ort

session = ort.InferenceSession("weights/v2/deployment_step_076000.onnx")
logits, descriptors = session.run(None, {"packed": packed_np})
```

### 3. Load unfused training checkpoint (for inspection or resuming)

```python
import torch
from rawfeat.model import RawFeatureExtractor

checkpoint = torch.load(
    "weights/v2/checkpoint_step_076000.pt",
    map_location="cpu",
    weights_only=False,
)
model = RawFeatureExtractor()
model.load_state_dict(checkpoint["student"], strict=True)
model = model.eval().to("cuda")
```

Use `rawfeat.inference.extract_bayer` with exposure-normalized Canon Bayer sensor DN. Full run configuration, training curves, deployment reports, and baseline/55000/76000/100000 per-pair validations are archived in [docs/results/v2](../../docs/results/v2/).
