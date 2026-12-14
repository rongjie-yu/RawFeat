"""Short GPU smoke training + resume + strict disk footprint check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from rawfeat.train import train


COCO_TRAIN = Path("/homes/rongjie/datasets/coco/train2017")
TEACHER_WEIGHT = Path("third_party/SuperPointPretrainedNetwork/superpoint_v1.pth")
ELD_CAL = Path("third_party/ELD/camera_params/release/CanonEOS5D4_params.npy")


@pytest.mark.skipif(
    not (torch.cuda.is_available() and COCO_TRAIN.is_dir() and TEACHER_WEIGHT.is_file() and ELD_CAL.is_file()),
    reason="CUDA, COCO train2017, SuperPoint, and ELD assets required",
)
def test_gpu_train_smoke_resume_and_disk_discipline(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("configs/smoke.yaml").read_text())
    cfg["batch_pairs"] = 2
    cfg["accumulation"] = 2
    cfg["log_interval"] = 2
    cfg["validation_interval"] = 6
    cfg["validation_images"] = 2
    cfg["checkpoint_interval"] = 3
    cfg["schedule"] = {
        "updates": 6,
        "detection_updates": 2,
        "descriptor_warmup": 1,
        "matching_ramp": 1,
        "matching_weight_max": 0.8,
        "gray_weight_initial": 0.1,
        "gray_weight_final": 2.5,
        "gray_warmup": 2,
        "lr_initial": 3e-6,
        "lr_peak": 3e-4,
        "lr_min": 3e-6,
        "lr_warmup": 2,
        "ratio_start": 1,
        "ratio_end": 5,
    }
    cfg_path = tmp_path / "smoke_test.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    run_dir = tmp_path / "run"

    # Run steps 1..3 (covers Phase A -> B1)
    r1 = train(cfg_path, max_updates=3, output_root=run_dir)
    assert r1["completed_updates"] == 3 and r1["new_updates"] == 3
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "latest.pt").is_symlink()

    # Resume auto through steps 4..6 (covers Phase B2 -> C + 0-cache on-the-fly val)
    r2 = train(cfg_path, resume="auto", max_updates=6, output_root=run_dir)
    assert r2["completed_updates"] == 6 and r2["new_updates"] == 3
    assert (run_dir / "val" / "step_000006.json").is_file()

    # Hard disk discipline checks: ZERO .npz dumps, sparse metrics.jsonl, small footprint
    assert list(run_dir.rglob("*.npz")) == []
    assert not (run_dir / "diagnostics").exists()
    assert not (run_dir / "probes").exists()
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert [r["step"] for r in rows] == sorted({r["step"] for r in rows})
    assert rows[-1]["step"] == 6
    total_bytes = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file() and not p.is_symlink())
    assert total_bytes < 60 * 1024 * 1024


@pytest.mark.skipif(
    not (torch.cuda.is_available() and COCO_TRAIN.is_dir() and TEACHER_WEIGHT.is_file() and ELD_CAL.is_file()),
    reason="CUDA, COCO train2017, SuperPoint, and ELD assets required",
)
def test_gpu_train_multiworker_dataloader_and_compile_phases(tmp_path: Path) -> None:
    from rawfeat.model import load_model

    cfg = yaml.safe_load(Path("configs/smoke.yaml").read_text())
    cfg["batch_pairs"] = 2
    cfg["accumulation"] = 2
    cfg["num_workers"] = 2
    cfg["compile"] = True
    cfg["log_interval"] = 2
    cfg["validation_interval"] = 6
    cfg["validation_images"] = 2
    cfg["checkpoint_interval"] = 3
    cfg["schedule"] = {
        "updates": 6,
        "detection_updates": 2,
        "descriptor_warmup": 1,
        "matching_ramp": 1,
        "matching_weight_max": 0.8,
        "gray_weight_initial": 0.1,
        "gray_weight_final": 2.5,
        "gray_warmup": 2,
        "lr_initial": 3e-6,
        "lr_peak": 3e-4,
        "lr_min": 3e-6,
        "lr_warmup": 2,
        "ratio_start": 1,
        "ratio_end": 5,
    }
    cfg_path = tmp_path / "compile_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    run_dir = tmp_path / "run_compile"

    # Uninterrupted steps 1..5: live Phase A (1..2) -> B1 frozen (3) -> B2 unfreeze (4) -> C (5) on ONE compiled model
    r1 = train(cfg_path, max_updates=5, output_root=run_dir)
    assert r1["completed_updates"] == 5

    # Verify live B1 freeze and B2 unfreeze on the same compiled model via boundary checkpoints
    s2 = torch.load(run_dir / "checkpoint_step_000002.pt", map_location="cpu", weights_only=False)["student"]
    s3 = torch.load(run_dir / "checkpoint_step_000003.pt", map_location="cpu", weights_only=False)["student"]
    s4 = torch.load(run_dir / "checkpoint_step_000004.pt", map_location="cpu", weights_only=False)["student"]
    backbone_keys = [k for k in s2 if not (k.startswith("descriptor.") or k.startswith("descriptor_skip."))]
    stage_param_keys = [
        k for k in s2 if k.startswith(("stage1.", "stage2.", "stage3.")) and k.endswith((".weight", ".bias"))
    ]
    stage_bn_keys = [
        k for k in s2 if k.startswith(("stage1.", "stage2.", "stage3.")) and k.endswith(".running_mean")
    ]
    desc_param_keys = [
        k for k in s2 if (k.startswith("descriptor.") or k.startswith("descriptor_skip.")) and k.endswith((".weight", ".bias"))
    ]
    # Phase B1 (step 2 -> 3): backbone weights & BN stats must stay bit-exact frozen; descriptor params update
    assert all(torch.equal(s2[k], s3[k]) for k in backbone_keys), "backbone mutated during frozen Phase B1"
    assert any(not torch.equal(s2[k], s3[k]) for k in desc_param_keys), "descriptor params did not update during Phase B1"
    # Phase B2 (step 3 -> 4): stage1/2/3 backbone params & BN running stats must resume updating cleanly
    assert any(not torch.equal(s3[k], s4[k]) for k in stage_param_keys), "stage1/2/3 backbone params stayed frozen in B2"
    assert any(not torch.equal(s3[k], s4[k]) for k in stage_bn_keys), "stage1/2/3 backbone BN stayed frozen in B2"

    # Verify checkpoint keys are unwrapped (no _orig_mod prefix) and loadable
    m = load_model(run_dir / "latest.pt", device="cpu", deploy=True)
    assert m.s2_skip_mode == "dual"

    # Resume step 6 with compile=True + deploy_copy() validation
    r2 = train(cfg_path, resume="auto", max_updates=6, output_root=run_dir)
    assert r2["completed_updates"] == 6
    assert (run_dir / "val" / "step_000006.json").is_file()
