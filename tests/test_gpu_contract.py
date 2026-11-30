"""GPU data/numerical contract test: forward + backward with Unprocessing + ELD."""

from pathlib import Path

import pytest
import torch

from rawfeat.config import load_config
from rawfeat.data import PairGenerator
from rawfeat.losses import pair_losses
from rawfeat.model import RawFeatureExtractor
from rawfeat.noise import CanonELD
from rawfeat.runtime import configure_fp32
from rawfeat.teacher import load_teacher
from rawfeat.training import make_microbatch, set_training_mode, training_paths


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_gpu_pair_forward_backward_and_pause():
    c = load_config("configs/smoke.yaml")
    # Allow running against local COCO subset if remote path isn't mounted.
    if not Path(c["coco_root"]).is_dir():
        local_coco = Path("/home/vgd/dataset/COCO-2017-20k")
        if not local_coco.is_dir():
            pytest.skip("COCO dataset not available locally")
        c["coco_root"] = str(local_coco)
    if not (Path(c["superpoint_repo"]) / "superpoint_v1.pth").is_file():
        pytest.skip("SuperPoint asset not fetched")
    if not Path(c["eld_calibration"]).is_file():
        pytest.skip("ELD calibration asset not fetched")

    configure_fp32()
    device = torch.device("cuda:0")
    generator = PairGenerator(CanonELD(c["eld_calibration"]), device)
    teacher = load_teacher(c["superpoint_repo"], device)
    paths = training_paths(c)
    model = RawFeatureExtractor().to(device)
    for step in (299, 300):
        model.zero_grad(set_to_none=True)
        set_training_mode(model, c, step)
        batch, counts = make_microbatch(generator, teacher, paths, c, step, step * 16, device)
        active = step == 300
        assert batch["packed"].shape == (8, 4, 240, 320)
        assert counts["valid_cells"] > 0 and counts["valid_pixels"] > 0
        assert batch["matches"] is not None if active else batch["matches"] is None
        out = model(batch["packed"], compute_descriptors=active)
        losses = pair_losses(
            out,
            batch["teacher_logits"],
            batch["valid_cells"],
            batch["clean_gray"],
            batch["valid_pixels"],
            batch["matches"],
            0.01 if active else 0.0,
        )
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert all(p.grad is not None if active else p.grad is None for p in model.descriptor.parameters())
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
