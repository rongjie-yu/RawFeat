"""Pure V4 training objectives: detector KL, dark-weighted Charbonnier+grad gray_v3, InfoNCE."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .features import sample_descriptors


def detection_terms(
    student: torch.Tensor,
    teacher: torch.Tensor,
    valid_cells: torch.Tensor,
    *,
    check_valid: bool = True,
) -> dict[str, torch.Tensor]:
    """Bernoulli occupancy and mass-normalized conditional position KL, per view."""
    ls, lt = F.log_softmax(student, dim=1), F.log_softmax(teacher.detach(), dim=1)
    lms, lmt = torch.logsumexp(ls[:, :64], dim=1), torch.logsumexp(lt[:, :64], dim=1)
    mt, td = lmt.exp(), lt[:, 64].exp()
    occupancy = mt * (lmt - lms) + td * (lt[:, 64] - ls[:, 64])
    position = (lt[:, :64].exp() * ((lt[:, :64] - lmt[:, None]) - (ls[:, :64] - lms[:, None]))).sum(dim=1)
    valid = valid_cells.to(student.dtype)
    count = valid.sum(dim=(-2, -1))
    if check_valid and not torch.all(count > 0):
        raise ValueError("each view must contain valid detector cells")
    mass = (valid * mt).sum(dim=(-2, -1))
    position_sum = (valid * position).sum(dim=(-2, -1))
    return {
        "occupancy": (valid * occupancy).sum(dim=(-2, -1)) / count,
        "position_mass": position_sum / mass.clamp_min(1),
        "teacher_mass": mass,
        "valid_count": count,
        "position_scale": count / mass.clamp_min(1),
    }


def detection_loss(student: torch.Tensor, teacher: torch.Tensor, valid_cells: torch.Tensor) -> torch.Tensor:
    """Detector objective with conditional position weight 1.0."""
    terms = detection_terms(student, teacher, valid_cells)
    return (terms["occupancy"] + terms["position_mass"]).reshape(-1, 2).mean(dim=1).mean()


def gray_loss_v3(
    predicted: torch.Tensor,
    target: torch.Tensor,
    valid_pixels: torch.Tensor,
    ratios: list[float] | torch.Tensor | None = None,
    *,
    grad_weight: float = 2.0,
    min_ratio_weight: float = 0.2,
    epsilon_weight: float = 0.01,
    epsilon_charb: float = 1e-3,
    check_valid: bool = True,
) -> torch.Tensor:
    """Dark-weighted Charbonnier + first-order edge gradient loss, modulated by noise ratio."""
    weights = valid_pixels.to(target.dtype) / (target + epsilon_weight)
    weight_sum = weights.sum(dim=(-2, -1, -3))
    if check_valid and not torch.all(weight_sum > 0):
        raise ValueError("each view must contain valid grayscale pixels")
    charb = torch.sqrt((predicted - target).square() + epsilon_charb * epsilon_charb)
    l_pix = (weights * charb).sum(dim=(-2, -1, -3)) / weight_sum.clamp_min(1e-6)

    grad_terms = []
    for dim in (-1, -2):
        vm = valid_pixels.narrow(dim, 0, valid_pixels.shape[dim] - 1) & valid_pixels.narrow(
            dim, 1, valid_pixels.shape[dim] - 1
        )
        mid_t = 0.5 * (
            target.narrow(dim, 0, target.shape[dim] - 1) + target.narrow(dim, 1, target.shape[dim] - 1)
        )
        wt = vm.to(target.dtype) / (mid_t + epsilon_weight)
        diff_err = torch.sqrt((predicted.diff(dim=dim) - target.diff(dim=dim)).square() + epsilon_charb * epsilon_charb)
        grad_terms.append((wt * diff_err).sum(dim=(-2, -1, -3)) / wt.sum(dim=(-2, -1, -3)).clamp_min(1e-6))
    l_grad = 0.5 * (grad_terms[0] + grad_terms[1])

    per_view = l_pix + grad_weight * l_grad
    if ratios is not None:
        r_t = torch.as_tensor(ratios, device=predicted.device, dtype=predicted.dtype).clamp_min(1.0)
        rw = min_ratio_weight + (1.0 - min_ratio_weight) * (torch.log(r_t) / math.log(100.0)).clamp(0.0, 1.0)
        per_view = per_view * rw
    return per_view.reshape(-1, 2).mean(dim=1).mean()


def matching_loss(
    descriptor_a: torch.Tensor,
    descriptor_b: torch.Tensor,
    points_a: torch.Tensor,
    points_b: torch.Tensor,
    height: int,
    width: int,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric bidirectional InfoNCE descriptor matching loss."""
    if len(points_a) != len(points_b) or len(points_a) == 0:
        raise ValueError("a pair requires at least one valid correspondence")
    a = sample_descriptors(descriptor_a, points_a, height, width)
    b = sample_descriptors(descriptor_b, points_b, height, width)
    similarities = a @ b.T / temperature
    row = F.log_softmax(similarities, dim=1).diagonal()
    column = F.log_softmax(similarities, dim=0).diagonal()
    return -(row + column).mean() / 2


def matching_loss_batch(
    descriptors: torch.Tensor,
    correspondences: list[tuple[torch.Tensor, torch.Tensor]],
    height: int,
    width: int,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Batched symmetric bidirectional InfoNCE loss using one grid_sample and one bmm."""
    b_size = len(correspondences)
    if b_size == 0 or descriptors.shape[0] != 2 * b_size:
        raise ValueError("student views and correspondence pairs disagree")
    counts = [len(a) for a, _ in correspondences]
    for (a, b), k in zip(correspondences, counts):
        if k != len(b) or k == 0:
            raise ValueError("a pair requires at least one valid correspondence")

    k_max = max(counts)
    same_len = all(k == k_max for k in counts)
    if same_len:
        pts_all = torch.stack([p for pair in correspondences for p in pair], dim=0).to(
            device=descriptors.device, dtype=descriptors.dtype
        )
    else:
        pts_all = descriptors.new_zeros((2 * b_size, k_max, 2))
        for i, (pa, pb) in enumerate(correspondences):
            k = len(pa)
            pts_all[2 * i, :k] = pa
            pts_all[2 * i + 1, :k] = pb

    normalizer = pts_all.new_tensor([width, height])
    grid = ((pts_all + 0.5) / normalizer * 2.0 - 1.0).unsqueeze(1)
    sampled = F.grid_sample(descriptors, grid, mode="bilinear", align_corners=False)
    sampled = F.normalize(sampled[:, :, 0, :].transpose(1, 2), dim=2)
    sim = torch.bmm(sampled[0::2], sampled[1::2].transpose(1, 2)) / temperature

    if same_len:
        row = F.log_softmax(sim, dim=2).diagonal(dim1=1, dim2=2)
        col = F.log_softmax(sim, dim=1).diagonal(dim1=1, dim2=2)
        return -(row + col).mean() / 2

    counts_t = torch.tensor(counts, device=sim.device, dtype=torch.long)
    valid = torch.arange(k_max, device=sim.device)[None, :] < counts_t[:, None]
    row_mask = valid[:, :, None] & (~valid[:, None, :])
    col_mask = valid[:, None, :] & (~valid[:, :, None])
    row = F.log_softmax(sim.masked_fill(row_mask, float("-inf")), dim=2).diagonal(dim1=1, dim2=2)
    col = F.log_softmax(sim.masked_fill(col_mask, float("-inf")), dim=1).diagonal(dim1=1, dim2=2)
    per_pair = -(torch.where(valid, row + col, torch.zeros_like(row)).sum(dim=1) / counts_t.to(sim.dtype)) / 2
    return per_pair.mean()


def pair_losses(
    student: dict[str, torch.Tensor],
    teacher_logits: torch.Tensor,
    valid_cells: torch.Tensor,
    clean_gray: torch.Tensor,
    valid_pixels: torch.Tensor,
    correspondences: list[tuple[torch.Tensor, torch.Tensor]] | None,
    matching_weight: float,
    *,
    gray_weight: float = 2.5,
    ratios: list[float] | torch.Tensor | None = None,
    gray_grad_weight: float = 2.0,
    gray_min_ratio_weight: float = 0.2,
    backbone_frozen: bool = False,
    check_valid: bool = True,
) -> dict[str, torch.Tensor | None]:
    terms = detection_terms(student["logits"], teacher_logits, valid_cells, check_valid=check_valid)
    occupancy, position = terms["occupancy"].mean(), terms["position_mass"].mean()
    detector = occupancy + position
    grayscale = gray_loss_v3(
        student["gray"],
        clean_gray,
        valid_pixels,
        ratios,
        grad_weight=gray_grad_weight,
        min_ratio_weight=gray_min_ratio_weight,
        check_valid=check_valid,
    )
    matching = None
    if matching_weight > 0:
        if correspondences is None or student["logits"].shape[0] != 2 * len(correspondences):
            raise ValueError("student views and correspondence pairs disagree")
        height, width = clean_gray.shape[-2:]
        matching = matching_loss_batch(student["descriptors"], correspondences, height, width)

    if backbone_frozen:
        if matching is None:
            raise ValueError("backbone_frozen requires active matching loss")
        total = matching_weight * matching
    else:
        total = detector + gray_weight * grayscale
        if matching is not None:
            total = total + matching_weight * matching
    return {
        "det": detector,
        "occupancy": occupancy,
        "position": position,
        "gray": grayscale,
        "match": matching,
        "total": total,
    }
