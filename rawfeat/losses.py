"""Training objectives for pairs of noisy Bayer views."""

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
    """Bernoulli occupancy and mass-normalized conditional position, per view."""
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
    return {"occupancy": (valid * occupancy).sum(dim=(-2, -1)) / count,
            "position_mass": position_sum / mass.clamp_min(1),
            "teacher_mass": mass, "valid_count": count, "position_scale": count / mass.clamp_min(1)}


def detection_loss(student: torch.Tensor, teacher: torch.Tensor, valid_cells: torch.Tensor) -> torch.Tensor:
    """The sole detector objective, with conditional position coefficient one."""
    terms = detection_terms(student, teacher, valid_cells)
    return (terms["occupancy"] + terms["position_mass"]).reshape(-1, 2).mean(dim=1).mean()


def gray_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    valid_pixels: torch.Tensor,
    epsilon: float = 0.01,
    *,
    check_valid: bool = True,
) -> torch.Tensor:
    weights = valid_pixels.to(target.dtype) / (target + epsilon).square()
    weight_sum = weights.sum(dim=(-2, -1, -3))
    if check_valid and not torch.all(weight_sum > 0):
        raise ValueError("each view must contain valid grayscale pixels")
    per_view = (weights * (predicted - target).square()).sum(dim=(-2, -1, -3)) / weight_sum
    return per_view.reshape(-1, 2).mean(dim=1).mean()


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
    """Dark-weighted Charbonnier + first-order edge gradient L1, modulated by noise ratio."""
    weights = valid_pixels.to(target.dtype) / (target + epsilon_weight)
    weight_sum = weights.sum(dim=(-2, -1, -3))
    if check_valid and not torch.all(weight_sum > 0):
        raise ValueError("each view must contain valid grayscale pixels")
    charb = torch.sqrt((predicted - target).square() + epsilon_charb * epsilon_charb)
    l_pix = (weights * charb).sum(dim=(-2, -1, -3)) / weight_sum.clamp_min(1e-6)

    grad_terms = []
    for dim in (-1, -2):
        vm = valid_pixels.narrow(dim, 0, valid_pixels.shape[dim] - 1) & valid_pixels.narrow(dim, 1, valid_pixels.shape[dim] - 1)
        mid_t = 0.5 * (target.narrow(dim, 0, target.shape[dim] - 1) + target.narrow(dim, 1, target.shape[dim] - 1))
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
    if len(points_a) != len(points_b) or len(points_a) == 0:
        raise ValueError("a pair requires at least one valid correspondence")
    a = sample_descriptors(descriptor_a, points_a, height, width)
    b = sample_descriptors(descriptor_b, points_b, height, width)
    similarities = a @ b.T / temperature
    row = F.log_softmax(similarities, dim=1).diagonal()
    column = F.log_softmax(similarities, dim=0).diagonal()
    return -(row + column).mean() / 2


def descriptor_distill_loss(
    student_desc: torch.Tensor,
    clean_desc: torch.Tensor,
    valid_cells: torch.Tensor,
    ratios: list[float] | torch.Tensor,
    *,
    check_valid: bool = True,
) -> torch.Tensor:
    target = clean_desc.detach()
    cos_dist = 1.0 - (student_desc * target).sum(dim=1)
    valid_f = valid_cells.to(student_desc.dtype)
    count = valid_f.sum(dim=(-2, -1))
    if check_valid and not torch.all(count > 0):
        raise ValueError("each view must contain valid descriptor cells")
    per_view = (valid_f * cos_dist).sum(dim=(-2, -1)) / count.clamp_min(1.0)
    r_t = torch.as_tensor(ratios, device=student_desc.device, dtype=student_desc.dtype).clamp_min(1.0)
    rw = (torch.log(r_t) / math.log(100.0)).clamp(0.0, 1.0)
    return (per_view * rw).reshape(-1, 2).mean(dim=1).mean()


def pair_losses(
    student: dict[str, torch.Tensor], teacher_logits: torch.Tensor, valid_cells: torch.Tensor,
    clean_gray: torch.Tensor, valid_pixels: torch.Tensor,
    correspondences: list[tuple[torch.Tensor, torch.Tensor]] | None, matching_weight: float,
    *,
    gray_weight: float = 10.0,
    gray_loss_type: str = "v2",
    ratios: list[float] | torch.Tensor | None = None,
    gray_grad_weight: float = 2.0,
    gray_min_ratio_weight: float = 0.2,
    backbone_frozen: bool = False,
    check_valid: bool = True,
    clean_descriptors: torch.Tensor | None = None,
    distill_weight: float = 0.0,
) -> dict[str, torch.Tensor | None]:
    terms = detection_terms(student['logits'], teacher_logits, valid_cells, check_valid=check_valid)
    occupancy, position = terms['occupancy'].mean(), terms['position_mass'].mean()
    detector = occupancy + position
    if gray_loss_type == "v3":
        grayscale = gray_loss_v3(
            student['gray'], clean_gray, valid_pixels, ratios,
            grad_weight=gray_grad_weight, min_ratio_weight=gray_min_ratio_weight, check_valid=check_valid,
        )
    else:
        grayscale = gray_loss(student['gray'], clean_gray, valid_pixels, check_valid=check_valid)
    matching = None
    if matching_weight > 0:
        if correspondences is None or student['logits'].shape[0] != 2 * len(correspondences):
            raise ValueError('student views and correspondence pairs disagree')
        height, width = clean_gray.shape[-2:]
        matching = torch.stack([
            matching_loss(student['descriptors'][2*i], student['descriptors'][2*i+1], a, b, height, width)
            for i, (a, b) in enumerate(correspondences)
        ]).mean()
    distill = None
    if backbone_frozen:
        if matching is None:
            raise ValueError('backbone_frozen requires active matching loss')
        total = matching_weight * matching
    else:
        total = detector + gray_weight * grayscale
        if matching is not None:
            total = total + matching_weight * matching
        if distill_weight > 0:
            if clean_descriptors is None or ratios is None:
                raise ValueError("descriptor distillation requires clean descriptors and noise ratios")
            distill = descriptor_distill_loss(
                student['descriptors'], clean_descriptors, valid_cells, ratios, check_valid=check_valid,
            )
            total = total + distill_weight * distill
    return {'det': detector, 'occupancy': occupancy, 'position': position,
            'gray': grayscale, 'match': matching, 'distill': distill, 'total': total,
            'teacher_mass': terms['teacher_mass'].mean(), 'position_scale': terms['position_scale'].mean()}
