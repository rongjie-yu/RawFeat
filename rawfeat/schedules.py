"""One schedule; arguments count completed updates, so the next update is k=step+1."""
from __future__ import annotations

import math


def phase(step: int, config: dict) -> str:
    k = step + 1
    det = config['detection_updates']
    desc_warm = config.get('descriptor_warmup', 0)
    if k <= det:
        return 'A'
    if k <= det + desc_warm + config['matching_ramp']:
        return 'B'
    return 'C'


def backbone_frozen(step: int, config: dict) -> bool:
    k = step + 1
    det = config['detection_updates']
    desc_warm = config.get('descriptor_warmup', 0)
    return det < k <= det + desc_warm


def matching_coefficient(step: int, config: dict) -> float:
    k = step + 1
    det = config['detection_updates']
    desc_warm = config.get('descriptor_warmup', 0)
    max_w = float(config.get('matching_weight_max', 1.0))
    if k <= det:
        return 0.0
    if k <= det + desc_warm:
        return 1.0
    return max_w * max(0.0, min(1.0, (k - det - desc_warm) / config['matching_ramp']))


def distill_coefficient(step: int, config: dict) -> float:
    max_w = float(config.get('desc_distill_weight_max', 0.0))
    ramp_step = step + 1 - config['detection_updates'] - config.get('descriptor_warmup', 0)
    if max_w == 0.0 or ramp_step <= 0:
        return 0.0
    ramp = config['matching_ramp']
    if ramp_step <= ramp:
        return max_w * ramp_step / ramp
    return max_w


def gray_coefficient(step: int, config: dict) -> float:
    k = step + 1
    initial = float(config.get('gray_weight_initial', 10.0))
    final = float(config.get('gray_weight_final', 10.0))
    warmup = int(config.get('gray_warmup', 0))
    if warmup <= 1:
        return final
    progress = max(0.0, min(1.0, (k - 1) / (warmup - 1)))
    return initial + (final - initial) * progress


def learning_rate(step: int, config: dict) -> float:
    k = step + 1
    det = config['detection_updates']
    desc_warm = config.get('descriptor_warmup', 0)
    decay_start = det + desc_warm
    if k <= config['lr_warmup']:
        return config['lr_initial'] + (config['lr_peak'] - config['lr_initial']) * (k - 1) / (config['lr_warmup'] - 1)
    if k <= decay_start:
        return config['lr_peak']
    denom = max(1, config['updates'] - decay_start)
    progress = min(1.0, (k - decay_start) / denom)
    return config['lr_min'] + (config['lr_peak'] - config['lr_min']) * (1 + math.cos(math.pi * progress)) / 2


def ratio_limit(step: int, config: dict) -> float:
    progress = max(0.0, min(1.0, (step + 1 - config['ratio_start']) / (config['ratio_end'] - config['ratio_start'])))
    return math.exp((1 - math.cos(math.pi * progress)) / 2 * math.log(100))


def sample_ratio(step: int, uniform_sample: float, config: dict) -> float:
    return math.exp(uniform_sample * math.log(ratio_limit(step, config)))


def update_schedule(step: int, config: dict) -> dict:
    return {
        'phase': phase(step, config),
        'backbone_frozen': backbone_frozen(step, config),
        'lr': learning_rate(step, config),
        'matching_weight': matching_coefficient(step, config),
        'distill_weight': distill_coefficient(step, config),
        'gray_weight': gray_coefficient(step, config),
        'ratio_limit': ratio_limit(step, config),
    }
