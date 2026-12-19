"""Tăng learning rate tuyến tính lúc đầu, sau đó giảm theo cosine."""

import math

import torch


def lr_multiplier(epoch_index: int, cfg) -> float:
    """Multiplier during epoch `epoch_index + 1` (IRRA LRSchedulerWithWarmup, linear warmup + cosine, target 0)."""
    if epoch_index < cfg.warmup_epochs:
        alpha = epoch_index / cfg.warmup_epochs
        return cfg.warmup_factor * (1 - alpha) + alpha
    ratio = (epoch_index - cfg.warmup_epochs) / max(1, cfg.num_epoch - cfg.warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * ratio))


def build_scheduler(optimizer: torch.optim.Optimizer, cfg) -> torch.optim.lr_scheduler.LambdaLR:
    """Cập nhật learning rate sau mỗi epoch."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_multiplier(e, cfg))
