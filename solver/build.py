"""Adam dùng learning rate riêng cho backbone, LA và classifier."""

import torch


def build_optimizer(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        bias = "bias" in name.rsplit(".", 1)[-1]
        if name.startswith("classifier."):
            factor = cfg.classifier_lr_factor
        elif name.startswith(("visual_la.", "textual_la.")):
            factor = cfg.la_lr_factor
        else:
            factor = cfg.bias_lr_factor if bias else 1

        lr = cfg.lr * factor
        decay = cfg.weight_decay_bias if bias else cfg.weight_decay
        groups.setdefault((lr, decay), []).append(param)

    params = [
        {"params": weights, "lr": lr, "weight_decay": decay}
        for (lr, decay), weights in groups.items()
    ]
    return torch.optim.Adam(params, lr=cfg.lr, betas=cfg.betas, eps=cfg.eps)
