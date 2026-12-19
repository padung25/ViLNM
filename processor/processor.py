"""Một epoch huấn luyện ViLNM."""

import torch

from model.nta import compute_raw_noise
from model.objectives import compute_losses


def train_one_epoch(model, loader, optimizer, scaler, loss_cfg, device, cache, epoch):
    model.train()
    total_loss = 0.0

    for batch in loader:
        images = batch["images"].to(device)
        captions = batch["caption_ids"].to(device)
        pids = batch["pids"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            out = model(images, captions)

        losses = compute_losses(
            out, pids, loss_cfg.temperature, loss_cfg.use_jii, loss_cfg.lambda_intra, loss_cfg.id_weight
        )
        loss = sum(losses.values())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

        # Dùng lại token và patch đã tính ở trên, không cần chạy model lần hai.
        if cache is not None:
            noise = compute_raw_noise(out["text_tokens"], out["image_patches"])
            cache.observe(batch["index"], batch["orig_pos"], batch["is_original"], noise.cpu(), epoch)

    return total_loss / len(loader)
