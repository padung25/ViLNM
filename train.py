"""Huấn luyện ViLNM và lưu trọng số ở epoch cuối."""

import argparse
from pathlib import Path

import torch

from datasets.build import build_train_dataset, build_train_loader
from datasets.nta_state import NTACache
from datasets.vn3k import load_vn3k
from model.build import build_model
from processor.processor import train_one_epoch
from solver.build import build_optimizer
from solver.lr_scheduler import build_scheduler
from utils.iotools import save_json
from utils.options import load_config, to_dict


def train(cfg, run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "final_model.pth").exists():
        raise FileExistsError("Thư mục đã có mô hình. Chọn --run-dir khác để train từ đầu.")

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_vn3k(cfg.runtime.data_root, cfg.data.annotation_file)
    model = build_model(cfg, data.num_train_ids).to(device)
    dataset = build_train_dataset(cfg, data.train, model)

    # Epoch đầu giữ nguyên câu. Từ epoch 2, NTA dùng điểm nhiễu của epoch trước.
    cache = None
    if cfg.nta.enabled:
        cache = NTACache(len(dataset), model.text_format.max_content)

    optimizer = build_optimizer(model, cfg.solver)
    scheduler = build_scheduler(optimizer, cfg.solver)
    use_amp = device.type == "cuda" and cfg.solver.precision == "amp_fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_json(run_dir / "config.json", to_dict(cfg))
    print(f"{device} | {len(dataset)} cặp ảnh và câu | {data.num_train_ids} ID")
    for epoch in range(1, cfg.solver.num_epoch + 1):
        loader = build_train_loader(cfg, dataset, epoch, cache, device)
        loss = train_one_epoch(model, loader, optimizer, scaler, cfg.loss, device, cache, epoch)
        if cache is not None:
            cache.end_epoch()
        scheduler.step()
        print(f"Epoch {epoch}/{cfg.solver.num_epoch} | loss = {loss:.4f}", flush=True)

    torch.save(model.state_dict(), run_dir / "final_model.pth")
    print(f"Đã lưu mô hình vào {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Tệp YAML tùy chọn")
    parser.add_argument("--run-dir", help="Thư mục lưu mô hình")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    train(cfg, args.run_dir or Path(cfg.runtime.output_dir) / cfg.name)
