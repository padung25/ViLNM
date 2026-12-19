"""Dữ liệu giả dùng chung cho các test CPU, dựng lại theo yêu cầu của bộ test."""

import json

import pytest
from PIL import Image

from utils.options import load_config


@pytest.fixture
def tiny_vn3k(tmp_path):
    """Mỗi ID có hai ảnh, mỗi ảnh có hai câu. Tách riêng 3 ID train và 5 ID test."""
    root = tmp_path / "data"
    images = root / "images"
    images.mkdir(parents=True)
    rows = []
    for pid in range(1, 9):
        for view in range(2):
            name = f"{pid}_{view}.png"
            image = Image.new("RGB", (32, 64), (25 * pid, 60 + 80 * view, 40))
            image.paste((50, 100, 200), (3, 7, 17, 30))
            image.save(images / name)
            rows.append(
                {
                    "id": pid,
                    "file_path": name,
                    "split": "train" if pid <= 3 else "test",
                    "captions": [f"Người số {pid} mặc áo xanh.", f"Người đeo túi bên vai, góc chụp {view}."],
                }
            )
    ann = "tiny.json"
    (root / ann).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return str(root), ann


def tiny_config(root, ann, output_dir, *overrides, name="tiny"):
    """Cấu hình cho ba batch mỗi epoch, không tải trọng số hay đọc VN3K thật."""
    return load_config(
        raw={
            "name": name,
            "protocol": "tiny",
            "data": {"annotation_file": ann, "img_size": [64, 32], "batch_size": 4},
            "model": {"pretrain": "random:tiny", "la_hidden": 8, "la_dim": 16},
            "solver": {"num_epoch": 3, "warmup_epochs": 1, "precision": "fp32"},
            "runtime": {
                "data_root": str(root),
                "output_dir": str(output_dir),
                "num_workers": 0,
                "eval_batch_size": 4,
            },
        },
        overrides=list(overrides),
    )
