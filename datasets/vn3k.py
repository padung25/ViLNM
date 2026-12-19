"""Mỗi caption tạo một cặp train. Khi test, mỗi ảnh chỉ có mặt một lần trong gallery."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainSample:
    pid: int
    img_path: str
    caption: str


@dataclass
class VN3KData:
    train: list[TrainSample]
    num_train_ids: int
    gallery_paths: list[str]
    gallery_ids: list[int]
    query_captions: list[str]
    query_ids: list[int]


def load_vn3k(data_root, annotation_file):
    root = Path(data_root)
    with (root / annotation_file).open(encoding="utf-8") as f:
        records = json.load(f)

    # Classifier cần nhãn train liên tiếp từ 0. Tập test giữ nguyên ID.
    train_ids = sorted({r["id"] for r in records if r["split"] == "train"})
    pid_map = {pid: i for i, pid in enumerate(train_ids)}
    images = (root / "images").resolve()
    train, gallery = [], {}
    query_captions, query_ids = [], []

    for r in records:
        pid = r["id"]
        path = (images / r["file_path"]).resolve()
        path.relative_to(images)
        if r["split"] == "train":
            for caption in r["captions"]:
                train.append(TrainSample(pid_map[pid], str(path), caption))
        elif r["split"] == "test":
            if pid in pid_map:
                raise ValueError(f"ID {pid} xuất hiện ở cả train và test")
            gallery[str(path)] = pid
            for caption in r["captions"]:
                query_captions.append(caption)
                query_ids.append(pid)

    return VN3KData(
        train, len(train_ids), list(gallery), list(gallery.values()), query_captions, query_ids
    )
