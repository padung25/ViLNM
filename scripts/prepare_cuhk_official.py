"""Chuẩn bị CUHK-PEDES từ reid_raw.json và imgs.zip theo tập chia chính thức.

Dùng train và test cho fixed_final_60. Bỏ val và chỉ giải nén ảnh được tham chiếu.
"""

import argparse
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from utils.iotools import sha256_file

KEEP = ("id", "file_path", "split", "captions")
EXPECTED = {"train": (11003, 34054, 68126), "test": (1000, 3074, 6156)}
ZIP_PREFIX = "imgs/"


def counts(records, split):
    rows = [r for r in records if r["split"] == split]
    people = {r["id"] for r in rows}
    captions = sum(len(r["captions"]) for r in rows)
    return len(people), len(rows), captions


def read_records(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    records = [{key: row[key] for key in KEEP} for row in raw if row["split"] in EXPECTED]

    for split, expected in EXPECTED.items():
        actual = counts(records, split)
        if actual != expected:
            raise ValueError(f"{split} có {actual} (ID, ảnh, câu), cần {expected}")
    train_ids = {r["id"] for r in records if r["split"] == "train"}
    test_ids = {r["id"] for r in records if r["split"] == "test"}
    if train_ids & test_ids:
        raise ValueError("Có ID xuất hiện ở cả train và test")
    return records


def extract_images(zip_path, images_dir, records):
    images_dir = images_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        files = [r["file_path"] for r in records]
        for name in files:
            if ZIP_PREFIX + name not in names:
                raise FileNotFoundError(f"Thiếu {name} trong {zip_path}")
            if not (images_dir / name).resolve().is_relative_to(images_dir):
                raise ValueError(f"Đường dẫn ảnh ra ngoài thư mục dữ liệu {name!r}")

        for index, name in enumerate(files, 1):
            path = images_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(ZIP_PREFIX + name) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if index % 5000 == 0:
                print(f"Đã giải nén {index}/{len(files)} ảnh")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="Đường dẫn tới reid_raw.json")
    parser.add_argument("--imgs-zip", required=True, help="Đường dẫn tới imgs.zip")
    parser.add_argument("--out-root", type=Path, default=Path("data_cuhk_official"))
    parser.add_argument("--annotation", default="cuhkpedes_official.json")
    args = parser.parse_args(argv)
    if Path(args.annotation).name != args.annotation or not args.annotation.endswith(".json"):
        parser.error("--annotation cần là tên tệp .json")

    records = read_records(args.raw)
    extract_images(args.imgs_zip, args.out_root / "images", records)
    ann_path = args.out_root / args.annotation
    with open(ann_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(records, f, ensure_ascii=False)
    report = {
        "source": {"reid_raw.json": sha256_file(args.raw), "imgs.zip": sha256_file(args.imgs_zip)},
        "split": "official CUHK-PEDES train/test; val dropped",
        "counts": {s: dict(zip(("ids", "images", "captions"), counts(records, s))) for s in EXPECTED},
        "captions_per_image": {
            str(k): v for k, v in sorted(Counter(len(r["captions"]) for r in records).items())
        },
        "annotation_file": args.annotation,
        "annotation_sha256": sha256_file(ann_path),
    }
    with open(args.out_root / "prepare_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["counts"], indent=2))
    print(f"data root: {args.out_root.resolve()}  (annotation_file: {args.annotation})")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
