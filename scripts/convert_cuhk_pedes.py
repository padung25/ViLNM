"""Chuyển bản parquet CUHK-PEDES chỉ có train sang định dạng của loader.

Mỗi nhóm ảnh dùng chung một danh sách câu. Chia câu theo thứ tự ảnh rồi
tách một số ID để test. Chỉ so kết quả với các lần chạy cùng cách chia này.
Dùng prepare_cuhk_official.py nếu có reid_raw.json và imgs.zip.
"""

import argparse
import glob
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

if __package__:
    from ._bootstrap import REPO
else:
    from _bootstrap import REPO

from datasets.tokenization import encode_full
from datasets.vn3k import load_vn3k
from utils.iotools import derive_seed, save_json, sha256_file

REPORT = "cuhk_conversion_report.json"
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.(jpg|jpeg|png|bmp)$", re.IGNORECASE)
FORMATS = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "bmp": "BMP"}
MAX_CONTENT_TOKENS = 75


@dataclass(frozen=True)
class Row:
    filename: str
    captions: tuple[str, ...]
    data: bytes


def read_rows(parquet_dir: str) -> tuple[list[Row], list[str]]:
    import pyarrow.parquet as pq

    shards = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    if not shards:
        raise FileNotFoundError(f"no *.parquet in {parquet_dir}")
    rows = []
    for shard in shards:
        table = pq.read_table(shard, columns=["image", "text", "filename"])
        images = table.column("image").combine_chunks().field("bytes").to_pylist()
        for name, captions, data in zip(
            table.column("filename").to_pylist(), table.column("text").to_pylist(), images
        ):
            rows.append(Row(name, tuple(captions or ()), data or b""))
    return rows, shards


def validate_rows(rows: Sequence[Row]) -> Counter:
    """Kiểm tra tên tệp, định dạng ảnh và nội dung caption."""
    from PIL import Image

    names = Counter(r.filename for r in rows)
    repeated = [n for n, c in names.items() if c > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} file names occur more than once, e.g. {repeated[:3]}")
    unsafe = [r.filename for r in rows if not SAFE_NAME.match(r.filename or "")]
    if unsafe:
        raise ValueError(f"{len(unsafe)} unsafe file names, e.g. {unsafe[:3]}")
    formats = Counter()
    for r in rows:
        if not r.captions or any(not c.strip() for c in r.captions):
            raise ValueError(f"{r.filename}: empty caption list or empty caption")
        with Image.open(io.BytesIO(r.data)) as img:
            img.load()
            expected = FORMATS[r.filename.rsplit(".", 1)[-1].lower()]
            if img.format != expected:
                raise ValueError(f"{r.filename}: {img.format} bytes behind a .{expected.lower()} name")
            formats[img.format] += 1
    return formats


def group_identities(rows: Sequence[Row]) -> dict[int, list[Row]]:
    """Các ảnh có cùng danh sách caption được gán cùng ID."""
    pools = defaultdict(list)
    for row in rows:
        pools[row.captions].append(row)

    groups = list(pools.values())
    for members in groups:
        members.sort(key=lambda row: row.filename)
    groups.sort(key=lambda members: members[0].filename)
    return dict(enumerate(groups, start=1))


def duplicate_images(groups: dict[int, list[Row]]) -> dict[str, list[tuple[int, str]]]:
    """Tìm ảnh trùng nội dung kể cả khi khác tên tệp."""
    seen = defaultdict(list)
    for pid, members in groups.items():
        for r in members:
            seen[hashlib.sha256(r.data).hexdigest()].append((pid, r.filename))
    return {h: owners for h, owners in seen.items() if len(owners) > 1}


def linked_components(
    groups: dict[int, list[Row]], duplicates: dict[str, list[tuple[int, str]]]
) -> list[list[int]]:
    """Gom các ID có ảnh trùng để tránh chia cùng một ảnh vào cả train và test."""
    parent = {pid: pid for pid in groups}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for owners in duplicates.values():
        first = owners[0][0]
        for pid, _ in owners[1:]:
            parent[find(pid)] = find(first)
    components = defaultdict(list)
    for pid in groups:
        components[find(pid)].append(pid)
    return sorted((sorted(c) for c in components.values()), key=lambda c: c[0])


def choose_test_ids(components: list[list[int]], n_test: int, seed: int) -> set[int]:
    """Chọn đúng số ID test, giữ nguyên từng nhóm có ảnh trùng."""
    total = sum(len(c) for c in components)
    if not 0 < n_test < total:
        raise ValueError(f"--test-ids must be in 1..{total - 1}, got {n_test}")
    order = list(components)
    random.Random(derive_seed(seed, "cuhk_holdout")).shuffle(order)
    chosen: list[int] = []
    for comp in order:
        if len(chosen) + len(comp) <= n_test:
            chosen.extend(comp)
        if len(chosen) == n_test:
            return set(chosen)
    raise ValueError(
        f"could not hold out exactly {n_test} identities without splitting a duplicate component"
    )


def assign_captions(n_images: int, captions: Sequence[str]) -> list[list[str]]:
    """Chia lần lượt các câu cho từng ảnh, mỗi ảnh nhận ít nhất một câu."""
    if n_images < 1 or not captions:
        raise ValueError("need at least one image and one caption")
    out = [[] for _ in range(n_images)]
    if len(captions) >= n_images:
        for j, caption in enumerate(captions):
            out[j * n_images // len(captions)].append(caption)
    else:  # Nếu thiếu câu, dùng lại theo thứ tự ban đầu.
        for i in range(n_images):
            out[i].append(captions[i % len(captions)])
    return out


def build_records(groups: dict[int, list[Row]], test_ids: set[int]) -> list[dict]:
    records = []
    for pid, members in groups.items():
        split = "test" if pid in test_ids else "train"
        per_image = assign_captions(len(members), members[0].captions)
        for row, caps in zip(members, per_image):
            records.append({"id": pid, "file_path": row.filename, "split": split, "captions": caps})
    return records


def split_counts(records: Sequence[dict]) -> dict:
    out = {}
    for split in ("train", "test"):
        recs = [r for r in records if r["split"] == split]
        caps = [c for r in recs for c in r["captions"]]
        lengths = [len(encode_full(c)) for c in caps]
        if any(n == 0 for n in lengths):
            raise ValueError(f"{split}: a caption has no BPE content token")
        out[split] = {
            "ids": len({r["id"] for r in recs}),
            "images": len(recs),
            "captions": len(caps),
            "captions_over_75_tokens": sum(n > MAX_CONTENT_TOKENS for n in lengths),
        }
    return out


def _replace_dir(tmp: str, dest: str, marker: str, overwrite: bool):
    """Chỉ cho ghi đè thư mục có tệp đánh dấu của lần chuyển đổi trước."""
    if os.path.exists(dest):
        if not overwrite:
            raise FileExistsError(f"{dest} exists; pass --overwrite to replace it")
        if not os.path.isfile(os.path.join(dest, marker)):
            raise ValueError(
                f"refusing to replace {dest}: it has no {marker}, so this script did not write it"
            )
        shutil.rmtree(dest)
    os.replace(tmp, dest)


def write_data_root(
    out_root: str,
    rows: Sequence[Row],
    records: Sequence[dict],
    annotation: str,
    report: dict,
    overwrite: bool,
):
    parent = os.path.dirname(os.path.abspath(out_root))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".cuhk-data-", dir=parent)
    try:
        os.makedirs(os.path.join(tmp, "images"))
        for r in rows:
            with open(os.path.join(tmp, "images", r.filename), "wb") as f:
                f.write(r.data)
        with open(os.path.join(tmp, annotation), "w", encoding="utf-8", newline="\n") as f:
            json.dump(list(records), f, ensure_ascii=False)
        report["annotation_sha256"] = sha256_file(os.path.join(tmp, annotation))
        save_json(os.path.join(tmp, REPORT), report)
        _replace_dir(tmp, out_root, REPORT, overwrite)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def write_bundle(out_root: str, bundle_dir: str, annotation: str, overwrite: bool) -> dict:
    """Đóng gói ảnh và các tệp JSON cho Kaggle."""
    parent = os.path.dirname(os.path.abspath(bundle_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".cuhk-bundle-", dir=parent)
    try:
        files = {}
        names = sorted(os.listdir(os.path.join(out_root, "images")))
        # images are already compressed (JPEG/PNG); BMP is small: store without recompression
        with zipfile.ZipFile(os.path.join(tmp, "images.zip"), "w", zipfile.ZIP_STORED) as archive:
            for name in names:
                src = os.path.join(out_root, "images", name)
                archive.write(src, f"images/{name}")
                files[f"images/{name}"] = sha256_file(src)
        for name in (annotation, REPORT):
            shutil.copy2(os.path.join(out_root, name), os.path.join(tmp, name))
            files[name] = sha256_file(os.path.join(tmp, name))
        manifest = {"kind": "data", "dataset": "cuhk-pedes-holdout", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files}
        save_json(os.path.join(tmp, "MANIFEST.json"), manifest)
        _replace_dir(tmp, bundle_dir, "MANIFEST.json", overwrite)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def convert(parquet_dir: str, n_test: int, seed: int):
    """Tách tập và tổng hợp thống kê trước khi ghi ra đĩa."""
    rows, shards = read_rows(parquet_dir)
    formats = validate_rows(rows)
    groups = group_identities(rows)
    duplicates = duplicate_images(groups)
    components = linked_components(groups, duplicates)
    test_ids = choose_test_ids(components, n_test, seed)
    records = build_records(groups, test_ids)
    ratio = Counter(round(len(m[0].captions) / len(m), 2) for m in groups.values())
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "format": "Hugging Face parquet, columns image{bytes}, text, filename",
            "shards": {os.path.basename(s): sha256_file(s) for s in shards},
        },
        "notes": [
            "Source = official CUHK-PEDES TRAIN split only; identity inferred from the shared caption pool.",
            "The test split is held out from that train split: NOT the official test, not comparable with the paper.",
            "Each identity’s captions are assigned in order to images sorted by filename.",
            "Identities sharing a byte-identical image are kept in the same split (labels left unchanged).",
        ],
        "seed": seed,
        "test_ids_requested": n_test,
        "image_formats": dict(formats),
        "counts": {"rows": len(rows), "identities": len(groups), **split_counts(records)},
        "captions_per_image_in_pool": {str(k): v for k, v in sorted(ratio.items())},
        "duplicates": {
            "hashes_with_copies": len(duplicates),
            "cross_identity": [o for o in duplicates.values() if len({p for p, _ in o}) > 1],
        },
        "test_ids": sorted(test_ids),
    }
    return rows, records, report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--parquet-dir", default="CUHK-PEDES")
    parser.add_argument("--out-root", default="data_cuhk", help="local data root (images/ + annotation JSON)")
    parser.add_argument("--bundle-dir", default=os.path.join(REPO, "build", "kaggle_manual", "data_cuhk"))
    parser.add_argument("--test-ids", type=int, default=1000, help="identities held out as the test split")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--annotation", default="", help="default: cuhkpedes_holdout<N>_s<seed>.json")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace outputs previously written by this script"
    )
    parser.add_argument("--dry-run", action="store_true", help="read and validate only; write nothing")
    args = parser.parse_args(argv)
    annotation = args.annotation or f"cuhkpedes_holdout{args.test_ids}_s{args.seed}.json"
    if os.path.basename(annotation) != annotation or not annotation.endswith(".json"):
        parser.error("--annotation must be a plain *.json file name")

    rows, records, report = convert(args.parquet_dir, args.test_ids, args.seed)
    report["annotation_file"] = annotation
    print(
        json.dumps(
            {k: report[k] for k in ("counts", "image_formats", "captions_per_image_in_pool")}, indent=2
        )
    )
    print(
        f"byte-identical images: {report['duplicates']['hashes_with_copies']} hashes with copies, "
        f"{len(report['duplicates']['cross_identity'])} shared across identities"
    )
    if args.dry_run:
        print("dry run: nothing written")
        return report

    write_data_root(args.out_root, rows, records, annotation, report, args.overwrite)
    data = load_vn3k(args.out_root, annotation)  # the training/evaluation loader must accept the result
    print(
        f"loader check: {len(data.train)} train pairs, {data.num_train_ids} train ids, "
        f"{len(data.gallery_paths)} gallery images, {len(data.query_captions)} queries"
    )
    manifest = write_bundle(args.out_root, args.bundle_dir, annotation, args.overwrite)
    size = sum(os.path.getsize(os.path.join(args.bundle_dir, f)) for f in os.listdir(args.bundle_dir))
    print(f"data root: {os.path.abspath(args.out_root)}  (annotation_file: {annotation})")
    print(
        f"Kaggle upload folder: {os.path.abspath(args.bundle_dir)}  ({len(manifest['files'])} manifest entries, "
        f"{size / 2**20:.0f} MiB): upload every file inside it as one private dataset"
    )
    return report


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
