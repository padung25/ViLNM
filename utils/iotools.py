"""Các hàm nhỏ dùng chung khi đọc dữ liệu, nạp trọng số và lưu kết quả."""

import hashlib
import json


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def derive_seed(*parts):
    """Cùng seed, epoch và chỉ số mẫu thì dùng cùng phép biến đổi."""
    text = ":".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def sha256_file(path):
    """Kiểm tra tệp trọng số tải về và tệp dữ liệu CUHK-PEDES."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
