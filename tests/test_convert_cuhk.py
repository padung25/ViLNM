"""CUHK-PEDES parquet -> repo layout + Kaggle bundle, on a synthetic parquet with the Hugging Face schema."""

import io
import json
import os
import zipfile

import pytest
from PIL import Image

from datasets.bases import QueryDataset, TrainDataset
from datasets.preprocessing import TrainTransform
from datasets.vn3k import load_vn3k
from scripts import convert_cuhk_pedes as conv
from utils.iotools import sha256_file

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _image(color, fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (128, 384), color).save(buf, fmt)
    return buf.getvalue()


def write_shards(folder, people, shared=None):
    """people: {name_prefix: n_images}. Each person gets a pool of 2 captions per image (identity-level text,
    as in the Hugging Face copy). shared=(fileA, fileB) gives two people one byte-identical image."""
    rows = []
    for k, (prefix, n) in enumerate(people.items()):
        pool = [f"person {prefix} caption {j} wearing a red shirt" for j in range(2 * n)]
        for i in range(n):
            rows.append(
                {
                    "image": {"bytes": _image((k * 20, i * 30, 7)), "path": None},
                    "text": pool,
                    "filename": f"{prefix}_{i}.png",
                }
            )
    if shared:
        a, b = (next(r for r in rows if r["filename"] == f) for f in shared)
        b["image"] = dict(a["image"])
    os.makedirs(folder, exist_ok=True)
    half = len(rows) // 2
    for idx, chunk in enumerate((rows[:half], rows[half:])):
        pq.write_table(pa.Table.from_pylist(chunk), os.path.join(folder, f"train-0000{idx}-of-00002.parquet"))
    return rows


PEOPLE = {"a": 2, "b": 3, "c": 4, "d": 2, "e": 1, "f": 2}


def test_assign_captions_splits_the_pool_in_order():
    assert conv.assign_captions(4, list("abcdefgh")) == [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]
    assert conv.assign_captions(2, list("abcde")) == [["a", "b", "c"], ["d", "e"]]
    assert conv.assign_captions(1, list("abc")) == [["a", "b", "c"]]
    assert conv.assign_captions(3, list("ab")) == [["a"], ["b"], ["a"]]
    with pytest.raises(ValueError):
        conv.assign_captions(0, ["a"])


def test_identity_from_caption_pool_and_exact_holdout(tmp_path):
    write_shards(str(tmp_path / "pq"), PEOPLE)
    _, records, report = conv.convert(str(tmp_path / "pq"), n_test=2, seed=1)
    assert report["counts"]["identities"] == len(PEOPLE)
    assert report["counts"]["test"]["ids"] == 2 and report["counts"]["train"]["ids"] == 4
    by_name = {r["file_path"]: r for r in records}
    assert len({by_name[f"c_{i}.png"]["id"] for i in range(4)}) == 1  # one identity per caption pool
    assert by_name["c_1.png"]["captions"] == [
        "person c caption 2 wearing a red shirt",
        "person c caption 3 wearing a red shirt",
    ]
    pooled = [c for r in records for c in r["captions"]]
    assert (
        len(pooled) == len(set(pooled)) == sum(2 * n for n in PEOPLE.values())
    )  # every caption exactly once
    again = conv.convert(str(tmp_path / "pq"), n_test=2, seed=1)[1]
    assert again == records  # deterministic


def test_identities_sharing_an_image_stay_in_one_split(tmp_path):
    write_shards(str(tmp_path / "pq"), PEOPLE, shared=("a_0.png", "d_1.png"))
    for seed in range(1, 8):
        _, records, report = conv.convert(str(tmp_path / "pq"), n_test=2, seed=seed)
        split = {r["file_path"]: r["split"] for r in records}
        assert split["a_0.png"] == split["d_1.png"]
        assert len(report["duplicates"]["cross_identity"]) == 1


def test_rejects_unsafe_names_and_wrong_formats(tmp_path):
    rows = write_shards(str(tmp_path / "ok"), {"a": 1, "b": 1})
    bad = [dict(r) for r in rows]
    bad[0]["filename"] = "../escape.png"
    os.makedirs(tmp_path / "bad")
    pq.write_table(pa.Table.from_pylist(bad), str(tmp_path / "bad" / "train-00000-of-00001.parquet"))
    with pytest.raises(ValueError, match="unsafe"):
        conv.convert(str(tmp_path / "bad"), n_test=1, seed=1)
    wrong = [dict(r) for r in rows]
    wrong[0]["image"] = {"bytes": _image((1, 2, 3), "JPEG"), "path": None}
    os.makedirs(tmp_path / "wrong")
    pq.write_table(pa.Table.from_pylist(wrong), str(tmp_path / "wrong" / "train-00000-of-00001.parquet"))
    with pytest.raises(ValueError, match="JPEG bytes"):
        conv.convert(str(tmp_path / "wrong"), n_test=1, seed=1)


def test_end_to_end_layout_loader_and_kaggle_bundle(tmp_path):
    write_shards(str(tmp_path / "pq"), PEOPLE)
    out, bundle = str(tmp_path / "data_cuhk"), str(tmp_path / "bundle")
    argv = [
        "--parquet-dir",
        str(tmp_path / "pq"),
        "--out-root",
        out,
        "--bundle-dir",
        bundle,
        "--test-ids",
        "2",
    ]
    report = conv.main(argv)
    ann = report["annotation_file"]
    assert ann == "cuhkpedes_holdout2_s1.json"

    data = load_vn3k(out, ann)  # the unchanged training/evaluation loader accepts it
    assert data.num_train_ids == 4 and len(data.query_ids) == report["counts"]["test"]["captions"]
    assert len(data.gallery_paths) == report["counts"]["test"]["images"]
    TrainDataset(data.train, TrainTransform((384, 128)), 77, seed=1)
    QueryDataset(data.query_captions, data.query_ids)

    with open(os.path.join(bundle, "MANIFEST.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["kind"] == "data"
    assert sorted(os.listdir(bundle)) == sorted(["MANIFEST.json", "images.zip", ann, conv.REPORT])
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(os.path.join(bundle, "images.zip")) as z:
        z.extractall(extracted)
    for name in (ann, conv.REPORT):
        os.replace(os.path.join(bundle, name), extracted / name)
    assert all(sha256_file(str(extracted / rel)) == digest for rel, digest in manifest["files"].items())
    assert sha256_file(str(extracted / ann)) == report["annotation_sha256"]

    with pytest.raises(FileExistsError):
        conv.main(argv)
    conv.main(argv + ["--overwrite"])


def test_refuses_to_replace_a_folder_it_did_not_write(tmp_path):
    write_shards(str(tmp_path / "pq"), PEOPLE)
    foreign = tmp_path / "data_cuhk"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("not ours")
    with pytest.raises(ValueError, match="refusing to replace"):
        conv.main(
            [
                "--parquet-dir",
                str(tmp_path / "pq"),
                "--out-root",
                str(foreign),
                "--bundle-dir",
                str(tmp_path / "bundle"),
                "--test-ids",
                "2",
                "--overwrite",
            ]
        )
    assert (foreign / "keep.txt").read_text() == "not ours"


def test_official_split_keeps_only_train_and_test(tmp_path, monkeypatch):
    from scripts import prepare_cuhk_official as official

    monkeypatch.setattr(official, "EXPECTED", {"train": (1, 1, 2), "test": (1, 1, 2)})
    raw = tmp_path / "reid_raw.json"
    images = tmp_path / "imgs.zip"
    out = tmp_path / "official"
    rows = []
    with zipfile.ZipFile(images, "w") as archive:
        for pid, split in enumerate(["train", "val", "test"]):
            name = f"person/{pid}.png"
            archive.writestr("imgs/" + name, _image((pid, 3, 7)))
            rows.append({"id": pid, "split": split, "file_path": name, "captions": ["áo xanh", "giày đỏ"]})
    raw.write_text(json.dumps(rows), encoding="utf-8")
    official.main(["--raw", str(raw), "--imgs-zip", str(images), "--out-root", str(out)])
    data = load_vn3k(str(out), "cuhkpedes_official.json")
    assert data.num_train_ids == 1 and data.gallery_ids == [2]
    assert (out / "images/person/0.png").read_bytes() == _image((0, 3, 7))
    assert not (out / "images/person/1.png").exists()
