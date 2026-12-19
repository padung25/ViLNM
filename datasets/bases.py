"""Đọc mẫu train theo epoch. Gallery và query luôn dùng dữ liệu test nguyên vẹn."""

import random

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from datasets.preprocessing import TrainTransform
from datasets.tokenization import Encoder, TextFormat, clip_encoder, clip_format
from datasets.vn3k import TrainSample
from model.nta import NTAParams, eliminate
from utils.iotools import derive_seed

Text = int | TextFormat  # Số nguyên là độ dài câu khi dùng CLIP.


def read_image(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def resolve_text(text: Text, encode: Encoder | None = None) -> tuple[TextFormat, Encoder]:
    if isinstance(text, TextFormat):
        if encode is None:
            raise ValueError("a TextFormat needs the caption encoder of its backbone")
        return text, encode
    return clip_format(text), encode or clip_encoder


def encode_all(captions: list[str], text: Text = 77, encode: Encoder | None = None) -> list[list[int]]:
    """Content ids per caption, truncated to the format's limit (the encoder runs in the main process only)."""
    fmt, encode = resolve_text(text, encode)
    content = [fmt.encode(encode, c) for c in captions]
    empty = [i for i, c in enumerate(content) if not c]
    if empty:
        raise ValueError(f"{len(empty)} captions have no content tokens, e.g. index {empty[0]}")
    return content


class TrainDataset(Dataset):
    """One item per (image, caption) pair. NTA elimination is applied from epoch 2 when `nta` is given."""

    def __init__(
        self,
        samples: list[TrainSample],
        transform: TrainTransform,
        text: Text,
        seed: int,
        nta: NTAParams | None = None,
        encode: Encoder | None = None,
    ):
        self.samples = samples
        self.transform = transform
        self.fmt, encode = resolve_text(
            text, encode
        )  # the encoder itself is not kept (workers pickle the dataset)
        self.text_length = self.fmt.length
        self.seed = seed
        self.nta = nta
        self.content = encode_all([s.caption for s in samples], self.fmt, encode)
        self.epoch = 1
        self.read_raw = None
        self.read_last = None

    def set_epoch(
        self, epoch: int, read_raw: torch.Tensor | None = None, read_last: torch.Tensor | None = None
    ):
        """Call before building the epoch's DataLoader; workers see this snapshot for the whole epoch."""
        self.epoch = epoch
        self.read_raw, self.read_last = read_raw, read_last

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        s = self.samples[index]
        content = self.content[index]
        image = self.transform(read_image(s.img_path), derive_seed(self.seed, "image", self.epoch, index))
        if self.nta is not None and self.epoch >= 2:
            rng = random.Random(derive_seed(self.seed, "nta", self.epoch, index))
            new, orig, original = eliminate(
                content, self.read_raw[index], self.read_last[index], self.epoch, self.nta, rng
            )
        else:
            new, orig, original = content, list(range(len(content))), [True] * len(content)
        n, start = len(new), self.fmt.content_start
        orig_pos = torch.full((self.text_length,), -1, dtype=torch.long)
        is_original = torch.zeros(self.text_length, dtype=torch.bool)
        orig_pos[start : start + n] = torch.tensor(orig, dtype=torch.long)
        is_original[start : start + n] = torch.tensor(original, dtype=torch.bool)
        return {
            "images": image,
            "caption_ids": self.fmt.build_ids(new),
            "pids": s.pid,
            "index": index,
            "orig_pos": orig_pos,
            "is_original": is_original,
        }


class EpochPermutationSampler(Sampler):
    """Random permutation without replacement, seeded by (seed, epoch)."""

    def __init__(self, num_samples: int, seed: int, epoch: int):
        self.num_samples, self.seed, self.epoch = num_samples, seed, epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(derive_seed(self.seed, "sampler", self.epoch))
        return iter(torch.randperm(self.num_samples, generator=g).tolist())

    def __len__(self):
        return self.num_samples


class GalleryDataset(Dataset):
    def __init__(self, paths: list[str], ids: list[int], transform):
        self.paths, self.ids, self.transform = paths, ids, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.ids[index], self.transform(read_image(self.paths[index]))


class QueryDataset(Dataset):
    def __init__(self, captions: list[str], ids: list[int], text: Text = 77, encode: Encoder | None = None):
        self.ids = ids
        fmt, encode = resolve_text(text, encode)
        self.tokens = [fmt.build_ids(c) for c in encode_all(captions, fmt, encode)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.ids[index], self.tokens[index]
