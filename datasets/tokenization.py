from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import torch

from model.clip.simple_tokenizer import SimpleTokenizer

Encoder = Callable[[str], list[int]]
MASK_ID = 49405
SOT_ID = 49406
EOT_ID = 49407
VOCAB_SIZE = 49408


@lru_cache(maxsize=1)
def get_tokenizer() -> SimpleTokenizer:
    return SimpleTokenizer()


def encode_full(caption: str) -> list[int]:
    return get_tokenizer().encode(caption)


def encode_content(caption: str, text_length: int = 77) -> list[int]:
    # Chừa hai chỗ cho SOT và EOT.
    return encode_full(caption)[: text_length - 2]


def build_caption_ids(content: list[int], text_length: int = 77) -> torch.Tensor:
    if len(content) > text_length - 2:
        raise ValueError(f"content has {len(content)} tokens, max {text_length - 2}")
    ids = torch.zeros(text_length, dtype=torch.long)
    seq = [SOT_ID] + list(content) + [EOT_ID]
    ids[: len(seq)] = torch.tensor(seq, dtype=torch.long)
    return ids


def tokenize(caption: str, text_length: int = 77) -> torch.Tensor:
    return build_caption_ids(encode_content(caption, text_length), text_length)


def eot_positions(caption_ids: torch.Tensor) -> torch.Tensor:
    # EOT có ID lớn nhất trong từ điển CLIP.
    return caption_ids.argmax(dim=-1)


def content_mask(caption_ids: torch.Tensor) -> torch.Tensor:
    # Token 0 cũng có thể nằm trong câu nên phải dựa vào vị trí EOT để bỏ padding.
    eot = eot_positions(caption_ids)
    pos = torch.arange(caption_ids.shape[-1], device=caption_ids.device).unsqueeze(0)
    return (pos > 0) & (pos < eot.unsqueeze(1))


@dataclass(frozen=True)
class TextFormat:
    kind: str
    length: int
    content_start: int  # CLIP bắt đầu sau SOT, còn SigLIP bắt đầu từ vị trí 0.
    eos_id: int
    mask_id: int
    replace_low: int
    replace_high: int
    pad_id: int | None = None  # mSigLIP dùng EOS để đệm, SigLIP 2 dùng 0.

    @property
    def max_content(self) -> int:
        return self.length - self.content_start - 1

    def encode(self, encoder: Encoder, caption: str) -> list[int]:
        return encoder(caption)[: self.max_content]

    def build_ids(self, content: list[int]) -> torch.Tensor:
        if self.kind == "clip":
            return build_caption_ids(content, self.length)
        if len(content) > self.max_content:
            raise ValueError(f"content has {len(content)} tokens, max {self.max_content}")
        padding = self.eos_id if self.pad_id is None else self.pad_id
        ids = torch.full((self.length,), padding, dtype=torch.long)
        ids[: len(content)] = torch.tensor(list(content), dtype=torch.long)
        ids[len(content)] = self.eos_id
        return ids

    def content_mask(self, caption_ids: torch.Tensor) -> torch.Tensor:
        if self.kind == "clip":
            return content_mask(caption_ids)
        eos = (caption_ids == self.eos_id).int().argmax(dim=-1)
        pos = torch.arange(caption_ids.shape[-1], device=caption_ids.device).unsqueeze(0)
        return pos < eos.unsqueeze(1)

    def global_positions(self, caption_ids: torch.Tensor) -> torch.Tensor:
        if self.kind == "clip":
            return eot_positions(caption_ids)
        return torch.full(
            (caption_ids.shape[0],), self.length - 1, dtype=torch.long, device=caption_ids.device
        )


def clip_format(text_length: int = 77) -> TextFormat:
    return TextFormat("clip", text_length, 1, EOT_ID, MASK_ID, 0, MASK_ID)


def clip_encoder(caption: str) -> list[int]:
    return encode_full(caption)
