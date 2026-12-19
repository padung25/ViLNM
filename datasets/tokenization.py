"""Đóng gói câu theo từng tokenizer.

CLIP chỉ lấy các vị trí giữa SOT và EOT vì mã 0 có thể là token hợp lệ.
mSigLIP đệm bằng EOS, còn SigLIP 2 đệm bằng PAD sau EOS.
"""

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
    """All BPE content ids of a caption (no SOT/EOT, no truncation)."""
    return get_tokenizer().encode(caption)


def encode_content(caption: str, text_length: int = 77) -> list[int]:
    """Content ids truncated to text_length - 2 so SOT and EOT always fit."""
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
    """Index of EOT per row. EOT (49407) is the largest id, so argmax finds it even when content holds id 0."""
    return caption_ids.argmax(dim=-1)


def content_mask(caption_ids: torch.Tensor) -> torch.Tensor:
    """[B, L] bool: positions strictly between SOT (position 0) and EOT."""
    eot = eot_positions(caption_ids)
    pos = torch.arange(caption_ids.shape[-1], device=caption_ids.device).unsqueeze(0)
    return (pos > 0) & (pos < eot.unsqueeze(1))


@dataclass(frozen=True)
class TextFormat:
    kind: str  # "clip" | "siglip" (mSigLIP) | "siglip2" (Gemma)
    length: int  # positions per caption
    content_start: int  # index of the first content token (CLIP 1, after SOT; mSigLIP 0)
    eos_id: int  # CLIP EOT; mSigLIP </s>, which is also the padding id
    mask_id: int  # NTA [MASK] stand-in
    replace_low: int  # NTA random replacements are drawn uniformly from [replace_low, replace_high)
    replace_high: int
    pad_id: int | None = None  # None preserves mSigLIP's EOS-as-padding layout; SigLIP 2 uses 0

    @property
    def max_content(self) -> int:
        return self.length - self.content_start - 1

    def encode(self, encoder: Encoder, caption: str) -> list[int]:
        """Content ids truncated so the closing EOT/</s> always fits."""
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
        """[B, L] bool: content positions (never special tokens or padding)."""
        if self.kind == "clip":
            return content_mask(caption_ids)
        eos = (caption_ids == self.eos_id).int().argmax(dim=-1)  # first </s>; content never holds it
        pos = torch.arange(caption_ids.shape[-1], device=caption_ids.device).unsqueeze(0)
        return pos < eos.unsqueeze(1)

    def global_positions(self, caption_ids: torch.Tensor) -> torch.Tensor:
        """[B] index of the token that carries the sentence embedding."""
        if self.kind == "clip":
            return eot_positions(caption_ids)
        return torch.full(
            (caption_ids.shape[0],), self.length - 1, dtype=torch.long, device=caption_ids.device
        )


def clip_format(text_length: int = 77) -> TextFormat:
    return TextFormat("clip", text_length, 1, EOT_ID, MASK_ID, 0, MASK_ID)


def clip_encoder(caption: str) -> list[int]:
    """CLIP BPE content ids, untruncated (TextFormat.encode truncates)."""
    return encode_full(caption)
