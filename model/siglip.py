"""mSigLIP và SigLIP 2 FixRes. Ảnh dùng MAP pooling, câu lấy vị trí cuối.

Để có đặc trưng cục bộ cho LA và NTA, mỗi patch đi qua MAP riêng,
mỗi token chữ đi qua cùng lớp chiếu với đặc trưng toàn câu.
"""

import inspect
import os
import unicodedata
import zlib

import torch
import torch.nn.functional as F
from torch import nn

from datasets.tokenization import Encoder, TextFormat
from utils.iotools import derive_seed, sha256_file
from utils.options import SIGLIP2_PRETRAIN, SIGLIP_PRETRAIN, SIGLIP_TEXT_LENGTH

SIGLIP_REVISION = "8952a4eafcde3cb7ab46b1dd629b33f8784ca9c6"
SIGLIP_FILES = {  # file -> SHA256 at SIGLIP_REVISION (None: small JSON, presence checked)
    "model.safetensors": "00df88d823790b34a4d2d0047803ffabd47497ae724fd6659b1533dd793255be",
    "spiece.model": "ef78f86560d809067d12bac6c09f19a462cb3af3f54d2b8acbba26e1433125d6",
    "config.json": None,
    "tokenizer_config.json": None,
    "special_tokens_map.json": None,
}
SIGLIP2_REVISION = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
SIGLIP2_FILES = {  # model digest from upstream LFS metadata; all other files verified against downloaded bytes
    "model.safetensors": "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863",
    "tokenizer.model": "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2",
    "config.json": "7b5aedcb8893e31376e129c1ffd7a5392f1a806dbc793ce53eda220c2ec59edf",
    "tokenizer_config.json": "14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
    "preprocessor_config.json": "d14ba2ee3fd816f3de8abaddc31953565128eaf37c73ad4bed32101a98465aff",
}
SIGLIP_MEAN = SIGLIP_STD = (0.5, 0.5, 0.5)
EOS_ID, UNK_ID = 1, 2
TINY = "random:tiny-siglip"
TINY2 = "random:tiny-siglip2"
TINY_VOCAB = 1000
SIGLIP2_PAD_ID, SIGLIP2_EOS_ID, SIGLIP2_BOS_ID, SIGLIP2_UNK_ID = 0, 1, 2, 3
# The pinned Gemma tokenizer marks 0..216 and 255968..255999 as special; draw from ordinary tokens only.
SIGLIP2_REPLACE_LOW, SIGLIP2_REPLACE_HIGH = 217, 255968


def siglip_format(vocab_rows: int) -> TextFormat:
    return TextFormat("siglip", SIGLIP_TEXT_LENGTH, 0, EOS_ID, UNK_ID, UNK_ID + 1, vocab_rows)


def siglip2_format(vocab_rows: int) -> TextFormat:
    if vocab_rows <= SIGLIP2_REPLACE_LOW:
        raise ValueError("SigLIP 2 needs ordinary vocabulary rows after the special-token prefix")
    return TextFormat(
        "siglip2",
        SIGLIP_TEXT_LENGTH,
        0,
        SIGLIP2_EOS_ID,
        SIGLIP2_UNK_ID,
        SIGLIP2_REPLACE_LOW,
        min(vocab_rows, SIGLIP2_REPLACE_HIGH),
        pad_id=SIGLIP2_PAD_ID,
    )


def _snapshot_spec(pretrain: str):
    if pretrain == SIGLIP_PRETRAIN:
        return SIGLIP_REVISION, SIGLIP_FILES
    if pretrain == SIGLIP2_PRETRAIN:
        return SIGLIP2_REVISION, SIGLIP2_FILES
    raise ValueError(f"unsupported SigLIP pretrained model: {pretrain}")


def verify_snapshot(path: str, pretrain: str = SIGLIP_PRETRAIN):
    """Kiểm tra trọng số và từ điển của backbone."""
    revision, files = _snapshot_spec(pretrain)
    for name, digest in files.items():
        f = os.path.join(path, name)
        if not os.path.isfile(f):
            raise FileNotFoundError(f"{path} lacks {name} of {pretrain}")
        if digest and sha256_file(f) != digest:
            raise ValueError(f"{f}: SHA256 differs from {pretrain}@{revision[:12]}")


def ensure_siglip(
    weights_path: str = "", cache: str = "~/.cache/clip", pretrain: str = SIGLIP_PRETRAIN
) -> str:
    """Folder holding the verified snapshot: `weights_path` if given (e.g. an attached Kaggle dataset with all
    snapshot files: five for mSigLIP, six for SigLIP 2), else download the selected pinned revision into `cache`.
    The default keeps the original mSigLIP API; SigLIP 2 requires pretrain=SIGLIP2_PRETRAIN."""
    revision, files = _snapshot_spec(pretrain)
    if weights_path:
        verify_snapshot(weights_path, pretrain)
        return weights_path
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        pretrain, revision=revision, cache_dir=os.path.expanduser(cache), allow_patterns=list(files)
    )
    verify_snapshot(path, pretrain)
    return path


class SiglipBackbone(nn.Module):
    """Vision and text towers of a SiglipModel (its sigmoid-loss logit scale/bias are not used)."""

    def __init__(self, siglip_model):
        super().__init__()
        if "interpolate_pos_encoding" not in inspect.signature(siglip_model.vision_model.forward).parameters:
            raise RuntimeError(
                "this transformers version cannot interpolate SigLIP position embeddings; upgrade it"
            )
        self.vision_model = siglip_model.vision_model
        self.text_model = siglip_model.text_model
        text_cfg = siglip_model.config.text_config
        self.embed_dim = getattr(text_cfg, "projection_size", None) or text_cfg.hidden_size

    @property
    def vocab_rows(self) -> int:
        return self.text_model.embeddings.token_embedding.num_embeddings

    def dense_image(self, patches: torch.Tensor) -> torch.Tensor:
        """MAP head applied to every patch on its own: softmax over a single key is 1, so attention = out_proj(v)."""
        head = self.vision_model.head
        attn = head.attention
        d = attn.embed_dim
        x = attn.out_proj(F.linear(patches, attn.in_proj_weight[2 * d :], attn.in_proj_bias[2 * d :]))
        return x + head.mlp(head.layernorm(x))

    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(global [B, D] = MAP-pooled embedding, dense patch features [B, N, D])."""
        out = self.vision_model(pixel_values=images, interpolate_pos_encoding=True)
        return out.pooler_output, self.dense_image(out.last_hidden_state)

    def encode_text(self, caption_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(global [B, D] = head(last position), dense token features [B, 64, D]); no attention mask, as pretrained.

        SigLIP 2 uses PAD=0, mSigLIP uses PAD=EOS=1. Both include padding positions in attention and pool the
        last position; only LA/NTA mask out padding and EOS, using the backbone-specific TextFormat.
        """
        if caption_ids.shape[-1] != SIGLIP_TEXT_LENGTH:
            raise ValueError(
                f"captions must be padded to {SIGLIP_TEXT_LENGTH} positions, got {caption_ids.shape[-1]}"
            )
        tokens = self.text_model.head(self.text_model(input_ids=caption_ids).last_hidden_state)
        return tokens[:, -1], tokens


def make_tiny_siglip(seed: int = 0):
    """Small random SiglipModel with the real layout (64 text positions, patch 16), for CPU tests only."""
    from transformers import SiglipConfig, SiglipModel

    cfg = SiglipConfig(
        text_config={
            "vocab_size": TINY_VOCAB,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "max_position_embeddings": SIGLIP_TEXT_LENGTH,
            "projection_size": 32,
        },
        vision_config={
            "image_size": 32,
            "patch_size": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "tiny_siglip"))
        return SiglipModel(cfg)


def tiny_encoder(caption: str) -> list[int]:
    """Word-hash tokenizer for the tiny random test model (no SentencePiece file needed)."""
    words = "".join(c if c.isalnum() else " " for c in caption.lower()).split()
    return [UNK_ID + 1 + zlib.crc32(w.encode("utf-8")) % (TINY_VOCAB - UNK_ID - 1) for w in words]


def normalize_gemma_text(caption: str) -> str:
    """Gemma giữ nguyên dấu tổ hợp và có token riêng cho khoảng trắng lặp."""
    text = unicodedata.normalize("NFC", caption).lower()
    return " ".join(text.split())


def tiny_siglip2_encoder(caption: str) -> list[int]:
    words = normalize_gemma_text(caption).split()
    return [
        SIGLIP2_REPLACE_LOW + zlib.crc32(w.encode("utf-8")) % (TINY_VOCAB - SIGLIP2_REPLACE_LOW)
        for w in words
    ]


def sentencepiece_encoder(snapshot: str, vocab_rows: int) -> Encoder:
    """Caption -> SentencePiece content ids of the pinned mSigLIP tokenizer (no </s>)."""
    from transformers import SiglipTokenizer

    tokenizer = SiglipTokenizer.from_pretrained(snapshot)
    tokenizer.model_max_length = (
        10**6
    )  # untruncated ids here; TextFormat.encode cuts to 63 (no spurious warning)

    def encode(caption: str) -> list[int]:
        ids = tokenizer(caption, add_special_tokens=False)["input_ids"]
        bad = [
            i for i in ids if i >= vocab_rows or i < UNK_ID
        ]  # padding/</s>/sentinels never belong to content
        if bad:
            raise ValueError(
                f"caption produced ids {bad[:5]} outside the content vocabulary: {caption[:60]!r}"
            )
        return ids

    return encode


def gemma_encoder(snapshot: str, vocab_rows: int) -> Encoder:
    """Lowercased caption -> Gemma content ids, retaining punctuation and excluding structural specials.

    Use the small pinned tokenizer.model with the slow Gemma tokenizer; tokenizer.json is not required.
    UNK can represent unknown source text and serves as NTA's mask, but PAD/EOS/BOS/chat tokens cannot be content.
    """
    from transformers import GemmaTokenizer

    tokenizer = GemmaTokenizer.from_pretrained(snapshot)
    tokenizer.model_max_length = 10**6
    if (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id) != (
        0,
        1,
        2,
        3,
    ):
        raise ValueError("SigLIP 2 tokenizer has unexpected PAD/EOS/BOS/UNK ids")
    special = set(tokenizer.all_special_ids)
    if any(SIGLIP2_REPLACE_LOW <= i < min(vocab_rows, SIGLIP2_REPLACE_HIGH) for i in special):
        raise ValueError("SigLIP 2 replacement interval contains a special token")

    def encode(caption: str) -> list[int]:
        text = normalize_gemma_text(caption)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        bad = [i for i in ids if i < 0 or i >= vocab_rows or (i in special and i != SIGLIP2_UNK_ID)]
        if bad:
            raise ValueError(f"caption produced structural/out-of-vocabulary ids {bad[:5]}: {caption[:60]!r}")
        return ids

    return encode


def build_siglip(pretrain: str, weights_path: str = "", cache: str = "~/.cache/clip"):
    if pretrain in {TINY, TINY2}:
        backbone = SiglipBackbone(make_tiny_siglip()).float()
        if pretrain == TINY2:
            return backbone, siglip2_format(backbone.vocab_rows), tiny_siglip2_encoder
        return backbone, siglip_format(backbone.vocab_rows), tiny_encoder
    from transformers import SiglipModel

    snapshot = ensure_siglip(weights_path, cache, pretrain)
    backbone = SiglipBackbone(SiglipModel.from_pretrained(snapshot)).float()
    rows = backbone.vocab_rows
    if pretrain == SIGLIP2_PRETRAIN:
        return backbone, siglip2_format(rows), gemma_encoder(snapshot, rows)
    return backbone, siglip_format(rows), sentencepiece_encoder(snapshot, rows)
