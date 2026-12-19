"""Nạp CLIP ViT-B/16 và kiểm tra trọng số trước khi huấn luyện."""

import os

import torch

from model.clip.clip_model import (
    _MODELS,
    CLIP,
    _download,
    build_CLIP_from_openai_pretrained,
)
from utils.iotools import derive_seed, sha256_file

TINY = "random:tiny"


def expected_sha256(name: str) -> str:
    return _MODELS[name].split("/")[-2]


def ensure_weights(name: str, weights_path: str = "", clip_cache: str = "~/.cache/clip") -> str:
    """Path of the verified OpenAI checkpoint for `name` (download once into clip_cache if needed)."""
    expected = expected_sha256(name)
    if weights_path:
        actual = sha256_file(weights_path)
        if actual != expected:
            raise ValueError(f"{weights_path}: SHA256 {actual} != expected {expected} for {name}")
        return weights_path
    return _download(_MODELS[name], os.path.expanduser(clip_cache))  # verifies SHA256 itself


def make_tiny_clip(img_size: tuple[int, int] = (64, 32), stride: int = 16, seed: int = 0) -> CLIP:
    """Small random CLIP with the real vocabulary, for CPU tests only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "tiny_clip"))
        return CLIP(
            embed_dim=32,
            image_resolution=img_size,
            vision_layers=2,
            vision_width=64,
            vision_patch_size=16,
            stride_size=stride,
            context_length=77,
            vocab_size=49408,
            transformer_width=64,
            transformer_heads=1,
            transformer_layers=2,
        )


def build_clip(
    pretrain: str, img_size, stride: int, weights_path: str = "", clip_cache: str = "~/.cache/clip"
) -> CLIP:
    if pretrain == TINY:
        return make_tiny_clip(tuple(img_size), stride).float()
    path = ensure_weights(pretrain, weights_path, clip_cache)
    model, _ = build_CLIP_from_openai_pretrained(path, tuple(img_size), stride)
    return model.float()
