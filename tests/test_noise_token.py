"""Kiểm tra trực tiếp cách chấm điểm NTA và cập nhật theo vị trí token gốc."""

import torch

from datasets.nta_state import NTACache
from model.nta import compute_raw_noise, selection_probs


def test_noise_is_one_minus_best_patch_cosine():
    tokens = torch.tensor([[[2.0, 0.0], [0.0, 4.0], [-1.0, 0.0]]], requires_grad=True)
    patches = torch.tensor([[[5.0, 0.0], [3.0, 4.0]]])
    raw = compute_raw_noise(tokens, patches)
    assert not raw.requires_grad
    torch.testing.assert_close(raw, torch.tensor([[0.0, 0.2, 1.6]]))
    centered, q = selection_probs(raw[0], 0.2)
    torch.testing.assert_close(centered, torch.tensor([-0.4, -0.2, 1.2]))
    torch.testing.assert_close(q, torch.tensor([0.0, 0.0, 1.0]))


def test_cache_keeps_original_positions_after_deletion_and_masking():
    cache = NTACache(1, 3)
    cache.read_raw[0] = torch.tensor([0.1, 0.2, 0.3])
    cache.read_last.fill_(1)
    cache.begin_epoch()
    # Token 0 bị xóa, token 1 bị che, chỉ token 2 còn nguyên và nằm giữa các token đặc biệt.
    cache.observe(
        torch.tensor([0]),
        torch.tensor([[-1, 1, 2, -1]]),
        torch.tensor([[False, False, True, False]]),
        torch.tensor([[0.9, 0.9, 0.6, 0.9]]),
        epoch=2,
    )
    torch.testing.assert_close(cache.read_raw[0], torch.tensor([0.1, 0.2, 0.3]))
    cache.end_epoch()
    torch.testing.assert_close(cache.read_raw[0], torch.tensor([0.1, 0.2, 0.6]))
    assert cache.read_last[0].tolist() == [1, 1, 2]
