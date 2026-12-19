"""LA token selection (model.la_select_ratio): RDE-TSE style top-k by last-layer attention."""

import torch

from model.backbone import make_tiny_clip
from model.build import ViLNM, last_block_attention, top_fraction_mask
from utils.options import load_config

EOT = 49407


def _ids(lengths, context=77):
    ids = torch.zeros(len(lengths), context, dtype=torch.long)
    for row, n in enumerate(lengths):
        ids[row, 0] = 49406
        ids[row, 1 : n + 1] = torch.arange(1, n + 1) + 100
        ids[row, n + 1] = EOT
    return ids


def _model(ratio):
    torch.manual_seed(0)
    return ViLNM(make_tiny_clip(), num_classes=5, la_hidden=8, la_dim=16, la_select_ratio=ratio).eval()


def test_top_fraction_mask_keeps_k_allowed():
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.7], [0.4, 0.3, 0.2, 0.1]])
    allowed = torch.tensor([[True, True, True, False], [True, False, False, False]])
    picked = top_fraction_mask(scores, allowed, 2)
    assert picked.tolist() == [[False, True, True, False], [True, False, False, False]]


def test_ratio_one_keeps_all_tokens():
    base = load_config(raw={})
    same = load_config(raw={"model": {"la_select_ratio": 1.0}})
    assert base == same
    assert load_config(raw={"model": {"la_select_ratio": 0.3}}) != base
    model = _model(1.0)
    assert not model._block_inputs and model.la_select_ratio == 1.0
    patches = torch.randn(2, 8, 32)
    assert model.image_local_mask(patches).all()


def test_selection_counts_and_subset():
    model = _model(0.3)
    images, ids = torch.randn(2, 3, 64, 32), _ids([3, 40])
    with torch.no_grad():
        _, patches = model._image_towers(images)
        img_mask = model.image_local_mask(patches)
        model._text_towers(ids)
        txt_mask = model.text_local_mask(ids)
    assert img_mask.sum(1).tolist() == [max(1, int(8 * 0.3))] * 2
    content = model.text_format.content_mask(ids)
    assert not (txt_mask & ~content).any()
    assert txt_mask.sum(1).tolist() == [3, int(75 * 0.3)]  # short caption keeps all its content tokens
    assert not model._block_inputs  # stored inputs are consumed


def test_attention_matches_block_and_forward_backward():
    model = _model(0.3).train()
    images, ids = torch.randn(4, 3, 64, 32), _ids([5, 9, 12, 20])
    out = model(images, ids)
    loss = out["i_local"].sum() + out["t_local"].sum()
    loss.backward()
    assert model.visual_la.fc.weight.grad is not None
    block = model.base_model.visual.transformer.resblocks[-1]
    x = torch.randn(9, 2, 64)
    attn = last_block_attention(block, x)
    assert attn.shape == (2, 9, 9) and torch.allclose(attn.sum(-1), torch.ones(2, 9), atol=1e-5)
