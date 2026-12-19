"""model.backbone = siglip: config switch, SentencePiece layout, tiny mSigLIP towers, NTA ids, training and evaluation."""

import random

import pytest
import torch
from conftest import tiny_config

from datasets.bases import QueryDataset, TrainDataset
from datasets.preprocessing import TrainTransform
from datasets.tokenization import (
    build_caption_ids,
    clip_encoder,
    clip_format,
    content_mask,
    encode_content,
)
from evaluate import evaluate_run
from model.build import build_model
from model.nta import NTAParams, eliminate
from model.objectives import compute_losses
from model.siglip import (
    TINY_VOCAB,
    UNK_ID,
    SiglipBackbone,
    make_tiny_siglip,
    siglip_format,
    tiny_encoder,
)
from solver.build import build_optimizer
from train import train
from utils.options import load_config

pytest.importorskip("transformers")

SIGLIP = [
    "model.backbone=siglip",
    "model.pretrain=random:tiny-siglip",
    "data.text_length=64",
    "model.freeze_token_embedding=true",
]

CLEAN = "description-level/vn3k_traocau_00.json"
ATTR20 = "attribute-level/vn3k_doimau_20.json"
DESC20 = "description-level/vn3k_traocau_20.json"


@pytest.mark.parametrize("annotation", [CLEAN, ATTR20, DESC20])
def test_msiglip_configs_switch_only_backbone_and_tokenizer(annotation):
    base = load_config()
    cfg = load_config(overrides=[
        f"data.annotation_file={annotation}",
        "model.backbone=siglip",
        "model.pretrain=google/siglip-base-patch16-256-multilingual",
        "model.freeze_token_embedding=true",
        "data.text_length=64",
    ])
    assert (cfg.model.backbone, cfg.model.pretrain, cfg.data.text_length) == (
        "siglip",
        "google/siglip-base-patch16-256-multilingual",
        64,
    )
    assert cfg.model.freeze_token_embedding
    assert (cfg.nta, cfg.loss, cfg.solver, cfg.eval) == (base.nta, base.loss, base.solver, base.eval)


def test_clip_format_is_the_original_layout():
    fmt, caption = clip_format(77), "người mặc áo phông màu xám nhạt, quần màu đen " * 5
    content = fmt.encode(clip_encoder, caption)
    assert content == encode_content(caption, 77)
    ids = fmt.build_ids(content)
    assert torch.equal(ids, build_caption_ids(content, 77))
    assert torch.equal(fmt.content_mask(ids.unsqueeze(0)), content_mask(ids.unsqueeze(0)))


def test_siglip_layout_pads_with_eos_and_pools_the_last_position():
    fmt = siglip_format(TINY_VOCAB)
    assert (fmt.length, fmt.max_content, fmt.content_start, fmt.mask_id) == (64, 63, 0, UNK_ID)
    ids = fmt.build_ids([10, 2, 30])
    assert ids[:5].tolist() == [10, 2, 30, 1, 1] and ids.shape == (64,) and int(ids[-1]) == 1
    assert fmt.content_mask(ids.unsqueeze(0))[0, :5].tolist() == [True, True, True, False, False]
    assert fmt.global_positions(ids.unsqueeze(0)).tolist() == [63]
    assert len(fmt.encode(lambda c: list(range(3, 103)), "x")) == 63
    with pytest.raises(ValueError):
        fmt.build_ids(list(range(3, 67)))


def test_dense_image_head_equals_the_map_head_on_a_single_patch():
    backbone = SiglipBackbone(make_tiny_siglip()).eval()
    patch = torch.randn(3, 1, 32)
    with torch.no_grad():
        assert torch.allclose(backbone.dense_image(patch)[:, 0], backbone.vision_model.head(patch), atol=1e-6)


def test_tiny_towers_shapes_and_text_global_is_the_model_pooler():
    backbone = SiglipBackbone(make_tiny_siglip()).eval()
    fmt = siglip_format(backbone.vocab_rows)
    ids = torch.stack([fmt.build_ids(tiny_encoder(f"người số {i} mặc áo đỏ")) for i in range(2)])
    with torch.no_grad():
        g_img, patches = backbone.encode_image(
            torch.randn(2, 3, 64, 32)
        )  # 4x2 grid from the 2x2 pretrained one
        g_txt, tokens = backbone.encode_text(ids)
        pooler = backbone.text_model(input_ids=ids).pooler_output
    assert g_img.shape == (2, 32) and patches.shape == (2, 8, 32) and tokens.shape == (2, 64, 32)
    assert torch.allclose(g_txt, pooler, atol=1e-6)
    with pytest.raises(ValueError, match="padded to 64"):
        backbone.encode_text(ids[:, :37])


def test_vilnm_forward_backward_and_frozen_token_embedding(tiny_vn3k, tmp_path):
    root, ann = tiny_vn3k
    cfg = tiny_config(root, ann, str(tmp_path), *SIGLIP)
    model = build_model(cfg, num_classes=3)
    assert model.text_format.kind == "siglip"
    ids = torch.stack(
        [model.text_format.build_ids(model.encode_caption(f"người số {i} đi giày đỏ")) for i in range(4)]
    )
    out = model(torch.randn(4, 3, 64, 32), ids)
    assert out["image_patches"].shape == (4, 8, 32) and out["text_tokens"].shape == (4, 64, 32)
    assert out["i_local"].shape == (4, 16) and out["i_global"].shape == (4, 32)
    losses = compute_losses(out, torch.tensor([0, 1, 2, 0]), 0.02, True, 0.1, 1.0)
    sum(losses.values()).backward()
    named = dict(model.named_parameters())
    assert not named["base_model.text_model.embeddings.token_embedding.weight"].requires_grad
    assert named["base_model.vision_model.embeddings.patch_embedding.weight"].grad.abs().sum() > 0
    assert named["base_model.text_model.head.weight"].grad.abs().sum() > 0
    groups = build_optimizer(model, cfg.solver).param_groups
    assert not any(
        p is named["base_model.text_model.embeddings.token_embedding.weight"]
        for g in groups
        for p in g["params"]
    )


def test_nta_uses_unk_as_mask_and_valid_replacement_ids():
    fmt = siglip_format(TINY_VOCAB)
    params = NTAParams(
        rate=0.9, mask_id=fmt.mask_id, replace_low=fmt.replace_low, replace_high=fmt.replace_high
    )
    content = list(range(3, 63))
    raw, last = torch.full((63,), 0.9), torch.full((63,), 1, dtype=torch.int32)
    raw[:30] = 0.0
    kinds = set()
    for seed in range(20):
        new, orig, original = eliminate(content, raw, last, 2, params, random.Random(seed))
        for tok, pos, keep in zip(new, orig, original):
            if not keep:
                kinds.add("mask" if tok == UNK_ID else "replace")
                assert tok == UNK_ID or fmt.replace_low <= tok < TINY_VOCAB
    assert kinds == {"mask", "replace"}


def test_dataset_places_content_from_position_zero(tiny_vn3k, tmp_path):
    from datasets.vn3k import load_vn3k

    root, ann = tiny_vn3k
    data = load_vn3k(root, ann)
    fmt = siglip_format(TINY_VOCAB)
    ds = TrainDataset(data.train, TrainTransform((64, 32)), fmt, seed=1, encode=tiny_encoder)
    item = ds[0]
    n = len(ds.content[0])
    assert item["caption_ids"][:n].tolist() == ds.content[0] and int(item["caption_ids"][n]) == 1
    assert item["orig_pos"][:n].tolist() == list(range(n)) and int(item["orig_pos"][n]) == -1
    q = QueryDataset(data.query_captions, data.query_ids, fmt, tiny_encoder)
    assert q[0][1].shape == (64,)
    with pytest.raises(ValueError, match="encoder"):
        QueryDataset(data.query_captions, data.query_ids, fmt)


def test_tiny_siglip_trains_with_nta_and_evaluates(tiny_vn3k, tmp_path):
    root, ann = tiny_vn3k
    cfg = tiny_config(root, ann, str(tmp_path / "runs"), *SIGLIP, "solver.num_epoch=2", name="tiny_siglip")
    run_dir = tmp_path / "siglip"
    train(cfg, run_dir)
    results = evaluate_run(run_dir)
    assert results["trained_epochs"] == 2
    assert set(results["metrics"]["fused"]) == {"R1", "R5", "R10", "mAP", "mINP"}
    assert results["assumptions"]["tokenizer"] == "siglip"
