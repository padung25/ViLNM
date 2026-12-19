"""Kiểm tra layout Gemma và luồng ViLNM bằng mô hình SigLIP 2 nhỏ, không tải trọng số."""

import torch
from conftest import tiny_config

from datasets.build import build_train_dataset
from evaluate import evaluate_run
from model.build import build_model
from model.siglip import siglip2_format
from train import train


def test_gemma_special_tokens():
    fmt = siglip2_format(256000)
    assert (fmt.max_content, fmt.mask_id, fmt.replace_low, fmt.replace_high) == (63, 3, 217, 255968)
    ids = torch.stack([fmt.build_ids([217, 3, 220]), fmt.build_ids([218] * 63)])
    assert ids[0, :6].tolist() == [217, 3, 220, 1, 0, 0]
    assert ids[1, -1].item() == 1
    assert fmt.content_mask(ids).sum(dim=1).tolist() == [3, 63]
    assert fmt.global_positions(ids).tolist() == [63, 63]


def test_siglip2_nta_and_final_evaluation(tiny_vn3k, tmp_path):
    run = tmp_path / "siglip2"
    cfg = tiny_config(
        *tiny_vn3k,
        str(tmp_path),
        "model.backbone=siglip",
        "model.pretrain=random:tiny-siglip2",
        "data.text_length=64",
        "model.freeze_token_embedding=true",
        "solver.num_epoch=2",
    )
    model = build_model(cfg, 3)
    assert model.text_format.kind == "siglip2"
    assert not model.token_embedding().requires_grad
    nta = build_train_dataset(cfg, [], model).nta
    assert nta.mask_id == 3
    assert nta.replace_low == 217
    train(cfg, run)
    result = evaluate_run(run)
    assert result["assumptions"]["tokenizer"] == "siglip2"
    assert result["num_queries"] == 20 and result["num_gallery"] == 10
    assert set(result["metrics"]["fused"]) == {"R1", "R5", "R10", "mAP", "mINP"}


def test_gemma_normalizes_vietnamese_before_tokenization():
    from model.siglip import normalize_gemma_text

    assert normalize_gemma_text("  A\u0301O   TRẮNG,\nTÚI ĐEN!  ") == "áo trắng, túi đen!"
