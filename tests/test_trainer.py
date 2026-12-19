import math

import pytest
import torch
from conftest import tiny_config

from evaluate import evaluate_run
from model.build import build_model
from train import train
from utils.metrics import rank_metrics


@pytest.mark.parametrize("backbone", ["clip", "siglip", "siglip2"])
def test_train_and_evaluate(tiny_vn3k, tmp_path, capsys, backbone):
    flags = []
    if backbone != "clip":
        flags = [
            "model.backbone=siglip",
            f"model.pretrain=random:tiny-{backbone}",
            "model.freeze_token_embedding=true",
            "data.text_length=64",
        ]
    cfg = tiny_config(*tiny_vn3k, str(tmp_path), *flags)
    initial = build_model(cfg, 3).state_dict()
    run = tmp_path / "run"
    train(cfg, run)

    epochs = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Epoch ")]
    assert len(epochs) == 2
    assert all(math.isfinite(float(line.split()[-1])) for line in epochs)
    assert not (run / "results.json").exists()

    weights = torch.load(run / "final_model.pth", map_location="cpu", weights_only=True)
    if backbone == "clip":
        image_weight = "base_model.visual.conv1.weight"
    else:
        image_weight = "base_model.vision_model.embeddings.patch_embedding.weight"
    keys = [image_weight, "classifier.weight", "visual_la.fc.weight", "textual_la.fc.weight"]
    for key in keys:
        assert not torch.equal(weights[key], initial[key])

    results = evaluate_run(run)
    assert results["assumptions"]["tokenizer"] == backbone
    assert results["trained_epochs"] == 2
    assert results["num_queries"] == 20 and results["num_gallery"] == 10
    assert set(results["metrics"]["fused"]) == {"R1", "R5", "R10", "mAP", "mINP"}


def test_multiple_positives_ap_and_inp():
    g = torch.tensor([7, 3, 7, 1, 7])
    sim = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5]])  # Ảnh đúng ID nằm ở hạng 1, 3 và 5.
    m = rank_metrics(sim, torch.tensor([7]), g)
    assert math.isclose(m["mAP"], 100 * (1 + 2 / 3 + 3 / 5) / 3, rel_tol=1e-6)
    assert math.isclose(m["mINP"], 100 * 3 / 5, rel_tol=1e-6)


def test_gemma_normalizes_vietnamese_before_tokenization():
    from model.siglip import normalize_gemma_text

    assert normalize_gemma_text("  A\u0301O   TRẮNG,\nTÚI ĐEN!  ") == "áo trắng, túi đen!"
