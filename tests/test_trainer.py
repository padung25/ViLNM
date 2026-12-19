import math

import pytest
import torch
from conftest import tiny_config

from evaluate import evaluate_run
from model.build import build_model
from train import train


@pytest.mark.parametrize("flags", [[], ["model.use_la=false"], ["loss.use_jii=false"], ["nta.enabled=false"]])
def test_train_and_evaluate(tiny_vn3k, tmp_path, capsys, flags):
    cfg = tiny_config(*tiny_vn3k, str(tmp_path), "solver.num_epoch=2", *flags)
    initial = build_model(cfg, 3).state_dict()
    run = tmp_path / "run"
    train(cfg, run)

    epochs = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Epoch ")]
    assert len(epochs) == 2
    assert all(math.isfinite(float(line.split()[-1])) for line in epochs)
    assert not (run / "results.json").exists()

    weights = torch.load(run / "final_model.pth", map_location="cpu", weights_only=True)
    keys = ["base_model.visual.conv1.weight", "classifier.weight"]
    if cfg.model.use_la:
        keys += ["visual_la.fc.weight", "textual_la.fc.weight"]
    for key in keys:
        assert not torch.equal(weights[key], initial[key])

    results = evaluate_run(run)
    assert results["trained_epochs"] == 2
    assert results["num_queries"] == 20 and results["num_gallery"] == 10
    assert set(results["metrics"]["fused"]) == {"R1", "R5", "R10", "mAP", "mINP"}
