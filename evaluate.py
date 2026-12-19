"""Đánh giá checkpoint cuối trên tập test."""

import argparse
import json
from pathlib import Path

import torch

from datasets.build import build_eval_loaders
from datasets.vn3k import load_vn3k
from model.build import build_model
from utils.iotools import save_json
from utils.metrics import Evaluator
from utils.options import load_config


def evaluate_run(run_dir, overrides=()):
    run_dir = Path(run_dir)
    if any(not key.startswith("runtime.") for key in overrides):
        raise ValueError("Khi đánh giá chỉ được đổi các tham số runtime.")

    with (run_dir / "config.json").open(encoding="utf-8") as f:
        cfg = load_config(raw=json.load(f), overrides=overrides)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_vn3k(cfg.runtime.data_root, cfg.data.annotation_file)
    model = build_model(cfg, data.num_train_ids)
    weights = torch.load(run_dir / "final_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.to(device)

    gallery, queries = build_eval_loaders(cfg, data, model)
    amp = device.type == "cuda" and cfg.solver.precision == "amp_fp16"
    evaluator = Evaluator(gallery, queries, cfg.eval.alpha, cfg.eval.beta, device, amp)
    scores = evaluator.evaluate(model)

    results = {
        "name": cfg.name,
        "backbone": cfg.model.pretrain,
        "annotation_file": cfg.data.annotation_file,
        "seed": cfg.seed,
        "protocol": cfg.protocol,
        "trained_epochs": cfg.solver.num_epoch,
        "num_queries": scores["num_queries"],
        "num_gallery": scores["num_gallery"],
        "metrics": {key: scores[key] for key in ("global", "local", "fused")},
        "assumptions": {
            "la": cfg.model.use_la,
            "nta": cfg.nta.enabled,
            "jii": cfg.loss.use_jii,
            "temperature": cfg.loss.temperature,
            "tokenizer": model.text_format.kind,
        },
    }
    save_json(run_dir / "results.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    results = evaluate_run(args.run_dir, args.set)
    print(json.dumps(results["metrics"], indent=2))
