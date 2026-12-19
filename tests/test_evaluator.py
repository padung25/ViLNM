import math

import pytest
import torch
from torch.utils.data import DataLoader

from datasets.bases import GalleryDataset, QueryDataset
from datasets.preprocessing import build_eval_transform
from datasets.vn3k import load_vn3k
from model.backbone import make_tiny_clip
from model.build import ViLNM
from utils.metrics import Evaluator, rank_metrics


def test_single_positive_ranks():
    g = torch.arange(10)
    q = torch.tensor([0, 5])
    sim = torch.zeros(2, 10)
    sim[0] = torch.linspace(1.0, 0.0, 10)
    for r, gi in enumerate([1, 2, 5, 0, 3, 4, 6, 7, 8, 9]):
        sim[1, gi] = 1.0 - 0.1 * r
    m = rank_metrics(sim, q, g)
    assert (m["R1"], m["R5"], m["R10"]) == (50.0, 100.0, 100.0)
    assert math.isclose(m["mAP"], 100 * (1 + 1 / 3) / 2, rel_tol=1e-6)
    assert math.isclose(m["mINP"], 100 * (1 + 1 / 3) / 2, rel_tol=1e-6)


def test_multiple_positives_ap_and_inp():
    g = torch.tensor([7, 3, 7, 1, 7])
    sim = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5]])  # positives at ranks 1, 3, 5
    m = rank_metrics(sim, torch.tensor([7]), g)
    assert math.isclose(m["mAP"], 100 * (1 + 2 / 3 + 3 / 5) / 3, rel_tol=1e-6)
    assert math.isclose(m["mINP"], 100 * 3 / 5, rel_tol=1e-6)


def test_small_gallery_uses_min_k():
    m = rank_metrics(torch.tensor([[0.1, 0.9, 0.5]]), torch.tensor([2]), torch.tensor([1, 3, 2]))
    assert (m["R1"], m["R5"], m["R10"]) == (0.0, 100.0, 100.0)


def test_ties_break_by_gallery_order():
    sim = torch.ones(1, 4)
    assert rank_metrics(sim, torch.tensor([1]), torch.tensor([1, 2, 3, 4]))["R1"] == 100.0
    assert rank_metrics(sim, torch.tensor([4]), torch.tensor([1, 2, 3, 4]))["R1"] == 0.0


def test_query_without_positive_raises():
    with pytest.raises(ValueError, match="no positive"):
        rank_metrics(torch.rand(2, 3), torch.tensor([1, 9]), torch.tensor([1, 2, 3]))


@pytest.mark.parametrize("use_la", [True, False])
def test_evaluator_on_tiny_model(tiny_vn3k, use_la):
    root, ann = tiny_vn3k
    data = load_vn3k(root, ann)
    gallery = DataLoader(
        GalleryDataset(data.gallery_paths, data.gallery_ids, build_eval_transform((64, 32))), 4
    )
    queries = DataLoader(QueryDataset(data.query_captions, data.query_ids), 4)
    model = ViLNM(make_tiny_clip(), 3, use_la=use_la, la_hidden=8, la_dim=16)
    res = Evaluator(gallery, queries, 0.25, 0.75, torch.device("cpu")).evaluate(model)
    assert (res["num_queries"], res["num_gallery"]) == (20, 10)
    if use_la:
        assert res["local"] is not None
    else:
        assert res["local"] is None and res["fused"] == res["global"]
