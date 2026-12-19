import math

import torch

from model.objectives import (
    compute_losses,
    id_loss,
    inter_contrastive_loss,
    intra_contrastive_loss,
    ndf_loss,
)

EPS = 1e-8


def test_ndf_two_by_two_closed_form():
    # Dùng hai cặp khác ID để tính tay NDF rồi so với kết quả của model.
    p0, p1 = math.e / (math.e + 1), 1 / (math.e + 1)
    row = (
        p0 * (math.log(p0) - math.log(1 + EPS))
        + p1 * (math.log(p1) - math.log(EPS))
        + (math.log(1 + EPS) - math.log(p0))
    )
    got = ndf_loss(torch.eye(2), torch.tensor([0, 1]), tau=1.0).item()
    assert math.isclose(got, 2 * row, rel_tol=1e-5)  # Tính cả chiều ảnh sang câu và câu sang ảnh.


def test_inter_contrastive_equal_scores():
    sim = torch.tensor([[0.9, 0.9], [0.9, 0.9]])
    assert math.isclose(inter_contrastive_loss(sim, 0.1).item(), math.log(2), rel_tol=1e-6)


def test_intra_contrastive_negative_mask_and_value():
    tau = 0.5

    def e(x):
        return math.exp(x / tau)

    sim_it = [[0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.7]]
    sim_ii = [[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]]
    sim_tt = [[1.0, 0.5, 0.1], [0.5, 1.0, 0.6], [0.1, 0.6, 1.0]]
    pids = [0, 0, 1]
    first = math.log(e(0.9) / e(0.2)) + math.log(e(0.8) / e(0.4)) + math.log(e(0.7) / (e(0.2) + e(0.4)))
    second = math.log(e(0.9) / e(0.1)) + math.log(e(0.8) / e(0.6)) + math.log(e(0.7) / (e(0.1) + e(0.6)))
    got = intra_contrastive_loss(
        *(torch.tensor(m) for m in (sim_it, sim_ii, sim_tt)), torch.tensor(pids), tau
    )
    assert math.isclose(got.item(), -(first + second) / 6, rel_tol=1e-6)
    assert got.item() < 0


def test_id_loss_averages_modalities():
    li, lt = torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.zeros(2, 2)
    ce_i = -math.log(math.exp(2) / (math.exp(2) + 1))
    assert math.isclose(id_loss(li, lt, torch.tensor([0, 1])).item(), (ce_i + math.log(2)) / 2, rel_tol=1e-6)


def _out(local: bool):
    torch.manual_seed(0)
    out = {
        "i_global": torch.randn(4, 8),
        "t_global": torch.randn(4, 8),
        "i_local": None,
        "t_local": None,
        "i_logits": torch.randn(4, 3),
        "t_logits": torch.randn(4, 3),
    }
    if local:
        out["i_local"], out["t_local"] = torch.randn(4, 16), torch.randn(4, 16)
    return out


def test_terms_for_full_model_and_ablations():
    pids = torch.tensor([0, 1, 2, 0])
    assert set(compute_losses(_out(True), pids, 0.02, True, 0.1, 1.0)) == {
        "ndf_global",
        "jii_global",
        "ndf_local",
        "jii_local",
        "id",
    }
    assert set(compute_losses(_out(False), pids, 0.02, True, 0.1, 1.0)) == {"ndf_global", "jii_global", "id"}
    assert set(compute_losses(_out(True), pids, 0.02, False, 0.1, 1.0)) == {"ndf_global", "ndf_local", "id"}
