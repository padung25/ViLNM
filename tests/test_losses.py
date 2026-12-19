"""Expected values are computed with scalar Python loops written from the paper/CADA definitions."""

import math

import torch

from model.objectives import (
    compute_losses,
    id_loss,
    inter_contrastive_loss,
    intra_contrastive_loss,
    jii_loss,
    ndf_loss,
)

EPS = 1e-8


def _softmax(row):
    m = max(row)
    e = [math.exp(v - m) for v in row]
    return [v / sum(e) for v in e]


def _ndf_scalar(sim, pids, tau):
    n = len(sim)
    total = 0.0
    for mat in (sim, [list(c) for c in zip(*sim)]):
        per_row = []
        for i in range(n):
            p = _softmax([mat[i][j] / tau for j in range(n)])
            y = [1.0 if pids[i] == pids[j] else 0.0 for j in range(n)]
            q = [v / sum(y) for v in y]
            kl_pq = sum(p[j] * (math.log(p[j]) - math.log(q[j] + EPS)) for j in range(n))
            kl_qp = sum(q[j] * (math.log(q[j] + EPS) - math.log(p[j])) for j in range(n))
            per_row.append(kl_pq + kl_qp)
        total += sum(per_row) / n
    return total


def test_ndf_matches_scalar_definition_with_multiple_positives():
    sim = [[0.9, 0.7, 0.1], [0.6, 0.8, 0.2], [0.0, 0.3, 0.95]]
    pids = [5, 5, 8]  # samples 0 and 1 share an identity: two positives per row
    got = ndf_loss(torch.tensor(sim), torch.tensor(pids), tau=0.5).item()
    assert math.isclose(got, _ndf_scalar(sim, pids, 0.5), rel_tol=1e-5)


def test_ndf_two_by_two_closed_form():
    # sim = [[1, 0], [0, 1]], tau = 1, distinct ids: each row p = (e/(e+1), 1/(e+1)), q = (1, 0)
    p0, p1 = math.e / (math.e + 1), 1 / (math.e + 1)
    row = (
        p0 * (math.log(p0) - math.log(1 + EPS))
        + p1 * (math.log(p1) - math.log(EPS))
        + (math.log(1 + EPS) - math.log(p0))
    )
    got = ndf_loss(torch.eye(2), torch.tensor([0, 1]), tau=1.0).item()
    assert math.isclose(got, 2 * row, rel_tol=1e-5)  # two directions, each the mean of two equal rows


def test_inter_contrastive_diagonal_positive():
    sim, tau = [[0.9, 0.1], [0.2, 0.8]], 0.5
    e = lambda x: math.exp(x / tau)
    rows = math.log(e(0.9) / (e(0.9) + e(0.1))) + math.log(e(0.8) / (e(0.2) + e(0.8)))
    cols = math.log(e(0.9) / (e(0.9) + e(0.2))) + math.log(e(0.8) / (e(0.1) + e(0.8)))
    got = inter_contrastive_loss(torch.tensor(sim), tau).item()
    assert math.isclose(got, -(rows + cols) / 4, rel_tol=1e-6)


def test_inter_contrastive_same_id_other_pair_is_a_negative():
    sim = torch.tensor([[0.9, 0.9], [0.9, 0.9]])
    assert math.isclose(inter_contrastive_loss(sim, 0.1).item(), math.log(2), rel_tol=1e-6)


def test_intra_contrastive_negative_mask_and_value():
    tau = 0.5
    e = lambda x: math.exp(x / tau)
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
    assert got.item() < 0  # legitimately negative: cross-modal positive, same-modality negatives only


def test_intra_contrastive_without_negatives_is_differentiable_zero():
    sim = torch.rand(3, 3, requires_grad=True)
    loss = intra_contrastive_loss(sim, sim * 1, sim * 1, torch.tensor([4, 4, 4]), 0.02)
    assert loss.item() == 0.0
    loss.backward()
    assert sim.grad is not None and torch.all(sim.grad == 0)


def test_batch_of_one_is_finite_with_gradients():
    sim = torch.tensor([[0.3]], requires_grad=True)
    pids = torch.tensor([2])
    total = ndf_loss(sim, pids, 0.02) + jii_loss(sim, sim, sim, pids, 0.02, 0.1)
    total.backward()
    assert math.isfinite(total.item()) and torch.isfinite(sim.grad).all()
    assert abs(total.item()) < 1e-5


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
