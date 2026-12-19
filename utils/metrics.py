"""Xếp hạng ảnh theo từng câu trên toàn bộ gallery. Nếu bằng điểm, giữ thứ tự ảnh ban đầu."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def rank_metrics(
    sim: torch.Tensor,
    q_ids: torch.Tensor,
    g_ids: torch.Tensor,
    ks: Sequence[int] = (1, 5, 10),
    chunk: int = 1024,
) -> dict[str, float]:
    """sim [Q, G] FP32. Every query must have at least one positive (ValueError otherwise)."""
    q_ids, g_ids = q_ids.view(-1), g_ids.view(-1)
    num_pos = (q_ids.view(-1, 1) == g_ids.view(1, -1)).sum(1)
    if bool((num_pos == 0).any()):
        raise ValueError(f"{int((num_pos == 0).sum())} queries have no positive in the gallery")
    n_gallery = sim.shape[1]
    hits = {k: 0.0 for k in ks}
    ap_sum = inp_sum = 0.0
    ranks = torch.arange(1, n_gallery + 1, dtype=torch.float32)
    for start in range(0, sim.shape[0], chunk):
        s = sim[start : start + chunk].float()
        order = torch.sort(s, dim=1, descending=True, stable=True).indices
        matches = g_ids[order] == q_ids[start : start + chunk].view(-1, 1)
        for k in ks:
            hits[k] += float(matches[:, : min(k, n_gallery)].any(dim=1).sum())
        cum = matches.cumsum(dim=1).float()
        npos = matches.sum(dim=1).float()
        ap_sum += float(((cum / ranks) * matches).sum(dim=1).div(npos).sum())
        last_rank = n_gallery - matches.flip(dims=[1]).float().argmax(dim=1)
        inp_sum += float((npos / last_rank.float()).sum())
    n_q = sim.shape[0]
    out = {f"R{k}": 100.0 * hits[k] / n_q for k in ks}
    out["mAP"] = 100.0 * ap_sum / n_q
    out["mINP"] = 100.0 * inp_sum / n_q
    return out


class Evaluator:
    def __init__(
        self, gallery_loader, query_loader, alpha: float, beta: float, device: torch.device, amp: bool = False
    ):
        self.gallery_loader, self.query_loader = gallery_loader, query_loader
        self.alpha, self.beta, self.device, self.amp = alpha, beta, device, amp

    def _embed(self, loader, encode):
        ids, globals_, locals_ = [], [], []
        for pid, x in loader:
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                g, l = encode(x.to(self.device, non_blocking=True))
            ids.append(pid.view(-1))
            globals_.append(g.float().cpu())
            if l is not None:
                locals_.append(l.float().cpu())
        return torch.cat(ids), torch.cat(globals_), (torch.cat(locals_) if locals_ else None)

    def evaluate(self, model) -> dict[str, dict[str, float] | None]:
        model.eval()
        with torch.inference_mode():
            q_ids, q_g, q_l = self._embed(self.query_loader, model.encode_text)
            g_ids, g_g, g_l = self._embed(self.gallery_loader, model.encode_image)
        sim_global = F.normalize(q_g, dim=1) @ F.normalize(g_g, dim=1).t()
        result = {
            "global": rank_metrics(sim_global, q_ids, g_ids),
            "local": None,
            "num_queries": int(q_ids.numel()),
            "num_gallery": int(g_ids.numel()),
        }
        if q_l is not None:
            sim_local = F.normalize(q_l, dim=1) @ F.normalize(g_l, dim=1).t()
            result["local"] = rank_metrics(sim_local, q_ids, g_ids)
            result["fused"] = rank_metrics(self.alpha * sim_global + self.beta * sim_local, q_ids, g_ids)
        else:
            result["fused"] = dict(result["global"])
        return result
