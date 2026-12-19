"""Loss ViLNM tính ở FP32. Hàng của sim_it ứng với ảnh, cột ứng với câu."""

import torch
import torch.nn.functional as F


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.normalize(a.float(), dim=-1) @ F.normalize(b.float(), dim=-1).t()


def ndf_loss(sim_it: torch.Tensor, pids: torch.Tensor, tau: float, eps: float = 1e-8) -> torch.Tensor:
    """NDF chia đều xác suất mục tiêu cho các mẫu cùng danh tính."""
    same_id = (pids[:, None] == pids[None, :]).float()
    q = same_id / same_id.sum(dim=1, keepdim=True)
    log_q = torch.log(q + eps)
    total = sim_it.new_zeros(())
    for logits in (sim_it / tau, sim_it.t() / tau):
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()
        kl_pq = p * (log_p - log_q)
        kl_qp = q * (log_q - log_p)
        total = total + (kl_pq + kl_qp).sum(dim=1).mean()
    return total


def inter_contrastive_loss(sim_it: torch.Tensor, tau: float) -> torch.Tensor:
    """InterC chỉ ghép cặp dương trên đường chéo."""
    target = torch.arange(sim_it.shape[0], device=sim_it.device)
    image_to_text = F.cross_entropy(sim_it / tau, target)
    text_to_image = F.cross_entropy(sim_it.t() / tau, target)
    return 0.5 * (image_to_text + text_to_image)


def intra_contrastive_loss(
    sim_it: torch.Tensor, sim_ii: torch.Tensor, sim_tt: torch.Tensor, pids: torch.Tensor, tau: float
) -> torch.Tensor:
    """IntraC lấy mẫu âm khác ID trong cùng phương thức. Giá trị có thể âm."""
    other = pids[:, None] != pids[None, :]
    valid = other.any(dim=1)
    m = pids.shape[0]
    if not bool(valid.any()):
        return sim_it.sum() * 0.0
    pos = torch.diagonal(sim_it)[valid] / tau
    image_neg = torch.logsumexp((sim_ii / tau).masked_fill(~other, float("-inf"))[valid], dim=1)
    text_neg = torch.logsumexp((sim_tt / tau).masked_fill(~other, float("-inf"))[valid], dim=1)
    return (image_neg + text_neg - 2.0 * pos).sum() / (2 * m)


def jii_loss(sim_it, sim_ii, sim_tt, pids, tau: float, lambda_intra: float) -> torch.Tensor:
    inter = inter_contrastive_loss(sim_it, tau)
    intra = intra_contrastive_loss(sim_it, sim_ii, sim_tt, pids, tau)
    return inter + lambda_intra * intra


def id_loss(image_logits: torch.Tensor, text_logits: torch.Tensor, pids: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.cross_entropy(image_logits.float(), pids) + F.cross_entropy(text_logits.float(), pids))


def compute_losses(
    out: dict, pids: torch.Tensor, tau: float, use_jii: bool, lambda_intra: float, id_weight: float
) -> dict[str, torch.Tensor]:
    """Tính NDF và JII theo từng nhánh. ID chỉ tính một lần trên đặc trưng toàn cục."""
    device_type = out["i_global"].device.type
    with torch.autocast(device_type=device_type, enabled=False):
        branches = [("global", out["i_global"], out["t_global"])]
        if out["i_local"] is not None:
            branches.append(("local", out["i_local"], out["t_local"]))
        losses = {}
        for name, img, txt in branches:
            sim_it = cosine_sim(img, txt)
            losses[f"ndf_{name}"] = ndf_loss(sim_it, pids, tau)
            if use_jii:
                sim_ii = cosine_sim(img, img)
                sim_tt = cosine_sim(txt, txt)
                losses[f"jii_{name}"] = jii_loss(sim_it, sim_ii, sim_tt, pids, tau, lambda_intra)
        losses["id"] = id_weight * id_loss(out["i_logits"], out["t_logits"], pids)
    return losses
