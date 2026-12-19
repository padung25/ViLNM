from dataclasses import dataclass

import torch
import torch.nn.functional as F

from datasets.tokenization import MASK_ID

KEEP, MASK, REPLACE, DELETE = 0, 1, 2, 3


@dataclass(frozen=True)
class NTAParams:
    rate: float = 0.2
    p1: float = 0.6
    p2: float = 0.8
    refresh_max_age: int = 5
    mask_id: int = MASK_ID  # CLIP dùng <|mask|>, còn SigLIP dùng <unk>.
    replace_low: int = 0
    replace_high: int = MASK_ID


def selection_probs(raw: torch.Tensor, rate: float) -> tuple[torch.Tensor, torch.Tensor]:
    # Token chưa có điểm thì giữ lại để tính điểm ở lần này.
    observed = ~torch.isnan(raw)
    mean = raw[observed].mean() if observed.any() else raw.new_zeros(())
    r_prime = torch.where(observed, raw - mean + rate, torch.zeros_like(raw))
    return r_prime, r_prime.clamp(0.0, 1.0)


def eliminate(
    content: list[int], raw_row: torch.Tensor, last_row: torch.Tensor, epoch: int, params: NTAParams, rng
) -> tuple[list[int], list[int], list[bool]]:
    n = len(content)
    raw = raw_row[:n].float()
    last = last_row[:n].long()
    _, q = selection_probs(raw, params.rate)
    observed = last >= 0
    forced = (~observed) | (epoch - last >= params.refresh_max_age)

    decisions = []
    for j, token in enumerate(content):
        k = rng.random()
        probability = float(q[j])
        if forced[j] or k >= probability:
            decisions.append((KEEP, token))
            continue
        # Dùng lại k ở công thức (5) để chọn che, thay hay xóa.
        p = k / probability
        if p < params.p1:
            decisions.append((MASK, params.mask_id))
        elif p < params.p2:
            decisions.append((REPLACE, rng.randrange(params.replace_low, params.replace_high)))
        else:
            decisions.append((DELETE, None))

    # Giữ lại ít nhất một token gốc để còn cập nhật điểm nhiễu.
    if n > 0 and all(d[0] != KEEP for d in decisions):
        decisions[0] = (KEEP, content[0])

    new_ids, orig_pos, is_original = [], [], []
    for j, (kind, tok) in enumerate(decisions):
        if kind == DELETE:
            continue
        new_ids.append(tok)
        orig_pos.append(j)
        is_original.append(kind == KEEP)

    return new_ids, orig_pos, is_original


@torch.no_grad()
def compute_raw_noise(text_tokens: torch.Tensor, image_patches: torch.Tensor) -> torch.Tensor:
    # Token càng khớp với một vùng trong ảnh thì điểm nhiễu càng thấp.
    t = F.normalize(text_tokens.detach().float(), dim=-1)
    v = F.normalize(image_patches.detach().float(), dim=-1)
    return 1.0 - torch.bmm(t, v.transpose(1, 2)).max(dim=-1).values
