import torch
import torch.nn.functional as F
from torch import nn


class BottleneckMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        # Nếu chỉ còn một token thì dùng thống kê BatchNorm đã lưu.
        if self.training and h.shape[0] == 1:
            h = F.batch_norm(
                h,
                self.bn.running_mean,
                self.bn.running_var,
                self.bn.weight,
                self.bn.bias,
                training=False,
                eps=self.bn.eps,
            )
        else:
            h = self.bn(h)
        return self.fc2(F.relu(h))


class LocalAggregation(nn.Module):
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256, embed_dim: int = 1024):
        super().__init__()
        self.fc = nn.Linear(input_dim, embed_dim)
        self.mlp = BottleneckMLP(input_dim, hidden_dim, embed_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any(dim=1).all()):
            raise ValueError("every row needs at least one valid local token")
        # Bỏ padding trước để nó không làm lệch trung bình và phương sai của batch.
        x = F.normalize(tokens.float(), dim=-1)[mask]
        y = self.mlp(x) + self.fc(x)
        out = torch.full((*mask.shape, y.shape[-1]), float("-inf"), dtype=y.dtype, device=y.device)
        out[mask] = y
        return out.max(dim=1).values.float()
