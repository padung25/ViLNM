"""Giữ điểm nhiễu theo chỉ số mẫu và vị trí gốc của token."""

import torch


class NTACache:
    """Dataset đọc điểm của epoch trước. Mỗi batch ghi điểm mới vào next_raw."""

    def __init__(self, num_samples: int, max_content: int):
        self.read_raw = torch.full((num_samples, max_content), float("nan"))
        self.read_last = torch.full((num_samples, max_content), -1, dtype=torch.int32)

    def begin_epoch(self):
        self.next_raw = self.read_raw.clone()
        self.next_last = self.read_last.clone()

    def observe(
        self,
        indices: torch.Tensor,
        orig_pos: torch.Tensor,
        is_original: torch.Tensor,
        raw_r: torch.Tensor,
        epoch: int,
    ):
        """Ghi đúng vị trí gốc, kể cả sau khi một số token đã bị xóa."""
        m = is_original & (orig_pos >= 0)
        rows = indices.view(-1, 1).expand_as(orig_pos)[m]
        cols = orig_pos[m]
        self.next_raw[rows, cols] = raw_r[m].float()
        self.next_last[rows, cols] = epoch

    def end_epoch(self):
        self.read_raw, self.read_last = self.next_raw, self.next_last
