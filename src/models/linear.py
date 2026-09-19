"""
linear.py
=========
**Linear**：LTSF-Linear 家族中最朴素的成员，作为 DLinear 的消融对照。

结构
----
    输入 x: (B, seq_len, C)
      └─ 单层线性 W: seq_len -> pred_len（作用在时间维）
      └─ 输出: (B, pred_len, C)

它**不做分解、不做归一化**，直接把历史窗口线性映射到未来窗口。
与 DLinear 对比，可以量化“序列分解”这一步到底带来多少增益。
"""

import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 7,
                 individual: bool = False, **kwargs):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = individual

        if self.individual:
            self.linear = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)])
        else:
            self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, C) -> (B, C, seq_len)
        x = x.permute(0, 2, 1)
        if self.individual:
            B = x.size(0)
            out = torch.zeros(B, self.channels, self.pred_len,
                              dtype=x.dtype, device=x.device)
            for i in range(self.channels):
                out[:, i, :] = self.linear[i](x[:, i, :])
        else:
            out = self.linear(x)                         # (B, C, pred_len)
        return out.permute(0, 2, 1)                       # (B, pred_len, C)
