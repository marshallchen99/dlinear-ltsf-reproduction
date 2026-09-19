"""
nlinear.py
==========
**NLinear**：在 Linear 基础上加一个**简单的减/加最后值归一化**，作为 DLinear 的消融对照。

结构
----
    输入 x: (B, seq_len, C)
      ├─ 记录每个变量历史窗口的“最后一个值” seq_last = x[:, -1, :]
      ├─ x' = x - seq_last            （把序列平移到以最后值为 0 的相对坐标）
      ├─ y' = Linear(x')              （线性映射 seq_len -> pred_len）
      └─ 输出 y = y' + seq_last       （加回最后值，还原绝对坐标）

动机
----------------
当训练集与测试集之间存在**分布漂移**（数据整体水平随时间平移，如 Exchange-Rate）时，
直接线性映射会被绝对数值的偏移干扰。先减去“最近一个观测值”，让模型只需预测
**相对于当前水平的变化量**，最后再加回该水平，能显著缓解漂移带来的误差。
这是一种极轻量的“实例归一化”，参数量与 Linear 完全相同。
"""

import torch
import torch.nn as nn


class NLinear(nn.Module):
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
        # x: (B, seq_len, C)
        # 取每个变量历史窗口的最后一个值；detach 避免该平移项参与梯度（它只是参考基准）
        seq_last = x[:, -1:, :].detach()                  # (B, 1, C)
        x = x - seq_last                                  # 平移到相对坐标

        x = x.permute(0, 2, 1)                            # (B, C, seq_len)
        if self.individual:
            B = x.size(0)
            out = torch.zeros(B, self.channels, self.pred_len,
                              dtype=x.dtype, device=x.device)
            for i in range(self.channels):
                out[:, i, :] = self.linear[i](x[:, i, :])
        else:
            out = self.linear(x)                          # (B, C, pred_len)
        out = out.permute(0, 2, 1)                        # (B, pred_len, C)

        out = out + seq_last                              # 还原绝对坐标
        return out
