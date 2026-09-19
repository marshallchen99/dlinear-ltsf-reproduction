"""
lstm.py
=======
**深度对比基线：LSTM**（循环神经网络，用于时序预测）。

设计目的
--------
LSTM 是 Transformer 之前时序建模的代表性方法，作为“另一类深度模型”的对照，
与 DLinear、Transformer 一起比较，凸显不同归纳偏置在 LTSF 上的表现差异。

结构（编码 + 直接多步预测 / direct multi-step）
---------------------------------------------
    x (B, L, C)
      ├─ 多层 LSTM 读入整段历史，得到最后时间步的隐藏状态 h_L (B, hidden)
      └─ 线性投影 h_L -> (pred_len * C)，reshape 为 (B, pred_len, C)

采用“直接多步”而非自回归逐步预测：一次性输出整个预测窗口，避免自回归误差累积，
也与 DLinear/Transformer 的输出方式一致，保证对比公平。
"""

import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 7,
                 hidden: int = 64, num_layers: int = 2, dropout: float = 0.1,
                 **kwargs):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.hidden = hidden

        self.lstm = nn.LSTM(
            input_size=channels, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        # 由最后隐藏状态直接映射出整个预测窗口
        self.proj = nn.Linear(hidden, pred_len * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        out, (h_n, c_n) = self.lstm(x)        # out: (B, L, hidden)
        last = out[:, -1, :]                   # (B, hidden) 取末时间步隐藏状态
        y = self.proj(last)                    # (B, pred_len * C)
        return y.view(-1, self.pred_len, self.channels)   # (B, pred_len, C)
