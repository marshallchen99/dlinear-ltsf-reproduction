"""
transformer.py
==============
**深度对比基线：vanilla Transformer**（编码器结构，用于时序预测）。

设计目的
--------
论文《Are Transformers Effective for Time Series Forecasting?》的核心论点是：
即使引入自注意力，复杂 Transformer 在 LTSF 上也难以胜过极简线性模型。为公平验证这一点，
本项目实现一个标准的 Transformer 编码器基线，与 DLinear 在**完全相同的数据划分、
窗口切分、训练/评测协议**下对比。

结构
----
    x (B, L, C)
      ├─ 数值嵌入 Linear(C -> d_model)          ：把每个时间步的 C 个变量投影到 d_model
      ├─ 正弦位置编码（Transformer 本身置换不变，需显式注入时间顺序）
      ├─ N 层 TransformerEncoder（多头自注意力 + 前馈）
      ├─ 时间维投影 Linear(L -> pred_len)
      └─ 变量维投影 Linear(d_model -> C)
    输出 (B, pred_len, C)

说明：这是“编码器 + 投影头”的简化但完整的 Transformer。它保留了多头自注意力这一
Transformer 的本质机制，参数量（百万级）远大于 DLinear（万级），正好用于检验
“注意力是否真的带来收益”。
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """标准正弦/余弦位置编码（d_model 需为偶数）。"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        return x + self.pe[:, :x.size(1)]


class Transformer(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 7,
                 d_model: int = 64, n_heads: int = 4, e_layers: int = 2,
                 d_ff: int = 128, dropout: float = 0.1, **kwargs):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels

        self.embedding = nn.Linear(channels, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)

        # 预测头：先在时间维 L->pred_len，再在特征维 d_model->C
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.channel_proj = nn.Linear(d_model, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        h = self.embedding(x)                 # (B, L, d_model)
        h = self.pos_encoding(h)
        h = self.encoder(h)                   # (B, L, d_model)

        h = h.permute(0, 2, 1)                # (B, d_model, L)
        h = self.temporal_proj(h)             # (B, d_model, pred_len)
        h = h.permute(0, 2, 1)                # (B, pred_len, d_model)
        out = self.channel_proj(h)            # (B, pred_len, C)
        return out
