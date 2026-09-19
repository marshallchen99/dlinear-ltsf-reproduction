"""
dlinear.py
==========
**主线方法 DLinear**（Decomposition Linear，Zeng et al., AAAI 2023）。

结构（极简）
-----------
    输入 x: (B, seq_len, C)
      │
      ├─ 序列分解 ──> seasonal(B,seq_len,C) , trend(B,seq_len,C)
      │
      ├─ seasonal ──(线性层 W_s: seq_len->pred_len)──> seasonal_out(B,pred_len,C)
      ├─ trend    ──(线性层 W_t: seq_len->pred_len)──> trend_out(B,pred_len,C)
      │
      └─ 输出 = seasonal_out + trend_out : (B, pred_len, C)

每个线性层只是一个 `pred_len × seq_len` 的权重矩阵（外加偏置），
直接把“过去 seq_len 步”线性映射到“未来 pred_len 步”。**没有任何非线性、没有注意力**。

两种参数共享模式
----------------
- `individual=False`（默认，论文主设置）：**所有变量共享同一对线性层**。参数量小，
  适合变量间动态相似的数据（如 ETT）。
- `individual=True`：**每个变量各用一对独立线性层**。参数量随变量数线性增长，
  适合变量间差异大的数据（如 Weather/Electricity 的部分设置）。

为什么有效
----------------------
LTSF 任务的本质是捕捉**趋势 + 周期**这类相对平稳的时序模式。一个直接连接
“输入时刻”和“输出时刻”的线性层，天然能学到这种跨时刻的线性时序关系；而 Transformer
的自注意力是**置换不变**的，会丢失时间顺序信息，需要靠位置编码补偿，反而在长序列上
更易过拟合噪声。分解进一步降低了每个线性层的学习难度。
"""

import torch
import torch.nn as nn

from .decomposition import SeriesDecomp


class DLinear(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 7,
                 individual: bool = False, kernel_size: int = 25, **kwargs):
        """
        参数
        ----
        seq_len    : 回看窗口长度（输入步数）
        pred_len   : 预测步长（输出步数）
        channels   : 变量数 C（多变量预测时 = 数据集变量数）
        individual : 是否每个变量用独立线性层
        kernel_size: 分解用的滑动平均核大小（论文默认 25）
        """
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = individual

        # 分解模块：得到 seasonal 与 trend
        self.decomp = SeriesDecomp(kernel_size)

        if self.individual:
            # 每个变量一对独立线性层
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)])
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)])
        else:
            # 所有变量共享一对线性层
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, C)
        seasonal, trend = self.decomp(x)                 # 各为 (B, seq_len, C)

        # 线性层作用在“时间维”上，所以先把时间维换到最后：(B, C, seq_len)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            # 逐变量分别过各自的线性层
            B = x.size(0)
            seasonal_out = torch.zeros(B, self.channels, self.pred_len,
                                       dtype=x.dtype, device=x.device)
            trend_out = torch.zeros(B, self.channels, self.pred_len,
                                    dtype=x.dtype, device=x.device)
            for i in range(self.channels):
                seasonal_out[:, i, :] = self.linear_seasonal[i](seasonal[:, i, :])
                trend_out[:, i, :] = self.linear_trend[i](trend[:, i, :])
        else:
            # 共享线性层：一次性处理所有变量 (B, C, seq_len) -> (B, C, pred_len)
            seasonal_out = self.linear_seasonal(seasonal)
            trend_out = self.linear_trend(trend)

        out = seasonal_out + trend_out                   # (B, C, pred_len)
        return out.permute(0, 2, 1)                       # 转回 (B, pred_len, C)
