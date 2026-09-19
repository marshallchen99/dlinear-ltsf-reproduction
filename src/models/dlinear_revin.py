"""
dlinear_revin.py
================
**创新点小改进：DLinear + RevIN**。

在原版 DLinear 外面套一层 RevIN（可逆实例归一化）：
    x ──RevIN(norm)──> x' ──DLinear──> y' ──RevIN(denorm)──> y

思路
----
- 进入 DLinear 之前，先对每个样本/变量做实例归一化，把分布漂移“抹平”，
  让分解 + 线性层在平稳尺度上学习；
- DLinear 输出后再用同一组统计量反归一化，还原回真实尺度。

预期：在存在明显分布漂移的数据（如 Exchange-Rate）上，DLinear+RevIN 应优于原版 DLinear；
在本就较平稳的数据上，提升有限甚至持平。第 4 阶段用实验验证这一假设。

注意：RevIN 用整段输入窗口的统计量来归一化输入，并直接用这组统计量反归一化输出，
隐含假设“预测窗口与输入窗口的整体水平相近”——这正是缓解漂移的关键，也是它与
NLinear（只用最后一个值）的区别。
"""

import torch
import torch.nn as nn

from .decomposition import SeriesDecomp
from .revin import RevIN


class DLinearRevIN(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int = 7,
                 individual: bool = False, kernel_size: int = 25,
                 affine: bool = True, **kwargs):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.individual = individual

        self.revin = RevIN(channels, affine=affine)
        self.decomp = SeriesDecomp(kernel_size)

        if self.individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)])
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)])
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def _dlinear_core(self, x: torch.Tensor) -> torch.Tensor:
        """与 DLinear 完全一致的分解 + 双线性映射核心。"""
        seasonal, trend = self.decomp(x)
        seasonal = seasonal.permute(0, 2, 1)          # (B, C, L)
        trend = trend.permute(0, 2, 1)
        if self.individual:
            B = x.size(0)
            so = torch.zeros(B, self.channels, self.pred_len, dtype=x.dtype, device=x.device)
            to = torch.zeros(B, self.channels, self.pred_len, dtype=x.dtype, device=x.device)
            for i in range(self.channels):
                so[:, i, :] = self.linear_seasonal[i](seasonal[:, i, :])
                to[:, i, :] = self.linear_trend[i](trend[:, i, :])
        else:
            so = self.linear_seasonal(seasonal)
            to = self.linear_trend(trend)
        return (so + to).permute(0, 2, 1)             # (B, pred_len, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, C)
        x = self.revin(x, "norm")        # 实例归一化
        y = self._dlinear_core(x)        # DLinear 核心
        y = self.revin(y, "denorm")      # 反归一化还原尺度
        return y
