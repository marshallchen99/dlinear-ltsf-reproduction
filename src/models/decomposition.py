"""
decomposition.py
================
DLinear 的核心组件：**时间序列分解（series decomposition）**。

思想（源自 Autoformer，DLinear 沿用）
------------------------------------
任何一段时间序列都可以近似拆成两部分之和：
    x = trend（趋势项，缓慢变化的低频成分）+ seasonal（季节/残差项，围绕趋势的波动）

- **趋势项 trend**：用一个**滑动平均（moving average）**把序列“抹平”得到，反映长期走向。
- **季节项 seasonal**：原序列减去趋势项后的残差，保留周期性与短期波动。

DLinear 对这两项**分别**用一层线性层建模，再相加。把“趋势”和“波动”解耦，
让线性层各自学习更简单的映射，是 DLinear 以极简结构超越复杂 Transformer 的关键之一。

实现要点
--------
1. 滑动平均用 `nn.AvgPool1d`（核大小 kernel_size、步长 1）实现。
2. 为使输出长度与输入相同，在序列**两端做“边界复制”填充**（front/end padding），
   而不是补零——补零会在序列首尾引入虚假的向下/向上趋势。
3. AvgPool1d 在“通道维”上池化，因此需要把张量在 (时间, 变量) 维度间转置后再池化。
"""

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """滑动平均块：对时间维做窗口平均，提取趋势项。

    输入/输出形状均为 (Batch, Length, Channel)。
    """

    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        # AvgPool1d 期望输入形状 (B, C, L)，在最后一维 L 上滑动求平均
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        # --- 两端做边界复制填充，保证池化后长度不变 ---
        # 左端用第一个时间步复制 (kernel-1)//2 份，右端用最后一个时间步复制同样份数
        pad_len = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad_len, 1)        # (B, pad_len, C)
        end = x[:, -1:, :].repeat(1, pad_len, 1)          # (B, pad_len, C)
        x = torch.cat([front, x, end], dim=1)             # (B, L + 2*pad_len, C)

        # --- 转成 (B, C, L) 做时间维池化，再转回 (B, L, C) ---
        x = self.avg(x.permute(0, 2, 1))                  # (B, C, L')
        x = x.permute(0, 2, 1)                            # (B, L, C)
        return x


class SeriesDecomp(nn.Module):
    """序列分解块：把输入拆成 (季节/残差项, 趋势项)。

    满足重构关系：seasonal + trend == x（逐元素恒等）。
    """

    def __init__(self, kernel_size: int = 25):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x: torch.Tensor):
        # x: (B, L, C)
        trend = self.moving_avg(x)        # 趋势项：滑动平均
        seasonal = x - trend              # 季节/残差项：原序列去掉趋势
        return seasonal, trend
