"""
revin.py
========
**RevIN（Reversible Instance Normalization，可逆实例归一化）**，
出自 Kim et al., ICLR 2022, "Reversible Instance Normalization for Accurate
Time-Series Forecasting against Distribution Shift"。

动机
----
真实时间序列常存在**分布漂移**（distribution shift）：训练段与测试段、甚至不同样本窗口之间，
均值/方差随时间变化。模型若直接在原始尺度上学习，会被这种非平稳性干扰。

RevIN 的做法（对每个样本、每个变量**独立**）：
- **归一化（forward, mode='norm'）**：进网络前，减去该实例窗口的均值、除以标准差，
  （可选）再做一个可学习的仿射变换 (affine)，把输入拉到平稳尺度。
- **反归一化（forward, mode='denorm'）**：网络输出后，用**同一组**统计量逆向还原回原尺度。

由于归一化与反归一化严格互逆，模型只需在“去趋势/去尺度”后的平稳空间里学习，
预测再被还原回真实尺度——对有漂移的数据（如汇率 Exchange）尤其有效。
NLinear 的“减/加最后值”可视为 RevIN 的一个极简特例（用最后值代替均值、不除方差、无 affine）。

实现要点
--------
- 统计量按**实例 + 变量**维度计算：对形状 (B, L, C) 的输入，在时间维 L 上求 mean/std，
  得到 (B, 1, C)，保证每个样本每个变量各自标准化。
- denorm 必须复用 norm 阶段缓存的 mean/std（以及 affine 参数），否则不可逆。
"""

import torch
import torch.nn as nn


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        """
        参数
        ----
        num_features : 变量数 C
        eps          : 数值稳定项，防止除零
        affine       : 是否启用可学习的仿射变换（affine weight/bias）
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            # 每个变量一组可学习的缩放与平移
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        elif mode == "denorm":
            return self._denormalize(x)
        raise ValueError(f"RevIN mode 只能是 'norm' 或 'denorm'，收到 {mode}")

    def _get_statistics(self, x: torch.Tensor):
        # x: (B, L, C)；在时间维求均值/标准差，缓存供 denorm 复用
        self.mean = x.mean(dim=1, keepdim=True).detach()                 # (B,1,C)
        self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            # 先撤销 affine（注意防止权重为 0：加 eps）
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev + self.mean
        return x
