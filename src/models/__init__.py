"""
models 子包
===========
导出 LTSF-Linear 家族（主线 + 消融）与两个深度对比基线，及统一工厂 `build_model`。

主线 / 消融（线性家族）：
- DLinear : 主线方法（序列分解 + 双线性层）
- Linear  : 朴素单层线性（消融：去掉分解与归一化）
- NLinear : 单层线性 + 减/加最后值归一化（消融：只加归一化）

深度对比基线：
- Transformer : 编码器型 vanilla Transformer（多头自注意力）
- LSTM        : 多层 LSTM + 直接多步预测

所有模型统一接口：
    model = build_model(name, seq_len, pred_len, channels, individual=..., **hyperparams)
    y = model(x)      # x: (B, seq_len, C)  ->  y: (B, pred_len, C)
"""

from .decomposition import MovingAvg, SeriesDecomp
from .dlinear import DLinear
from .linear import Linear
from .nlinear import NLinear
from .transformer import Transformer
from .lstm import LSTM
from .revin import RevIN
from .dlinear_revin import DLinearRevIN

# 线性家族支持 individual 共享/独立模式；深度基线不需要该参数
LINEAR_FAMILY = {"DLinear", "Linear", "NLinear", "DLinear-RevIN"}

MODEL_REGISTRY = {
    "DLinear": DLinear,
    "Linear": Linear,
    "NLinear": NLinear,
    "DLinear-RevIN": DLinearRevIN,
    "Transformer": Transformer,
    "LSTM": LSTM,
}


def build_model(name: str, seq_len: int, pred_len: int, channels: int = 7,
                individual: bool = False, **kwargs):
    """按名称构造模型实例（name 不区分大小写）。

    - 线性家族（DLinear/Linear/NLinear）接收 `individual`；DLinear 另用 `kernel_size`。
    - 深度基线（Transformer/LSTM）接收各自超参（d_model/hidden 等），忽略 `individual`。
    其余多余 kwargs 由各模型的 **kwargs 安全吸收。
    """
    key = {k.lower(): k for k in MODEL_REGISTRY}.get(name.lower())
    if key is None:
        raise KeyError(f"未知模型 {name}，可选：{list(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[key]
    if key in LINEAR_FAMILY:
        return cls(seq_len, pred_len, channels, individual=individual, **kwargs)
    return cls(seq_len, pred_len, channels, **kwargs)


__all__ = ["MovingAvg", "SeriesDecomp", "DLinear", "Linear", "NLinear",
           "DLinearRevIN", "RevIN", "Transformer", "LSTM",
           "MODEL_REGISTRY", "LINEAR_FAMILY", "build_model"]
