"""
metrics.py
==========
长时序预测（LTSF）评价指标。

约定（与 Autoformer / LTSF-Linear 官方协议一致）
------------------------------------------------
- 主指标为 **MSE** 与 **MAE**，在**标准化（z-score）后的空间**上计算。
  这是该领域基准（Informer/Autoformer/FEDformer/LTSF-Linear）的统一做法，
  这样不同量纲的数据集之间数值可比，也能直接和论文数字对照。
- 另外提供 RMSE / MAPE / MSPE 供分析时参考。

输入
----
pred, true : numpy 数组，形状一般为 (N, pred_len, C) 或可广播形状，逐元素计算。
"""

import numpy as np


def MAE(pred: np.ndarray, true: np.ndarray) -> float:
    """平均绝对误差 Mean Absolute Error。"""
    return float(np.mean(np.abs(pred - true)))


def MSE(pred: np.ndarray, true: np.ndarray) -> float:
    """均方误差 Mean Squared Error。"""
    return float(np.mean((pred - true) ** 2))


def RMSE(pred: np.ndarray, true: np.ndarray) -> float:
    """均方根误差 Root Mean Squared Error。"""
    return float(np.sqrt(MSE(pred, true)))


def MAPE(pred: np.ndarray, true: np.ndarray, eps: float = 1e-7) -> float:
    """平均绝对百分比误差。分母加 eps 防止除零（标准化后真值可能接近 0）。"""
    return float(np.mean(np.abs((pred - true) / (true + eps))))


def MSPE(pred: np.ndarray, true: np.ndarray, eps: float = 1e-7) -> float:
    """平均平方百分比误差。"""
    return float(np.mean(np.square((pred - true) / (true + eps))))


def metric(pred: np.ndarray, true: np.ndarray) -> dict:
    """一次性计算全部指标，返回字典，便于写入结果表。"""
    return {
        "MSE": MSE(pred, true),
        "MAE": MAE(pred, true),
        "RMSE": RMSE(pred, true),
        "MAPE": MAPE(pred, true),
        "MSPE": MSPE(pred, true),
    }
