"""
timefeatures.py
================
为时间序列样本生成“日历时间特征”（month / day / weekday / hour / minute）。

说明
----
- DLinear / Linear / NLinear 这类线性模型**本身并不使用**时间特征，它们只看历史数值。
- 但 Transformer 类基线（Informer / Autoformer 等）的 Embedding 层需要时间特征作为输入，
  因此数据加载器统一产出 `x_mark / y_mark`，以便所有模型共享同一套数据划分与窗口切分，
  保证对比实验的公平性。
- 这里采用 Informer 论文中 `timeenc=0` 的简单做法：把各个日历字段线性归一化到约 [-0.5, 0.5]，
  无需任何额外第三方依赖，便于复现。
"""

import numpy as np
import pandas as pd


def time_features_from_dates(dates: pd.DataFrame, timeenc: int = 0, freq: str = "h") -> np.ndarray:
    """根据日期列生成时间特征矩阵。

    参数
    ----
    dates : 含有一列 `date`（可被 pandas 解析为时间戳）的 DataFrame。
    timeenc : 编码方式。0 表示使用归一化的日历字段（本项目默认）。
    freq : 采样频率，'h' 表示小时级，'t'/'min' 表示分钟级。
           分钟级数据会额外加入“分钟”特征。

    返回
    ----
    形状为 (T, D) 的 numpy 数组，D 为时间特征维数（小时级 4 维，分钟级 5 维）。
    """
    dates = pd.to_datetime(dates["date"].values)

    # 把每个日历字段缩放到大约 [-0.5, 0.5]，量纲统一、数值稳定。
    month = dates.month.to_numpy() / 12.0 - 0.5            # 月：1~12
    day = (dates.day.to_numpy() - 1) / 30.0 - 0.5          # 日：1~31
    weekday = dates.weekday.to_numpy() / 6.0 - 0.5         # 星期：0~6
    hour = dates.hour.to_numpy() / 23.0 - 0.5              # 时：0~23

    feats = [month, day, weekday, hour]

    # 分钟级（ETTm、15min）再加入“分钟”维度
    if freq.lower() in ("t", "min", "15min", "5min", "1min"):
        minute = dates.minute.to_numpy() / 59.0 - 0.5      # 分：0~59
        feats.append(minute)

    return np.stack(feats, axis=1).astype(np.float32)
