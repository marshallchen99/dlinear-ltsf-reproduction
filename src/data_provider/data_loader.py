"""
data_loader.py
==============
统一的数据加载与滑动窗口切分模块。

设计目标
--------
1. **划分协议严格对齐论文**（Autoformer / LTSF-Linear 基准），保证复现结果可与论文对照：
   - ETTh*（小时级）：固定边界，12 个月训练 / 4 个月验证 / 4 个月测试。
   - ETTm*（15 分钟级）：固定边界，按 4 倍点数缩放。
   - 其它自定义数据（Weather / Exchange-Rate 等）：按 7:1:2 比例划分 train/val/test。
2. **只用训练集拟合标准化器**（z-score），再应用到验证/测试，杜绝信息泄漏。
3. **滑动窗口**：每个样本由 `seq_len` 长的历史输入与 `label_len + pred_len` 长的目标段组成。
   - DLinear 只用历史输入预测未来 `pred_len` 步；`label_len` 仅为兼容 Transformer 解码器而保留。
4. 所有模型共享同一套 Dataset，确保对比实验在**完全相同的数据划分**下进行。

返回的单个样本
--------------
    seq_x      : (seq_len, C)              历史输入窗口
    seq_y      : (label_len + pred_len, C) 目标窗口（含 label_len 段 + 预测段）
    seq_x_mark : (seq_len, D)              历史窗口的时间特征
    seq_y_mark : (label_len + pred_len, D) 目标窗口的时间特征
"""

import os
import warnings

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from .timefeatures import time_features_from_dates

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 轻量级标准化器（z-score）。自实现以避免对外部库的硬依赖，逻辑透明可逐行讲解。
# ---------------------------------------------------------------------------
class StandardScaler:
    """仅在训练集上 fit，对全体 transform；保留 mean/std 以便逆变换。"""

    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def fit(self, data: np.ndarray):
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0)
        # 防止某列方差为 0 时除零
        self.std = np.where(self.std == 0, 1.0, self.std)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / self.std

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * self.std + self.mean


# ---------------------------------------------------------------------------
# 基类：封装公共的滑动窗口逻辑，子类只需给出 train/val/test 的边界。
# ---------------------------------------------------------------------------
class _BaseDataset(Dataset):
    def __init__(self, root_path, data_path, flag="train",
                 size=None, features="M", target="OT",
                 scale=True, timeenc=0, freq="h"):
        # size = [seq_len, label_len, pred_len]
        assert size is not None, "必须指定 size=[seq_len, label_len, pred_len]"
        self.seq_len, self.label_len, self.pred_len = size
        # label_len 仅为兼容 Transformer 解码器而保留（本项目模型只用 seq_x 与目标段的后 pred_len 步）。
        # 当回看窗口很短（如敏感性分析里 seq_len=24）时，label_len 不得超过 seq_len，
        # 否则 r_begin = s_end - label_len 会越过窗口起点、切出空张量导致 batch 拼接报错。
        # 由于目标段 r_end = s_end + pred_len 与 label_len 无关，这一裁剪不影响任何评测数值。
        self.label_len = min(self.label_len, self.seq_len)

        assert flag in ("train", "val", "test")
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.flag = flag

        self.features = features      # 'M' 多变量→多变量；'S' 单变量；'MS' 多变量→单变量
        self.target = target          # 目标列名（ETT 系列为 'OT'）
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.scaler = StandardScaler()
        self._read_data()

    # 子类实现：根据数据长度返回 (border1s, border2s)，分别是三段的起止索引
    def _borders(self, df_len):
        raise NotImplementedError

    def _read_data(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        # 统一列顺序：['date', 其它特征列..., target]
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove("date")
        df_raw = df_raw[["date"] + cols + [self.target]]

        border1s, border2s = self._borders(len(df_raw))
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # 选择特征列
        if self.features in ("M", "MS"):
            df_data = df_raw[df_raw.columns[1:]]          # 除 date 外的全部列
        else:  # 'S' 单变量
            df_data = df_raw[[self.target]]

        # 标准化：仅用训练段统计量
        if self.scale:
            train_data = df_data.values[border1s[0]:border2s[0]]
            self.scaler.fit(train_data)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # 时间特征
        df_stamp = df_raw[["date"]][border1:border2].reset_index(drop=True)
        data_stamp = time_features_from_dates(df_stamp, self.timeenc, self.freq)

        # 截取本数据划分对应的区段
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        # 历史输入窗口 [s_begin, s_end)
        s_begin = index
        s_end = s_begin + self.seq_len
        # 目标窗口 [r_begin, r_end)，含 label_len 段（与历史末尾重叠）+ pred_len 预测段
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return (seq_x.astype(np.float32), seq_y.astype(np.float32),
                seq_x_mark.astype(np.float32), seq_y_mark.astype(np.float32))

    def __len__(self):
        # 能切出的滑动窗口数量
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


# ---------------------------------------------------------------------------
# ETTh1 / ETTh2：小时级，固定边界（12/4/4 个月）。
# ---------------------------------------------------------------------------
class Dataset_ETT_hour(_BaseDataset):
    def _borders(self, df_len):
        # 1 个月按 30 天、每天 24 个点计
        border1s = [0,
                    12 * 30 * 24 - self.seq_len,
                    12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24,
                    12 * 30 * 24 + 4 * 30 * 24,
                    12 * 30 * 24 + 8 * 30 * 24]
        return border1s, border2s


# ---------------------------------------------------------------------------
# ETTm1 / ETTm2：15 分钟级，固定边界（点数为小时级的 4 倍）。
# ---------------------------------------------------------------------------
class Dataset_ETT_minute(_BaseDataset):
    def _borders(self, df_len):
        border1s = [0,
                    12 * 30 * 24 * 4 - self.seq_len,
                    12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4,
                    12 * 30 * 24 * 4 + 4 * 30 * 24 * 4,
                    12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        return border1s, border2s


# ---------------------------------------------------------------------------
# 自定义数据集（Weather / Exchange-Rate / Electricity / Traffic 等）：
# 按 7:1:2 (train:val:test) 比例划分。
# ---------------------------------------------------------------------------
class Dataset_Custom(_BaseDataset):
    def _borders(self, df_len):
        num_train = int(df_len * 0.7)
        num_test = int(df_len * 0.2)
        num_vali = df_len - num_train - num_test
        border1s = [0,
                    num_train - self.seq_len,
                    df_len - num_test - self.seq_len]
        border2s = [num_train,
                    num_train + num_vali,
                    df_len]
        return border1s, border2s


# ---------------------------------------------------------------------------
# 数据集注册表 + 工厂函数：按名称返回对应 Dataset 类与默认频率。
# ---------------------------------------------------------------------------
DATASET_REGISTRY = {
    # name      : (Dataset 类,            data_path 文件名,   freq, target)
    "ETTh1":      (Dataset_ETT_hour,   "ETTh1.csv",         "h",   "OT"),
    "ETTh2":      (Dataset_ETT_hour,   "ETTh2.csv",         "h",   "OT"),
    "ETTm1":      (Dataset_ETT_minute, "ETTm1.csv",         "t",   "OT"),
    "ETTm2":      (Dataset_ETT_minute, "ETTm2.csv",         "t",   "OT"),
    "Weather":    (Dataset_Custom,     "weather.csv",       "t",   "OT"),
    "Exchange":   (Dataset_Custom,     "exchange_rate.csv", "d",   "OT"),
    "Electricity":(Dataset_Custom,     "electricity.csv",   "h",   "OT"),
    "Traffic":    (Dataset_Custom,     "traffic.csv",       "h",   "OT"),
}


def build_dataset(name, root_path, flag, seq_len, label_len, pred_len,
                  features="M", scale=True, timeenc=0):
    """根据数据集名称构造对应的 Dataset 实例。"""
    if name not in DATASET_REGISTRY:
        raise KeyError(f"未知数据集 {name}，可选：{list(DATASET_REGISTRY)}")
    cls, data_path, freq, target = DATASET_REGISTRY[name]
    return cls(root_path=root_path, data_path=data_path, flag=flag,
               size=[seq_len, label_len, pred_len],
               features=features, target=target,
               scale=scale, timeenc=timeenc, freq=freq)
