"""
smoke_test.py  —— 阶段 0 最小验证脚本
=====================================
目的：在不训练任何模型的前提下，验证「数据加载 + 滑动窗口切分 + 标准化 + 评测指标」
整条数据管线是否打通、数据是否可读。

它会对每个可用数据集：
  1) 构造 train/val/test 三个 Dataset，打印各自样本数；
  2) 取一个 batch，打印张量形状，核对是否符合 (B, seq_len, C) / (B, label_len+pred_len, C)；
  3) 用「重复最后值」这个最朴素基线在测试集上算一次 MSE/MAE，
     作为整条评测链路的连通性检查（不是正式实验结果）。

运行后会在 results/ 目录写出 `phase0_smoke.json`，便于核对与归档。

运行：
    python src/smoke_test.py
"""

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# 允许以脚本方式直接运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_provider.data_loader import build_dataset, DATASET_REGISTRY
from utils.metrics import MSE, MAE

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJ, "data")
RESULT_DIR = os.path.join(PROJ, "results")

# 阶段 0 用较小的窗口快速验证（正式实验会用论文协议 seq_len=96/336 等）
SEQ_LEN, LABEL_LEN, PRED_LEN = 96, 48, 96
BATCH = 32


def check_dataset(name):
    path = os.path.join(ROOT, DATASET_REGISTRY[name][1])
    if not os.path.exists(path):
        print(f"  [跳过] {name}: 数据文件不存在 ({path})")
        return None

    print(f"\n=== {name} ===")
    sets = {}
    for flag in ("train", "val", "test"):
        ds = build_dataset(name, ROOT, flag, SEQ_LEN, LABEL_LEN, PRED_LEN, features="M")
        sets[flag] = ds
        print(f"  {flag:5s}: 样本数 = {len(ds):6d}")

    # 取一个 batch 看形状
    loader = DataLoader(sets["test"], batch_size=BATCH, shuffle=False)
    x, y, xm, ym = next(iter(loader))
    print(f"  batch 形状: x={tuple(x.shape)}, y={tuple(y.shape)}, "
          f"x_mark={tuple(xm.shape)}, y_mark={tuple(ym.shape)}")
    C = x.shape[-1]
    assert x.shape[1] == SEQ_LEN and y.shape[1] == LABEL_LEN + PRED_LEN, "窗口长度不符"

    # 朴素基线（Last-Value）在整个测试集上的 MSE/MAE —— 仅作链路连通性检查
    preds, trues = [], []
    for x, y, _, _ in DataLoader(sets["test"], batch_size=256, shuffle=False):
        last = x[:, -1:, :]                       # (B,1,C) 历史最后一个时间步
        pred = last.repeat(1, PRED_LEN, 1)        # 复制为 (B,pred_len,C)
        true = y[:, -PRED_LEN:, :]                # 取目标段的预测部分
        preds.append(pred.numpy())
        trues.append(true.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    mse, mae = MSE(preds, trues), MAE(preds, trues)
    print(f"  [Last-Value 基线] MSE={mse:.4f}  MAE={mae:.4f}  (C={C} 个变量)")

    return {
        "n_train": len(sets["train"]), "n_val": len(sets["val"]), "n_test": len(sets["test"]),
        "C": int(C), "x_shape": list(x.shape), "y_shape": list(y.shape),
        "lastvalue_mse": round(float(mse), 4), "lastvalue_mae": round(float(mae), 4),
    }


def main():
    print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
    print("数据目录:", ROOT)
    results = {"torch": torch.__version__, "seq_len": SEQ_LEN,
               "label_len": LABEL_LEN, "pred_len": PRED_LEN, "datasets": {}}
    for name in ["ETTh1", "ETTm1", "Weather", "Exchange"]:
        r = check_dataset(name)
        if r is not None:
            results["datasets"][name] = r

    if not results["datasets"]:
        print("\n没有任何数据集可读，请先运行 scripts/download_data.py 下载数据。")
        sys.exit(1)

    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, "phase0_smoke.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {out}")
    print("阶段 0 数据管线自检通过 ✅")


if __name__ == "__main__":
    main()
