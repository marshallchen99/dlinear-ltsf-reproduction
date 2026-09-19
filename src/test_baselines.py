"""
test_baselines.py  —— 阶段 2 基线自检脚本
=========================================
在 ETTh1 上做快速健全性检查（非正式实验结果），验证所有对比基线可用：

  非神经基线（统计）：
    1) Last-Value / Historical-Mean：形状正确、数值有限。
    2) Linear-Regression：能拟合并预测；MSE 应明显优于 Last-Value（经典方法该更强）。
    3) ARIMA：少量窗口上能跑出有限预测（仅目标列 OT）。
  深度基线（神经）：
    4) Transformer / LSTM：前向输出形状 (B,pred_len,C) 正确；
       做一步反向传播确认梯度可回传（可训练）。

结果写入 results/phase2_baseline_check.json。
运行：
    python src/test_baselines.py
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_provider.data_loader import build_dataset
from models import build_model
from baselines import last_value, historical_mean, linear_regression, arima
from utils.metrics import MSE, MAE

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJ, "data")
RESULT_DIR = os.path.join(PROJ, "results")

SEQ_LEN, LABEL_LEN, PRED_LEN = 96, 48, 96
DATASET = "ETTh1"
torch.manual_seed(2021)
np.random.seed(2021)


def check_statistical():
    train_ds = build_dataset(DATASET, ROOT, "train", SEQ_LEN, LABEL_LEN, PRED_LEN, features="M")
    test_ds = build_dataset(DATASET, ROOT, "test", SEQ_LEN, LABEL_LEN, PRED_LEN, features="M")
    res = {}

    # Last-Value
    p, t = last_value(test_ds, PRED_LEN)
    lv_mse, lv_mae = MSE(p, t), MAE(p, t)
    res["LastValue"] = {"shape": list(p.shape), "MSE": round(float(lv_mse), 4),
                        "MAE": round(float(lv_mae), 4),
                        "ok": bool(np.isfinite(lv_mse) and p.shape == t.shape)}

    # Historical-Mean
    p, t = historical_mean(test_ds, PRED_LEN)
    hm_mse, hm_mae = MSE(p, t), MAE(p, t)
    res["HistoricalMean"] = {"shape": list(p.shape), "MSE": round(float(hm_mse), 4),
                             "MAE": round(float(hm_mae), 4),
                             "ok": bool(np.isfinite(hm_mse) and p.shape == t.shape)}

    # Linear-Regression
    t0 = time.time()
    p, t = linear_regression(train_ds, test_ds, SEQ_LEN, PRED_LEN, max_train=5000)
    lr_mse, lr_mae = MSE(p, t), MAE(p, t)
    res["LinearRegression"] = {"shape": list(p.shape), "MSE": round(float(lr_mse), 4),
                               "MAE": round(float(lr_mae), 4),
                               "fit_sec": round(time.time() - t0, 2),
                               # 经典线性回归应优于最朴素的 Last-Value
                               "ok": bool(np.isfinite(lr_mse) and lr_mse < lv_mse)}

    # ARIMA（仅 OT，少量窗口，快速验证）
    t0 = time.time()
    p, t, n_fail = arima(test_ds, PRED_LEN, order=(2, 1, 1), max_windows=20)
    ar_mse, ar_mae = MSE(p, t), MAE(p, t)
    res["ARIMA_OT"] = {"shape": list(p.shape), "MSE": round(float(ar_mse), 4),
                       "MAE": round(float(ar_mae), 4), "n_windows": int(p.shape[0]),
                       "n_fail": int(n_fail), "sec": round(time.time() - t0, 2),
                       "note": "univariate on OT, 20 windows (sanity only)",
                       "ok": bool(np.isfinite(ar_mse))}
    return res


def check_neural():
    """Transformer / LSTM：前向形状 + 一步反传梯度检查。"""
    B, C = 8, 7
    x = torch.randn(B, SEQ_LEN, C)
    y = torch.randn(B, PRED_LEN, C)
    lossf = nn.MSELoss()
    res = {}
    for name in ["Transformer", "LSTM"]:
        m = build_model(name, SEQ_LEN, PRED_LEN, C)
        out = m(x)
        shape_ok = tuple(out.shape) == (B, PRED_LEN, C)
        # 一步反传：确认梯度可回传
        loss = lossf(out, y)
        loss.backward()
        grad_ok = all(
            (p.grad is not None and torch.isfinite(p.grad).all())
            for p in m.parameters() if p.requires_grad)
        n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        res[name] = {"out_shape": list(out.shape), "n_params": int(n_params),
                     "shape_ok": bool(shape_ok), "grad_ok": bool(grad_ok),
                     "ok": bool(shape_ok and grad_ok)}
    return res


def main():
    out = {"dataset": DATASET,
           "config": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN},
           "statistical": check_statistical(),
           "neural": check_neural()}

    all_ok = (all(v["ok"] for v in out["statistical"].values())
              and all(v["ok"] for v in out["neural"].values()))
    out["ALL_PASS"] = bool(all_ok)

    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, "phase2_baseline_check.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=== 阶段 2 基线自检（ETTh1, seq=96, pred=96）===")
    print("[统计基线]")
    for k, v in out["statistical"].items():
        extra = f" ({v.get('note')})" if v.get("note") else ""
        print(f"  {k:18s} MSE={v['MSE']:.4f} MAE={v['MAE']:.4f} ok={v['ok']}{extra}")
    print("[神经基线]")
    for k, v in out["neural"].items():
        print(f"  {k:12s} out={v['out_shape']} params={v['n_params']:,} "
              f"shape_ok={v['shape_ok']} grad_ok={v['grad_ok']}")
    print(f"\n全部通过：{out['ALL_PASS']}  结果已写入 {path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
