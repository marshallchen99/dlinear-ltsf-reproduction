"""
run_main.py  —— 阶段 3 主实验驱动
==================================
在「数据集 × 预测步长 × 模型」矩阵上，统一训练/评测全部方法，产出主结果对比表。

涵盖方法
--------
- 神经模型（统一训练引擎）：DLinear（主线）、Linear、NLinear、Transformer、LSTM
- 统计基线（无需训练）：Last-Value、历史均值、线性回归、ARIMA（仅 OT，子采样）

双指标
------
每个方法都记录：
- MSE / MAE       ：多变量（全部 C 列）
- MSE_OT / MAE_OT ：仅目标列 OT
统计基线中 ARIMA 是单变量模型，只有 OT 指标（多变量列留空），其余方法两套都有。

输出
----
- 结果**增量写入** results/main_results.csv（每跑完一个 (数据集,步长,模型) 立即落盘，
  中途中断也不丢已完成的部分）。
- 全部完成后再补一份 results/main_results.json。

用法
----
    # 试水：2 数据集 × 4 步长（默认）
    python src/exp/run_main.py
    # 自定义
    python src/exp/run_main.py --datasets ETTh1 Exchange --pred_lens 96 192 336 720 --seq_len 96
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider.data_loader import build_dataset
from baselines import last_value, historical_mean, linear_regression, arima
from utils.metrics import MSE, MAE
from exp.trainer import train_eval_neural
from exp.make_table import load, export_json

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")
CSV_PATH = os.path.join(RESULT_DIR, "main_results.csv")
JSON_PATH = os.path.join(RESULT_DIR, "main_results.json")

NEURAL_MODELS = ["DLinear", "Linear", "NLinear", "Transformer", "LSTM"]

CSV_FIELDS = ["dataset", "model", "kind", "seq_len", "pred_len",
              "MSE", "MAE", "MSE_OT", "MAE_OT",
              "n_params", "train_time_sec", "n_test", "channels", "note"]


def _ot_metrics(pred, true):
    """pred/true: (N,pred_len,C) 或 (N,pred_len,1)。返回仅 OT 列的 MSE/MAE。"""
    return round(float(MSE(pred[..., -1:], true[..., -1:])), 4), \
           round(float(MAE(pred[..., -1:], true[..., -1:])), 4)


def run_statistical(dataset, seq_len, pred_len, label_len=48):
    """返回该 (数据集,步长) 下所有统计基线的结果行列表。"""
    rows = []
    train_ds = build_dataset(dataset, "data", "train", seq_len, label_len, pred_len, features="M")
    test_ds = build_dataset(dataset, "data", "test", seq_len, label_len, pred_len, features="M")
    C = test_ds.data_x.shape[1]

    # Last-Value
    t0 = time.time(); p, t = last_value(test_ds, pred_len)
    mse_ot, mae_ot = _ot_metrics(p, t)
    rows.append(dict(dataset=dataset, model="Last-Value", kind="naive", seq_len=seq_len,
                     pred_len=pred_len, MSE=round(float(MSE(p, t)), 4), MAE=round(float(MAE(p, t)), 4),
                     MSE_OT=mse_ot, MAE_OT=mae_ot, n_params=0,
                     train_time_sec=round(time.time() - t0, 2), n_test=p.shape[0], channels=C, note=""))

    # 历史均值
    t0 = time.time(); p, t = historical_mean(test_ds, pred_len)
    mse_ot, mae_ot = _ot_metrics(p, t)
    rows.append(dict(dataset=dataset, model="HistMean", kind="naive", seq_len=seq_len,
                     pred_len=pred_len, MSE=round(float(MSE(p, t)), 4), MAE=round(float(MAE(p, t)), 4),
                     MSE_OT=mse_ot, MAE_OT=mae_ot, n_params=0,
                     train_time_sec=round(time.time() - t0, 2), n_test=p.shape[0], channels=C, note=""))

    # 线性回归（闭式）
    t0 = time.time(); p, t = linear_regression(train_ds, test_ds, seq_len, pred_len, max_train=5000)
    mse_ot, mae_ot = _ot_metrics(p, t)
    rows.append(dict(dataset=dataset, model="LinearReg", kind="classical", seq_len=seq_len,
                     pred_len=pred_len, MSE=round(float(MSE(p, t)), 4), MAE=round(float(MAE(p, t)), 4),
                     MSE_OT=mse_ot, MAE_OT=mae_ot, n_params=seq_len * pred_len + pred_len,
                     train_time_sec=round(time.time() - t0, 2), n_test=p.shape[0], channels=C,
                     note="closed-form, shared across vars"))

    # ARIMA（单变量 OT，子采样窗口）
    t0 = time.time()
    p, t, n_fail = arima(test_ds, pred_len, order=(2, 1, 1), max_windows=ARIMA_WINDOWS)
    mse_ot, mae_ot = round(float(MSE(p, t)), 4), round(float(MAE(p, t)), 4)
    rows.append(dict(dataset=dataset, model="ARIMA", kind="classical", seq_len=seq_len,
                     pred_len=pred_len, MSE="", MAE="",          # 单变量，多变量指标留空
                     MSE_OT=mse_ot, MAE_OT=mae_ot, n_params="",
                     train_time_sec=round(time.time() - t0, 2), n_test=p.shape[0], channels=1,
                     note=f"univariate OT, {p.shape[0]} windows, n_fail={n_fail}"))
    return rows


def _append_csv(row):
    """把一行结果追加到 CSV（首次写入时建表头）。只保留 CSV_FIELDS 中的字段。"""
    exists = os.path.exists(CSV_PATH)
    safe = {k: row.get(k, "") for k in CSV_FIELDS}
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(safe)


def main():
    global ARIMA_WINDOWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ETTh1", "Exchange"])
    ap.add_argument("--pred_lens", nargs="+", type=int, default=[96, 192, 336, 720])
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--arima_windows", type=int, default=100,
                    help="ARIMA 评测的子采样窗口数（控制耗时）")
    ap.add_argument("--fresh", action="store_true", help="清空旧 CSV 重新开始")
    args = ap.parse_args()
    ARIMA_WINDOWS = args.arima_windows

    os.makedirs(RESULT_DIR, exist_ok=True)
    if args.fresh and os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)

    existing = {(r["dataset"], int(r["pred_len"])) for r in load()} if os.path.exists(CSV_PATH) else set()
    requested = [(ds, pl) for ds in args.datasets for pl in args.pred_lens]
    if len(set(requested)) != len(requested) or existing.intersection(requested):
        ap.error("Duplicate dataset/horizon. Choose new settings or use --fresh for a new CSV.")
    # An interrupted batch must not leave a stale JSON snapshot beside a partial CSV.
    if os.path.exists(JSON_PATH):
        os.remove(JSON_PATH)
    grand_t0 = time.time()
    for dataset in args.datasets:
        for pred_len in args.pred_lens:
            print(f"\n========== {dataset}  pred_len={pred_len}  (seq_len={args.seq_len}) ==========")
            # 1) 统计基线
            for row in run_statistical(dataset, args.seq_len, pred_len):
                _append_csv(row)
                print(f"  [{row['model']:11s}] MSE={row['MSE']} MAE={row['MAE']} "
                      f"| OT MSE={row['MSE_OT']} MAE={row['MAE_OT']}  ({row['note']})")
            # 2) 神经模型
            for name in NEURAL_MODELS:
                r = train_eval_neural(name, dataset, args.seq_len, pred_len)
                r["note"] = f"epochs_run={r.get('epochs_run')}"
                _append_csv(r)
                print(f"  [{name:11s}] MSE={r['MSE']} MAE={r['MAE']} "
                      f"| OT MSE={r['MSE_OT']} MAE={r['MAE_OT']} "
                      f"| params={r['n_params']:,} time={r['train_time_sec']}s")

    export_json(load())

    print(f"\n全部完成，用时 {time.time() - grand_t0:.1f}s")
    print(f"CSV  -> {CSV_PATH}")
    print(f"JSON -> {JSON_PATH}")


if __name__ == "__main__":
    main()
