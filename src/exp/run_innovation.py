"""
run_innovation.py  —— 阶段 4 创新点实验
========================================
两个创新点，结果全部落盘到 results/：

【实验 A】回看窗口敏感性分析（look-back sensitivity）
  固定 pred_len，扫 seq_len ∈ {24,48,96,192,336,720}，对比 DLinear / NLinear / Transformer
  的测试 MSE 随历史窗口长度的变化，复现论文“加长历史窗口时线性模型通常受益、
  Transformer 不一定”的现象。-> results/lookback_sensitivity.csv

【实验 B】DLinear vs DLinear+RevIN
  在分布漂移明显的 Exchange 与相对平稳的 ETTh1 上，固定 seq_len=96，扫 4 个 pred_len，
  对比原版 DLinear 与加了 RevIN 的版本。-> results/revin_compare.csv

【自检】RevIN 可逆性：norm 后再 denorm 应还原输入（数值级误差）。

用法：
    python src/exp/run_innovation.py                 # 跑全部
    python src/exp/run_innovation.py --only revin    # 只跑 B（+自检）
    python src/exp/run_innovation.py --only lookback  # 只跑 A
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model, RevIN
from exp.trainer import train_eval_neural

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")

LOOKBACKS = [24, 48, 96, 192, 336, 720]
PRED_LENS = [96, 192, 336, 720]


# ---------------------------------------------------------------------------
# RevIN 可逆性自检
# ---------------------------------------------------------------------------
def revin_invertibility_check():
    torch.manual_seed(0)
    C = 7
    x = torch.randn(4, 96, C) * 5 + 10        # 带明显均值/尺度
    rev = RevIN(C, affine=True)
    # 让 affine 参数非平凡
    with torch.no_grad():
        rev.affine_weight.mul_(1.3)
        rev.affine_bias.add_(0.7)
    xn = rev(x, "norm")
    xr = rev(xn, "denorm")
    max_err = float((x - xr).abs().max())
    return {"max_reconstruction_err": max_err, "ok": bool(max_err < 1e-4)}


# ---------------------------------------------------------------------------
# 实验 A：回看窗口敏感性
# ---------------------------------------------------------------------------
def run_lookback(dataset="ETTh1", pred_len=96, models=("DLinear", "NLinear", "Transformer")):
    path = os.path.join(RESULT_DIR, "lookback_sensitivity.csv")
    fields = ["dataset", "model", "pred_len", "seq_len", "MSE", "MAE", "n_params", "train_time_sec"]
    rows = []
    write_header = not os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if write_header:
        w.writeheader()

    print(f"\n===== 实验A 回看窗口敏感性  {dataset}  pred_len={pred_len} =====")
    for model in models:
        for L in LOOKBACKS:
            r = train_eval_neural(model, dataset, L, pred_len)
            row = {"dataset": dataset, "model": model, "pred_len": pred_len, "seq_len": L,
                   "MSE": r["MSE"], "MAE": r["MAE"], "n_params": r["n_params"],
                   "train_time_sec": r["train_time_sec"]}
            rows.append(row); w.writerow(row); f.flush()
            print(f"  [{model:12s} L={L:3d}] MSE={r['MSE']:.4f} MAE={r['MAE']:.4f} "
                  f"params={r['n_params']:,} t={r['train_time_sec']}s")
    f.close()
    return rows


# ---------------------------------------------------------------------------
# 实验 B：DLinear vs DLinear+RevIN
# ---------------------------------------------------------------------------
def run_revin_compare(datasets=("Exchange", "ETTh1"), seq_len=96):
    path = os.path.join(RESULT_DIR, "revin_compare.csv")
    fields = ["dataset", "model", "seq_len", "pred_len", "MSE", "MAE",
              "MSE_OT", "MAE_OT", "n_params", "train_time_sec"]
    rows = []
    write_header = not os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    if write_header:
        w.writeheader()

    for dataset in datasets:
        print(f"\n===== 实验B DLinear vs DLinear+RevIN  {dataset}  seq_len={seq_len} =====")
        for pl in PRED_LENS:
            for model in ["DLinear", "DLinear-RevIN"]:
                r = train_eval_neural(model, dataset, seq_len, pl)
                row = {k: r[k] for k in ["dataset", "model", "seq_len", "pred_len",
                                          "MSE", "MAE", "MSE_OT", "MAE_OT",
                                          "n_params", "train_time_sec"]}
                rows.append(row); w.writerow(row); f.flush()
                print(f"  [{model:13s} pl={pl:3d}] MSE={r['MSE']:.4f} MAE={r['MAE']:.4f} "
                      f"| OT MSE={r['MSE_OT']:.4f}")
    f.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lookback", "revin"], default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True)

    if args.fresh:
        for fn in ["lookback_sensitivity.csv", "revin_compare.csv"]:
            p = os.path.join(RESULT_DIR, fn)
            if os.path.exists(p):
                os.remove(p)

    summary = {}

    # RevIN 自检（总是先跑，很快）
    if args.only in (None, "revin"):
        inv = revin_invertibility_check()
        summary["revin_invertibility"] = inv
        print(f"[RevIN 可逆性自检] max_err={inv['max_reconstruction_err']:.2e} ok={inv['ok']}")

    if args.only in (None, "lookback"):
        summary["lookback"] = run_lookback("ETTh1", pred_len=96)

    if args.only in (None, "revin"):
        summary["revin_compare"] = run_revin_compare(("Exchange", "ETTh1"), seq_len=96)

    with open(os.path.join(RESULT_DIR, "phase4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n阶段4 实验完成，汇总写入 results/phase4_summary.json")


if __name__ == "__main__":
    main()
