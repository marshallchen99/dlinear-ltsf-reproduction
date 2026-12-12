"""
make_figures.py  —— 阶段 5 出版级可视化
========================================
基于已落盘的真实实验结果生成 4 类图（每张同时导出 300dpi PNG + 矢量 PDF 到 figures/；图中文字均为英文）：

  fig1_prediction_curve   预测曲线对比：真实值 vs DLinear / Transformer（在 OT 目标列上直观对比）
  fig2_main_results       主结果对比：各模型在 4 数据集上随预测步长变化的 MSE 折线（2×2 子图）
  fig3_lookback           回看窗口敏感性：DLinear/NLinear/Transformer 的 MSE 随 seq_len 变化
  fig4_efficiency         同一配置下各模型的测试误差、参数量和耗时

数据来源：
  - 表格类图读 results/main_results.csv、lookback_sensitivity.csv；
  - 预测曲线读取 results/etth1_forecast.csv。使用 --refit 可重新训练并导出同一测试窗口。

用法：
    python src/viz/make_figures.py                # 全部
    python src/viz/make_figures.py --only fig3    # 单张
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viz import plot_style as st

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")
FIG_DIR = os.path.join(PROJ, "figures")

DATASETS = ["ETTh1", "ETTm1", "Weather", "Exchange"]
PRED_LENS = [96, 192, 336, 720]


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ===========================================================================
# 图1：预测曲线对比（真实值 vs DLinear vs Transformer），ETTh1 的 OT 列
# ===========================================================================
FORECAST_PATH = os.path.join(RESULT_DIR, "etth1_forecast.csv")


def export_forecast():
    """Fit both models and save the middle test window, not a hand-picked example."""
    from data_provider.data_loader import build_dataset
    from exp.trainer import train_eval_neural
    import torch

    test = build_dataset("ETTh1", "data", "test", 96, 48, 96, features="M")
    idx = len(test) // 2
    x, y, _, _ = test[idx]
    predictions = {}
    for name in ("DLinear", "Transformer"):
        metrics, model = train_eval_neural(name, "ETTh1", 96, 96, seed=2021,
                                           return_model=True, verbose=True)
        with torch.no_grad():
            predictions[name] = model(torch.as_tensor(x).unsqueeze(0))[0, :, -1].numpy()
        print(f"{name}: window {idx}, full test MSE={metrics['MSE']}, "
              f"OT MSE={metrics['MSE_OT']}, training={metrics['train_time_sec']}s")
    with open(FORECAST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "OT", *predictions])
        for step, value in enumerate(x[:, -1], -96):
            writer.writerow([step, value, "", ""])
        for step, value in enumerate(y[-96:, -1]):
            writer.writerow([step, value, *(p[step] for p in predictions.values())])


def fig_prediction_curve():
    rows = load_csv(FORECAST_PATH)
    steps = np.array([int(r["step"]) for r in rows])
    ot = np.array([float(r["OT"]) for r in rows])
    future = steps >= 0
    st.init_fonts()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(steps[~future], ot[~future], color="#555555", lw=1.2, label="History")
    ax.plot(steps[future], ot[future], color=st.color("GroundTruth"), lw=1.8, label="Observed")
    for name, style in (("DLinear", "--"), ("Transformer", ":")):
        pred = np.array([float(r[name]) for r in rows if int(r["step"]) >= 0])
        mse = np.mean((pred - ot[future]) ** 2)
        ax.plot(steps[future], pred, color=st.color(name), lw=1.6, ls=style,
                label=f"{name} (window MSE {mse:.4f})")
    ax.axvline(-0.5, color="gray", lw=0.8, alpha=0.6)
    ax.set_xlabel("Hour relative to first forecast")
    ax.set_ylabel("OT (z-score normalized)")
    ax.set_title("ETTh1: 96-hour forecast of oil temperature (OT)")
    ax.legend(loc="best", framealpha=0.9)
    return st.save(fig, "fig1_prediction_curve")


# ===========================================================================
# 图2：主结果——各模型 MSE 随预测步长变化（2×2 子图，每数据集一格）
# ===========================================================================
def fig_main_results():
    rows = load_csv(os.path.join(RESULT_DIR, "main_results.csv"))
    models = ["DLinear", "NLinear", "Linear", "Transformer", "LSTM", "LinearReg"]

    def get(ds, m, pl):
        for r in rows:
            if r["dataset"] == ds and r["model"] == m and int(r["pred_len"]) == pl:
                return fnum(r["MSE"])
        return None

    st.init_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, ds in zip(axes.flat, DATASETS):
        for m, marker in zip(models, ("o", "v", "s", "D", "^", "x")):
            ys = [get(ds, m, pl) for pl in PRED_LENS]
            if any(v is None for v in ys):
                raise ValueError(f"Missing {ds} results for {m}")
            ax.plot(PRED_LENS, ys, marker=marker, ms=4, lw=1.6 if m == "DLinear" else 1.1,
                    color=st.color(m), label=m,
                    zorder=5 if m == "DLinear" else 3)
        ax.set_title(ds)
        ax.set_xlabel("Prediction length")
        ax.set_ylabel("MSE")
        ax.set_xticks(PRED_LENS)
    # 共享图例放在底部
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Multivariate test MSE vs. prediction length (lower is better)", fontsize=st.FS_TITLE + 1)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    return st.save(fig, "fig2_main_results")


# ===========================================================================
# 图3：回看窗口敏感性曲线
# ===========================================================================
def fig_lookback():
    rows = load_csv(os.path.join(RESULT_DIR, "lookback_sensitivity.csv"))
    lookbacks = sorted({int(r["seq_len"]) for r in rows})
    models = ["DLinear", "NLinear", "Transformer"]

    def get(m, L):
        for r in rows:
            if r["model"] == m and int(r["seq_len"]) == L:
                return fnum(r["MSE"])
        return None

    st.init_fonts()
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, marker in zip(models, ("o", "s", "^")):
        ys = [get(m, L) for L in lookbacks]
        ax.plot(lookbacks, ys, marker=marker, ms=5, lw=1.8, color=st.color(m), label=m)
    ax.set_xlabel("Look-back length in hours (log scale)")
    ax.set_ylabel("MSE")
    ax.set_xscale("log", base=2)
    ax.set_xticks(lookbacks, labels=lookbacks)
    ax.set_title("Look-back sensitivity (ETTh1, horizon 96)")
    ax.legend(loc="best", framealpha=0.9)
    best = min(lookbacks, key=lambda L: get("DLinear", L))
    ax.annotate(f"DLinear minimum: {get('DLinear', best):.4f} at L={best}",
                xy=(best, get("DLinear", best)), xytext=(0.59, 0.16),
                textcoords="axes fraction", fontsize=9,
                arrowprops=dict(arrowstyle="->", color=st.color("DLinear"), lw=1))
    return st.save(fig, "fig3_lookback")


# ===========================================================================
# 图4：同一行展示一个模型的误差、参数量和耗时，避免相近点互相遮挡
# ===========================================================================
def fig_efficiency():
    rows = load_csv(os.path.join(RESULT_DIR, "main_results.csv"))
    # 取一个代表配置：ETTh1, pred_len=96（神经模型 + LinearReg）
    sel = [r for r in rows if r["dataset"] == "ETTh1" and int(r["pred_len"]) == 96
           and r["model"] in ("DLinear", "NLinear", "Linear", "Transformer", "LSTM", "LinearReg")]

    st.init_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, layout="constrained")
    sel.sort(key=lambda r: float(r["MSE"]))
    names = [r["model"] for r in sel]
    metrics = [("MSE", "Test MSE", ".4f"), ("n_params", "Parameters", ",.0f"),
               ("train_time_sec", "Recorded time (s)", ".2f")]
    for ax, (key, title, fmt) in zip(axes, metrics):
        values = [float(r[key]) for r in sel]
        bars = ax.barh(names, values, height=.55, color=[st.color(n) for n in names])
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, fontsize=10)
        ax.set_xlim(0, max(values) * 1.42)
        ax.set_title(title, fontsize=12)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].invert_yaxis()
    fig.suptitle("ETTh1  ·  96 hours of history, 96 hours ahead", fontsize=14)
    return st.save(fig, "fig4_efficiency")


FIGS = {
    "fig1": fig_prediction_curve,
    "fig2": fig_main_results,
    "fig3": fig_lookback,
    "fig4": fig_efficiency,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(FIGS), default=None)
    ap.add_argument("--refit", action="store_true", help="Retrain both models for fig1")
    args = ap.parse_args()
    if args.refit:
        if args.only not in (None, "fig1"):
            ap.error("--refit applies only to fig1")
        export_forecast()
    os.makedirs(FIG_DIR, exist_ok=True)
    todo = [args.only] if args.only else list(FIGS)
    for key in todo:
        png, pdf = FIGS[key]()
        print(f"[{key}] 已导出 {os.path.basename(png)} + {os.path.basename(pdf)}")
    print("阶段5 图表生成完成 ->", FIG_DIR)


if __name__ == "__main__":
    main()
