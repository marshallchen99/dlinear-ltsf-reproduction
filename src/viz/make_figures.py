"""
make_figures.py  —— 阶段 5 出版级可视化
========================================
基于已落盘的真实实验结果生成 4 类图（每张同时导出 300dpi PNG + 矢量 PDF 到 figures/；图中文字均为英文）：

  fig1_prediction_curve   预测曲线对比：真实值 vs DLinear / Transformer（在 OT 目标列上直观对比）
  fig2_main_results       主结果对比：各模型在 4 数据集上随预测步长变化的 MSE 折线（2×2 子图）
  fig3_lookback           回看窗口敏感性：DLinear/NLinear/Transformer 的 MSE 随 seq_len 变化
  fig4_efficiency         效率对比：参数量 vs 测试 MSE 气泡图 + 训练时间柱状（双面板）

数据来源：
  - 表格类图读 results/main_results.csv、lookback_sensitivity.csv；
  - 预测曲线需要逐点预测，故现场用统一引擎重训 DLinear/Transformer（ETTh1, pred_len=96）取一段测试窗口。
    （模型小、单配置秒级；为可复现固定随机种子。）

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
def fig_prediction_curve():
    from data_provider.data_loader import build_dataset
    from exp.trainer import train_eval_neural
    import torch
    from models import build_model
    from utils.tools import set_seed

    dataset, seq_len, pred_len = "ETTh1", 96, 96
    set_seed(2021)

    # 重训两个模型并各自抓同一段测试窗口的预测（OT 列）
    def fit_and_predict(name):
        # 直接复用引擎训练，再手动对某个测试样本预测
        from data_provider.data_loader import build_dataset as bds
        set_seed(2021)
        r = train_eval_neural(name, dataset, seq_len, pred_len)  # 训练并存权重
        ckpt = os.path.join("checkpoints", f"{name}_{dataset}_{seq_len}_{pred_len}.pth")
        test_ds = bds(dataset, "data", "test", seq_len, 48, pred_len, features="M")
        channels = test_ds.data_x.shape[1]
        struct = {"Transformer": dict(d_model=64, n_heads=4, e_layers=2, d_ff=128, dropout=0.1),
                  "DLinear": dict(kernel_size=25)}.get(name, {})
        model = build_model(name, seq_len, pred_len, channels, **struct)
        model.load_state_dict(torch.load(ckpt))
        model.eval()
        # 选一个有代表性的测试样本（取测试集中部）
        idx = len(test_ds) // 2
        x, y, _, _ = test_ds[idx]
        with torch.no_grad():
            pred = model(torch.tensor(x).unsqueeze(0)).squeeze(0).numpy()
        hist = x[:, -1]                       # 历史 OT
        true = y[-pred_len:, -1]              # 未来真实 OT
        pr = pred[:, -1]                      # 未来预测 OT
        return hist, true, pr, r["MSE"]

    h_dl, t_dl, p_dl, mse_dl = fit_and_predict("DLinear")
    h_tf, t_tf, p_tf, mse_tf = fit_and_predict("Transformer")

    st.init_fonts()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    hx = np.arange(-seq_len, 0)
    fx = np.arange(0, pred_len)
    # 历史段
    ax.plot(hx, h_dl, color="#444444", lw=1.2, label="History")
    # 未来真值与两模型预测
    ax.plot(fx, t_dl, color=st.color("GroundTruth"), lw=2.0, label="Ground Truth")
    ax.plot(fx, p_dl, color=st.color("DLinear"), lw=1.6, ls="--",
            label=f"DLinear (MSE={mse_dl:.3f})")
    ax.plot(fx, p_tf, color=st.color("Transformer"), lw=1.6, ls=":",
            label=f"Transformer (MSE={mse_tf:.3f})")
    ax.axvline(0, color="gray", lw=0.8, alpha=0.6)
    ax.set_xlabel("Time step  (negative = look-back, positive = forecast)")
    ax.set_ylabel("OT (z-score normalized)")
    ax.set_title("ETTh1: forecasts of the OT column (look-back 96 → horizon 96)")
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
        for m in models:
            ys = [get(ds, m, pl) for pl in PRED_LENS]
            if any(v is None for v in ys):
                continue
            ax.plot(PRED_LENS, ys, marker="o", ms=4, lw=1.6 if m == "DLinear" else 1.1,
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
    for m in models:
        ys = [get(m, L) for L in lookbacks]
        ax.plot(lookbacks, ys, marker="s", ms=5, lw=1.8, color=st.color(m), label=m)
    ax.set_xlabel("Look-back window length (seq_len)")
    ax.set_ylabel("MSE")
    ax.set_xticks(lookbacks)
    ax.set_title("Look-back sensitivity (ETTh1, horizon 96)")
    ax.legend(loc="best", framealpha=0.9)
    # 标注：线性模型随窗口增大而改善
    ax.annotate("Linear models improve\nwith longer look-back",
                xy=(336, get("DLinear", 336)), xytext=(390, get("DLinear", 336) + 0.10),
                fontsize=9,
                arrowprops=dict(arrowstyle="->", color=st.color("DLinear"), lw=1))
    return st.save(fig, "fig3_lookback")


# ===========================================================================
# 图4：效率对比（参数量 vs MSE 气泡 + 训练时间柱状）
# ===========================================================================
def fig_efficiency():
    rows = load_csv(os.path.join(RESULT_DIR, "main_results.csv"))
    # 取一个代表配置：ETTh1, pred_len=96（神经模型 + LinearReg）
    sel = [r for r in rows if r["dataset"] == "ETTh1" and int(r["pred_len"]) == 96
           and r["model"] in ("DLinear", "NLinear", "Linear", "Transformer", "LSTM", "LinearReg")]

    st.init_fonts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # 左：参数量(对数) vs MSE，气泡大小=训练时间
    # 多个线性模型在左下角高度重叠，给每个模型手动指定标注偏移方向，避免文字叠压
    label_offset = {
        "DLinear":     (6, 6),
        "NLinear":     (6, -14),
        "Linear":      (-46, -14),
        "LinearReg":   (-52, 8),
        "Transformer": (8, 6),
        "LSTM":        (-30, 8),
    }
    for r in sel:
        p = fnum(r["n_params"]); mse = fnum(r["MSE"]); t = fnum(r["train_time_sec"])
        if p is None or p <= 0:
            continue
        ax1.scatter(p, mse, s=max(40, t * 6), color=st.color(r["model"]),
                    alpha=0.75, edgecolors="k", linewidths=0.5, zorder=4)
        dx, dy = label_offset.get(r["model"], (5, 4))
        ax1.annotate(r["model"], (p, mse), fontproperties=st.times_prop,
                     fontsize=8.5, xytext=(dx, dy), textcoords="offset points", zorder=6)
    ax1.set_xscale("log")
    ax1.set_xlim(left=1.5e3)
    ax1.margins(y=0.12)
    ax1.set_xlabel("Number of parameters (log scale)")
    ax1.set_ylabel("MSE")
    ax1.set_title("MSE vs. model size (bubble size = training time)")

    # 右：训练时间柱状（对数）
    names = [r["model"] for r in sel]
    times = [fnum(r["train_time_sec"]) for r in sel]
    bars = ax2.bar(range(len(names)), times,
                   color=[st.color(n) for n in names], edgecolor="k", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=30, ha="right", fontproperties=st.times_prop)
    ax2.set_ylabel("Training time (s, log scale)")
    ax2.set_title("Training time (ETTh1, horizon 96)")
    for b, t in zip(bars, times):
        ax2.text(b.get_x() + b.get_width() / 2, t, f"{t:.0f}s" if t >= 1 else f"{t:.1f}s",
                 ha="center", va="bottom", fontproperties=st.times_prop, fontsize=8)
    fig.tight_layout()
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
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    todo = [args.only] if args.only else list(FIGS)
    for key in todo:
        png, pdf = FIGS[key]()
        print(f"[{key}] 已导出 {os.path.basename(png)} + {os.path.basename(pdf)}")
    print("阶段5 图表生成完成 ->", FIG_DIR)


if __name__ == "__main__":
    main()
