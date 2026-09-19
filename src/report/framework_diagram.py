"""
framework_diagram.py  —— DLinear 模型框架图
============================================================
用 matplotlib 绘制 DLinear 的整体架构示意图（非占位图），导出 300dpi PNG + 矢量 PDF。

结构：输入窗口 → 序列分解(滑动平均) → {季节项, 趋势项} → 两路线性层 → 相加 → 预测窗口。
"""

import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from viz import plot_style as st

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG_DIR = os.path.join(PROJ, "figures")


def _box(ax, xy, w, h, text, fc, fontprop, ec="#333333", fs=11):
    x, y = xy
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                         linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(box)
    fp = fontprop.copy() if hasattr(fontprop, "copy") else fontprop
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontproperties=fontprop, fontsize=fs, zorder=3)


def _arrow(ax, p0, p1, color="#333333"):
    ar = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14,
                         lw=1.4, color=color, zorder=1)
    ax.add_patch(ar)


def main():
    st.init_fonts()
    en = st.en
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")

    blue, green, orange, red, gray = "#cfe3f7", "#d7f0d5", "#ffe6cc", "#f8d0d0", "#eeeeee"

    # 输入
    _box(ax, (0.3, 2.4), 1.8, 1.2, "Input window\n$X$  (L×C)", blue, en(11))
    # 分解
    _box(ax, (2.9, 2.4), 2.0, 1.2, "Series decomp.\n(moving avg.)", gray, en(11))
    # 季节 / 趋势
    _box(ax, (5.6, 3.5), 1.9, 1.0, "Seasonal  $X_s$", green, en(11))
    _box(ax, (5.6, 1.3), 1.9, 1.0, "Trend  $X_t$", orange, en(11))
    # 两路线性层
    _box(ax, (8.0, 3.5), 1.9, 1.0, "Linear  $W_s$\n(L→T)", green, en(10))
    _box(ax, (8.0, 1.3), 1.9, 1.0, "Linear  $W_t$\n(L→T)", orange, en(10))
    # 相加
    _box(ax, (10.3, 2.4), 1.4, 1.2, "Sum\n$\\oplus$", red, en(12))

    # 箭头
    _arrow(ax, (2.1, 3.0), (2.9, 3.0))
    _arrow(ax, (4.9, 3.2), (5.6, 4.0))   # 分解→季节
    _arrow(ax, (4.9, 2.8), (5.6, 1.8))   # 分解→趋势
    _arrow(ax, (7.5, 4.0), (8.0, 4.0))   # 季节→线性
    _arrow(ax, (7.5, 1.8), (8.0, 1.8))   # 趋势→线性
    _arrow(ax, (9.9, 4.0), (10.6, 3.62))  # 季节线性→相加
    _arrow(ax, (9.9, 1.8), (10.6, 2.38))  # 趋势线性→相加
    # 输出（Y-hat 用 mathtext 渲染）
    _arrow(ax, (11.0, 2.4), (11.0, 1.4))
    ax.text(11.0, 1.05, r"Forecast  $\hat{Y}$ (T×C)", ha="center", va="center",
            fontproperties=en(11, bold=True))

    ax.set_title("DLinear framework (series decomposition + two linear maps)",
                 fontproperties=en(13), pad=10)
    os.makedirs(FIG_DIR, exist_ok=True)
    png, pdf = st.save(fig, "fig0_framework")
    print("已导出", os.path.basename(png), "+", os.path.basename(pdf))


if __name__ == "__main__":
    main()
