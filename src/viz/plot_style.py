"""
plot_style.py  —— 出版级绘图统一样式
=====================================
统一字体、字号、配色与导出规范，保证所有图表风格一致、达到论文插图质量：
  - 英文/数字：Times New Roman（衬线）
  - 中文：宋体（SimSun）
  - 坐标轴/图例字号统一；300 dpi PNG + 矢量 PDF 双份导出。

字体来源：可通过环境变量 `FONT_DIR` 指定字体目录；若未设置或路径不存在，
自动回退到系统自带的 Liberation Serif / DejaVu Serif 与 Noto Sans CJK。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# ---- 字体文件路径（可通过 FONT_DIR 指定；缺失时自动静默回退到系统衬线字体）----
_FONT_DIR = os.environ.get("FONT_DIR", "")
if not _FONT_DIR:
    for _cand in ("/usr/share/fonts/truetype/msttcorefonts", "/Library/Fonts"):
        if os.path.isdir(_cand):
            _FONT_DIR = _cand
            break
TIMES_PATH = os.path.join(_FONT_DIR, "times.ttf") if _FONT_DIR else ""
TIMES_BD_PATH = os.path.join(_FONT_DIR, "timesbd.ttf") if _FONT_DIR else ""
SIMSUN_PATH = os.path.join(_FONT_DIR, "simsun.ttc") if _FONT_DIR else ""

# ---- 统一字号 ----
FS_TITLE = 13     # 标题
FS_LABEL = 12     # 坐标轴标签
FS_TICK = 10      # 刻度
FS_LEGEND = 10    # 图例

# ---- 统一配色（各模型固定颜色，跨图一致）----
COLORS = {
    "GroundTruth":  "#000000",
    "DLinear":      "#d62728",   # 主线方法用醒目红
    "DLinear-RevIN":"#9467bd",
    "NLinear":      "#ff7f0e",
    "Linear":       "#2ca02c",
    "Transformer":  "#1f77b4",
    "LSTM":         "#17becf",
    "LinearReg":    "#8c564b",
    "Last-Value":   "#7f7f7f",
    "HistMean":     "#bcbd22",
    "ARIMA":        "#e377c2",
}

_FONTS_READY = False
times_prop = None
simsun_prop = None


def init_fonts():
    """注册字体并设置全局 rcParams。返回 (times_prop, simsun_prop)。"""
    global _FONTS_READY, times_prop, simsun_prop
    if _FONTS_READY:
        return times_prop, simsun_prop

    en_name, cn_name = "Liberation Serif", "Noto Sans CJK SC"
    if os.path.exists(TIMES_PATH):
        for p in (TIMES_PATH, TIMES_BD_PATH):
            if os.path.exists(p):
                fm.fontManager.addfont(p)
        en_name = fm.FontProperties(fname=TIMES_PATH).get_name()    # Times New Roman
    else:
        print("[plot_style] 警告：未找到 Times New Roman，回退到 Liberation Serif")

    if os.path.exists(SIMSUN_PATH):
        fm.fontManager.addfont(SIMSUN_PATH)
        cn_name = fm.FontProperties(fname=SIMSUN_PATH).get_name()   # SimSun
    else:
        print("[plot_style] 警告：未找到宋体，回退到 Noto Sans CJK SC")

    # 全局 rcParams：英文走衬线(Times)，中文由 font.sans-serif 兜底；公式用 STIX（接近 Times）
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [en_name, "Liberation Serif", "DejaVu Serif"],
        "font.sans-serif": [cn_name, en_name],
        "axes.unicode_minus": False,          # 正常显示负号
        "mathtext.fontset": "stix",
        "axes.titlesize": FS_TITLE,
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.linewidth": 0.8,
    })

    times_prop = fm.FontProperties(fname=TIMES_PATH) if os.path.exists(TIMES_PATH) else fm.FontProperties()
    simsun_prop = fm.FontProperties(fname=SIMSUN_PATH) if os.path.exists(SIMSUN_PATH) else fm.FontProperties()
    _FONTS_READY = True
    return times_prop, simsun_prop


def cn(size=FS_LABEL, bold=False):
    """返回指定字号的中文（宋体）FontProperties，用于含中文的文本/标签。"""
    init_fonts()
    p = fm.FontProperties(fname=SIMSUN_PATH) if os.path.exists(SIMSUN_PATH) else fm.FontProperties()
    p.set_size(size)
    if bold:
        p.set_weight("bold")
    return p


def en(size=FS_LABEL, bold=False):
    """Return a Times New Roman FontProperties of the given size (English labels)."""
    init_fonts()
    path = TIMES_BD_PATH if bold and os.path.exists(TIMES_BD_PATH) else TIMES_PATH
    p = fm.FontProperties(fname=path) if os.path.exists(path) else fm.FontProperties(family="serif")
    p.set_size(size)
    if bold:
        p.set_weight("bold")
    return p


def color(model):
    return COLORS.get(model, "#333333")


def save(fig, name, outdir="figures"):
    """同时导出 300 dpi PNG 与矢量 PDF。"""
    os.makedirs(outdir, exist_ok=True)
    png = os.path.join(outdir, name + ".png")
    pdf = os.path.join(outdir, name + ".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")          # PDF 矢量
    plt.close(fig)
    return png, pdf
