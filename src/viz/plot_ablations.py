#!/usr/bin/env python3
"""Plot learned DLinear weight matrices (ETTh1) and Shared vs. Individual ablation.

Reads:
  - `results/etth1_dlinear_weights.npz` (96 x 96 W_seasonal and W_trend)
  - `results/ablation_individual.csv`   (Shared vs. Individual across ETTh1, Weather, Exchange)

Writes:
  - `figures/fig6_weights_and_individual.png` (300 dpi)
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
OUT_PATH = ROOT / "figures" / "fig6_weights_and_individual.png"


def load_individual():
    rows = {}
    with (RESULTS / "ablation_individual.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ind = r["individual"].strip().lower() == "true"
            rows[(r["dataset"], int(r["pred_len"]), ind)] = float(r["MSE"])
    return rows


def main():
    w_npz = np.load(RESULTS / "etth1_dlinear_weights.npz")
    W_s = w_npz["W_seasonal"]  # (T=96, L=96)
    W_t = w_npz["W_trend"]     # (T=96, L=96)
    ind_data = load_individual()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "figure.facecolor": "white",
    })

    fig = plt.figure(figsize=(13.4, 7.8), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.28)

    # Top row: Learned W_seasonal & W_trend (span 1.5 cols each via subgridspec)
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.26)
    ax_s = fig.add_subplot(gs_top[0, 0])
    ax_t = fig.add_subplot(gs_top[0, 1])

    vmax_s = float(np.percentile(np.abs(W_s), 99))
    im_s = ax_s.imshow(W_s, cmap="RdBu_r", vmin=-vmax_s, vmax=vmax_s, aspect="auto", origin="upper")
    ax_s.set_title("(a) Learned Seasonal Weights W_s (ETTh1, L=96 -> T=96)", fontsize=10.5, fontweight="bold", pad=7)
    ax_s.set_xlabel("Look-Back Step (0 = oldest, 95 = most recent)", fontsize=9.0)
    ax_s.set_ylabel("Forecast Horizon Step", fontsize=9.0)
    ax_s.set_xticks([0, 24, 48, 72, 95])
    ax_s.set_yticks([0, 24, 48, 72, 95])
    cb_s = fig.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.03)
    cb_s.ax.tick_params(labelsize=8)

    vmax_t = float(np.percentile(np.abs(W_t), 99))
    im_t = ax_t.imshow(W_t, cmap="RdBu_r", vmin=-vmax_t, vmax=vmax_t, aspect="auto", origin="upper")
    ax_t.set_title("(b) Learned Trend Weights W_t (ETTh1, L=96 -> T=96)", fontsize=10.5, fontweight="bold", pad=7)
    ax_t.set_xlabel("Look-Back Step (0 = oldest, 95 = most recent)", fontsize=9.0)
    ax_t.set_ylabel("Forecast Horizon Step", fontsize=9.0)
    ax_t.set_xticks([0, 24, 48, 72, 95])
    ax_t.set_yticks([0, 24, 48, 72, 95])
    cb_t = fig.colorbar(im_t, ax=ax_t, fraction=0.046, pad=0.03)
    cb_t.ax.tick_params(labelsize=8)

    # Bottom row: Shared vs Individual DLinear across ETTh1, Weather, Exchange
    horizons = [96, 192, 336, 720]
    x = np.arange(len(horizons))
    w = 0.35
    c_shared = "#d62728"
    c_indiv = "#1f77b4"

    panels = [
        (0, "ETTh1", "(c) ETTh1 (7 vars): Shared vs. Individual"),
        (1, "Weather", "(d) Weather (21 vars): Shared vs. Individual"),
        (2, "Exchange", "(e) Exchange (8 vars): Shared vs. Individual"),
    ]
    for col, ds, title in panels:
        ax = fig.add_subplot(gs[1, col])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.28)

        v_sh = [ind_data[(ds, h, False)] for h in horizons]
        v_in = [ind_data[(ds, h, True)] for h in horizons]
        ymax = max(v_sh + v_in) * 1.28

        b1 = ax.bar(x - w / 2, v_sh, w, color=c_shared, alpha=0.88, label="Shared (ind=False)")
        b2 = ax.bar(x + w / 2, v_in, w, color=c_indiv, alpha=0.90, label="Individual (ind=True)")

        ax.set_xticks(x)
        ax.set_xticklabels([f"T={h}" for h in horizons], fontsize=8.8)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Multivariate Test MSE", fontsize=9.0)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=7)

        for xi, vs, vi in zip(x, v_sh, v_in):
            pct = (vi - vs) / vs * 100.0
            sign = "+" if pct > 0 else ""
            col_txt = "#1b7a68" if pct < 0 else "#9e2a2b"
            ax.text(xi - 0.03, vs + ymax * 0.015, f"{vs:.3f}",
                    ha="right", va="bottom", fontsize=7.1, color="#555555")
            ax.text(xi + 0.03, vi + ymax * 0.015, f"{vi:.3f}\n{sign}{pct:.1f}%",
                    ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=col_txt)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "DLinear Interpretability & Architecture Ablation: Learned Temporal Weights and Channel Sharing",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
