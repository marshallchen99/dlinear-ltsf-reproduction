#!/usr/bin/env python3
"""Plot Extension B: DLinear vs. DLinear + RevIN on ETTh1 and Exchange-Rate.

Reads committed benchmark numbers from `results/revin_compare.csv` and writes
`figures/fig5_revin_comparison.png` (300 dpi).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "results" / "revin_compare.csv"
OUT_PATH = ROOT / "figures" / "fig5_revin_comparison.png"


def load_revin_rows():
    rows = {}
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["pred_len"]), row["model"])
            rows[key] = (float(row["MSE"]), float(row["MSE_OT"]))
    return rows


def main():
    data = load_revin_rows()
    horizons = [96, 192, 336, 720]
    x = np.arange(len(horizons))
    w = 0.35

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), dpi=300)
    c_base = "#d62728"
    c_revin = "#6c4aa6"

    panels = [
        (axes[0, 0], "ETTh1", 0, "(a) ETTh1 — Multivariate MSE (All 7 Vars)", 0.68),
        (axes[0, 1], "ETTh1", 1, "(b) ETTh1 — Target Column OT MSE", 0.56),
        (axes[1, 0], "Exchange", 0, "(c) Exchange-Rate — Multivariate MSE (All 8 Vars)", 1.12),
        (axes[1, 1], "Exchange", 1, "(d) Exchange-Rate — Target Column OT MSE", 1.02),
    ]

    for ax, ds, col_idx, title, ymax in panels:
        v_base = [data[(ds, h, "DLinear")][col_idx] for h in horizons]
        v_rev = [data[(ds, h, "DLinear-RevIN")][col_idx] for h in horizons]

        b1 = ax.bar(x - w / 2, v_base, w, color=c_base, alpha=0.88, label="DLinear")
        b2 = ax.bar(x + w / 2, v_rev, w, color=c_revin, alpha=0.90, label="DLinear + RevIN")

        ax.set_xticks(x)
        ax.set_xticklabels([f"T={h}" for h in horizons], fontsize=9.5)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Test MSE (lower is better)", fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)

        for bar_b, bar_r, vb, vr in zip(b1, b2, v_base, v_rev):
            pct = (vr - vb) / vb * 100.0
            sign = "+" if pct > 0 else ""
            color = "#1b7a68" if pct < 0 else "#9e2a2b"
            ax.text(bar_b.get_x() + bar_b.get_width() / 2, vb + ymax * 0.015, f"{vb:.3f}",
                    ha="center", va="bottom", fontsize=7.8, color="#555555")
            ax.text(bar_r.get_x() + bar_r.get_width() / 2, vr + ymax * 0.015, f"{vr:.3f}\n({sign}{pct:.1f}%)",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=color)

        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Extension B: Conditional Effect of RevIN on DLinear (Look-Back L = 96)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
