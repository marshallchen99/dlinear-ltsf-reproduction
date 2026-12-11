"""Ablation study: Shared vs. Individual linear layers + learned weight export.

Under the exact same protocol as `run_main.py` (seq_len=96, seed=2021):
  1. Compares `DLinear(individual=False)` vs. `DLinear(individual=True)` across
     ETTh1 (7 vars), Weather (21 vars), and Exchange-Rate (8 vars) over horizons
     {96, 192, 336, 720} -> `results/ablation_individual.csv` & `results/ablation_stats.json`.
  2. Saves the learned 96 x 96 `W_seasonal` and `W_trend` weight matrices from
     `DLinear(ETTh1, L=96, T=96, seed=2021)` -> `results/etth1_dlinear_weights.npz`.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exp.trainer import train_eval_neural  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(RESULT_DIR, exist_ok=True)

    datasets = ("ETTh1", "Weather", "Exchange")
    horizons = (96, 192, 336, 720)
    rows = []
    t0 = time.time()

    for ds in datasets:
        for pl in horizons:
            for ind in (False, True):
                need_weights = (ds == "ETTh1" and pl == 96 and not ind)
                out = train_eval_neural(
                    "DLinear", ds, seq_len=96, pred_len=pl, seed=2021,
                    struct_override={"individual": ind},
                    return_model=need_weights,
                )
                if need_weights:
                    r, model = out
                    np.savez_compressed(
                        os.path.join(RESULT_DIR, "etth1_dlinear_weights.npz"),
                        W_seasonal=model.linear_seasonal.weight.detach().cpu().numpy(),
                        W_trend=model.linear_trend.weight.detach().cpu().numpy(),
                        mse=np.array([r["MSE"]], dtype=np.float64),
                        mae=np.array([r["MAE"]], dtype=np.float64),
                    )
                else:
                    r = out
                row = {
                    "dataset": ds, "pred_len": pl, "individual": ind,
                    "MSE": r["MSE"], "MAE": r["MAE"],
                    "MSE_OT": r["MSE_OT"], "MAE_OT": r["MAE_OT"],
                    "n_params": r["n_params"], "train_time_sec": r["train_time_sec"],
                }
                rows.append(row)
                print(
                    f"[{ds:8s} T={pl:3d} ind={str(ind):5s}] MSE={r['MSE']:.4f} MAE={r['MAE']:.4f} "
                    f"OT={r['MSE_OT']:.4f} params={r['n_params']:,} t={r['train_time_sec']}s",
                    flush=True,
                )

    csv_path = os.path.join(RESULT_DIR, "ablation_individual.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dataset", "pred_len", "individual", "MSE", "MAE", "MSE_OT", "MAE_OT", "n_params", "train_time_sec"],
        )
        w.writeheader()
        w.writerows(rows)

    by_key = {(r["dataset"], r["pred_len"], r["individual"]): r for r in rows}
    by_dataset = {}
    total_wins = 0
    for ds in datasets:
        wins = 0
        deltas = []
        for pl in horizons:
            sh = by_key[(ds, pl, False)]["MSE"]
            iv = by_key[(ds, pl, True)]["MSE"]
            deltas.append((iv - sh) / sh * 100.0)
            if iv < sh:
                wins += 1
                total_wins += 1
        by_dataset[ds] = {
            "individual_wins": wins,
            "total": len(horizons),
            "avg_delta_pct": round(float(np.mean(deltas)), 2),
        }

    stats = {
        "individual_vs_shared": {
            "total_individual_wins": total_wins,
            "total_configs": len(datasets) * len(horizons),
            "by_dataset": by_dataset,
        }
    }
    with open(os.path.join(RESULT_DIR, "ablation_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nCompleted {len(rows)} runs in {time.time() - t0:.1f}s")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
