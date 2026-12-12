"""
make_table.py  —— 阶段 3 主结果整理
====================================
读取 results/main_results.csv，整理成：
  1) results/main_table.md   ：报告用的多变量 MSE/MAE 对比表（按数据集分块，模型为列）
  2) results/main_table_ot.md：仅目标列 OT 的对比表（ARIMA 子采样，仅供参考）
  3) results/summary_stats.json：DLinear 相对 Transformer/LSTM 的胜率等关键统计

不重新跑实验，只读取已落盘的真实结果。
"""

import csv
import json
import os

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")
CSV_PATH = os.path.join(RESULT_DIR, "main_results.csv")

# 报告里展示的模型顺序（多变量表不含 ARIMA，因其为单变量）
MV_MODELS = ["Last-Value", "HistMean", "LinearReg", "Transformer", "LSTM",
             "Linear", "NLinear", "DLinear"]
OT_MODELS = ["Last-Value", "HistMean", "LinearReg", "ARIMA", "Transformer", "LSTM",
             "Linear", "NLinear", "DLinear"]
DATASETS = ["ETTh1", "ETTm1", "Weather", "Exchange"]
PRED_LENS = [96, 192, 336, 720]


def load():
    rows = []
    with open(CSV_PATH, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def export_json(rows):
    """Mirror the entire CSV, including earlier batches and optional neural epoch counts."""
    records = []
    for row in rows:
        record = dict(row)
        for key in ("seq_len", "pred_len", "n_params", "n_test", "channels"):
            if row[key]:
                record[key] = int(row[key])
        for key in ("MSE", "MAE", "MSE_OT", "MAE_OT", "train_time_sec"):
            if row[key]:
                record[key] = float(row[key])
        if row["note"].startswith("epochs_run="):
            record["epochs_run"] = int(row["note"].split("=")[1])
        records.append(record)
    with open(os.path.join(RESULT_DIR, "main_results.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def _get(rows, dataset, model, pred_len, field):
    for r in rows:
        if r["dataset"] == dataset and r["model"] == model and int(r["pred_len"]) == pred_len:
            v = r[field]
            return float(v) if v not in ("", None) else None
    return None


def _bold_min(values, models):
    """返回每个数值的字符串，最小值加粗（Markdown），None 显示为 '-'。"""
    nums = [v for v, m in zip(values, models) if v is not None and m != "ARIMA"]
    best = min(nums) if nums else None
    out = []
    for v, m in zip(values, models):
        if v is None:
            out.append("-")
        elif m != "ARIMA" and best is not None and abs(v - best) < 1e-9:
            out.append(f"**{v:.4f}**")
        else:
            out.append(f"{v:.4f}")
    return out


def build_table(rows, models, metric_pair, title, note):
    """metric_pair: ('MSE','MAE') 或 ('MSE_OT','MAE_OT')。"""
    lines = [f"### {title}", "", note, ""]
    for ds in DATASETS:
        lines.append(f"#### {ds}")
        lines.append("")
        header = "| Pred-Len | Metric | " + " | ".join(models) + " |"
        sep = "|" + "---|" * (len(models) + 2)
        lines.append(header)
        lines.append(sep)
        for pl in PRED_LENS:
            mse_vals = [_get(rows, ds, m, pl, metric_pair[0]) for m in models]
            mae_vals = [_get(rows, ds, m, pl, metric_pair[1]) for m in models]
            mse_cells = _bold_min(mse_vals, models)
            mae_cells = _bold_min(mae_vals, models)
            lines.append(f"| {pl} | MSE | " + " | ".join(mse_cells) + " |")
            lines.append(f"| {pl} | MAE | " + " | ".join(mae_cells) + " |")
        lines.append("")
    return "\n".join(lines)


def win_stats(rows):
    """统计 DLinear / 线性族 相对 Transformer、LSTM 在多变量 MSE 上的胜率。"""
    configs = [(ds, pl) for ds in DATASETS for pl in PRED_LENS]
    stats = {}
    for deep in ["Transformer", "LSTM"]:
        for lin in ["DLinear", "Linear", "NLinear"]:
            win = 0
            ratios = []
            for ds, pl in configs:
                a = _get(rows, ds, lin, pl, "MSE")
                b = _get(rows, ds, deep, pl, "MSE")
                if a is not None and b is not None:
                    if a < b:
                        win += 1
                    ratios.append(b / a)   # deep 比 lin 差多少倍
            stats[f"{lin}_vs_{deep}"] = {
                "lin_wins": win, "total": len(configs),
                "avg_deep/lin_MSE_ratio": round(sum(ratios) / len(ratios), 2),
            }
    # 主线 DLinear 在多变量 MSE 上的总体名次（每个配置内排名）
    dlinear_ranks = []
    rankable = ["Last-Value", "HistMean", "LinearReg", "Transformer", "LSTM",
                "Linear", "NLinear", "DLinear"]
    for ds, pl in configs:
        vals = [(m, _get(rows, ds, m, pl, "MSE")) for m in rankable]
        vals = [(m, v) for m, v in vals if v is not None]
        vals.sort(key=lambda x: x[1])
        rank = [m for m, _ in vals].index("DLinear") + 1
        dlinear_ranks.append(rank)
    stats["DLinear_mean_rank_MV_MSE"] = round(sum(dlinear_ranks) / len(dlinear_ranks), 2)
    stats["DLinear_ranks_per_config"] = dlinear_ranks
    stats["n_configs"] = len(configs)
    return stats


def main():
    rows = load()
    expected = {(ds, pl, m) for ds in DATASETS for pl in PRED_LENS for m in OT_MODELS}
    keys = {(r["dataset"], int(r["pred_len"]), r["model"]) for r in rows}
    if keys != expected or len(rows) != len(keys) or any(r["seq_len"] != "96" for r in rows):
        raise ValueError("Expected one complete L=96 benchmark grid before generating tables")
    export_json(rows)

    mv_note = "Normalized MSE and MAE across all variables. Bold marks the lowest error in each row."
    ot_note = ("Normalized errors for the OT column. Bold compares methods evaluated on all test windows. "
               "ARIMA uses a subset of windows (see `n_test` in the CSV) and is excluded from the ranking.")

    mv = build_table(rows, MV_MODELS, ("MSE", "MAE"), "Multivariate results", mv_note)
    ot = build_table(rows, OT_MODELS, ("MSE_OT", "MAE_OT"), "Target column (OT)", ot_note)

    with open(os.path.join(RESULT_DIR, "main_table.md"), "w", encoding="utf-8") as f:
        f.write(mv + "\n")
    with open(os.path.join(RESULT_DIR, "main_table_ot.md"), "w", encoding="utf-8") as f:
        f.write(ot + "\n")

    stats = win_stats(rows)
    with open(os.path.join(RESULT_DIR, "summary_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== 关键统计（多变量 MSE）===")
    for k, v in stats.items():
        if k.endswith("_per_config"):
            continue
        print(f"  {k}: {v}")
    print("\n已写出 main_table.md / main_table_ot.md / summary_stats.json")


if __name__ == "__main__":
    main()
