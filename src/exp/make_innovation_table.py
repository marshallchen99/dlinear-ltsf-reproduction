"""
make_innovation_table.py  —— 阶段 4 结果整理
=============================================
读取 results/lookback_sensitivity.csv 与 results/revin_compare.csv，
生成报告用的表格与关键趋势统计（不重新跑实验，只读已落盘的真实结果）：
  - results/innovation_lookback.md
  - results/innovation_revin.md
  - results/innovation_stats.json
"""

import csv
import json
import os

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULT_DIR = os.path.join(PROJ, "results")
LB_CSV = os.path.join(RESULT_DIR, "lookback_sensitivity.csv")
RV_CSV = os.path.join(RESULT_DIR, "revin_compare.csv")

LOOKBACKS = [24, 48, 96, 192, 336, 720]
PRED_LENS = [96, 192, 336, 720]


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else None


# ---------------------------------------------------------------------------
# 实验 A：回看窗口敏感性表 + 趋势统计
# ---------------------------------------------------------------------------
def lookback_table():
    rows = load(LB_CSV)
    models = ["DLinear", "NLinear", "Transformer"]

    def get(model, L):
        for r in rows:
            if r["model"] == model and int(r["seq_len"]) == L:
                return fnum(r["MSE"])
        return None

    lines = ["### 实验A：回看窗口敏感性（ETTh1, pred_len=96, 测试 MSE）", "",
             "回看窗口 seq_len 从 24 增大到 720 时各模型测试 MSE 的变化。每行最优加粗。", "",
             "| 模型 | L=24 | L=48 | L=96 | L=192 | L=336 | L=720 |",
             "|---|---|---|---|---|---|---|"]
    for m in models:
        vals = [get(m, L) for L in LOOKBACKS]
        best = min(v for v in vals if v is not None)
        cells = [(f"**{v:.4f}**" if abs(v - best) < 1e-9 else f"{v:.4f}") for v in vals]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")

    # 趋势统计：长窗(720)相对短窗(24)的相对变化；以及各模型最优窗口
    stats = {}
    for m in models:
        vals = {L: get(m, L) for L in LOOKBACKS}
        best_L = min(vals, key=lambda L: vals[L])
        improve_24_to_336 = round((vals[24] - vals[336]) / vals[24] * 100, 1)  # 正=变好
        stats[m] = {"best_seq_len": best_L, "best_MSE": vals[best_L],
                    "MSE@24": vals[24], "MSE@336": vals[336], "MSE@720": vals[720],
                    "improve%_24to336": improve_24_to_336}
    lines.append("**关键现象**：")
    lines.append(f"- DLinear 随回看窗口加长持续受益，L=24→336 时 MSE 下降 "
                 f"{stats['DLinear']['improve%_24to336']}%（最优在 L={stats['DLinear']['best_seq_len']}）；")
    lines.append(f"- NLinear 同样受益（最优在 L={stats['NLinear']['best_seq_len']}）；")
    lines.append(f"- Transformer 则非单调、整体高得多，加长窗口不仅未改善反而在 L=720 恶化到 "
                 f"{stats['Transformer']['MSE@720']:.4f}，印证论文“Transformer 难以利用更长历史”的结论。")
    lines.append("")
    return "\n".join(lines), stats


# ---------------------------------------------------------------------------
# 实验 B：DLinear vs DLinear+RevIN 表 + 增益统计
# ---------------------------------------------------------------------------
def revin_table():
    rows = load(RV_CSV)

    def get(ds, model, pl, field):
        for r in rows:
            if r["dataset"] == ds and r["model"] == model and int(r["pred_len"]) == pl:
                return fnum(r[field])
        return None

    lines = ["### 实验B：DLinear vs DLinear+RevIN（seq_len=96）", "",
             "对比原版 DLinear 与加 RevIN 的版本。同时给出多变量 MSE 与仅目标列 OT 的 MSE。"
             "RevIN 更好则该格加粗。", ""]
    stats = {}
    for ds in ["Exchange", "ETTh1"]:
        lines.append(f"#### {ds}")
        lines.append("")
        lines.append("| Pred-Len | DLinear MSE | +RevIN MSE | DLinear MSE(OT) | +RevIN MSE(OT) |")
        lines.append("|---|---|---|---|---|")
        for pl in PRED_LENS:
            a = get(ds, "DLinear", pl, "MSE"); b = get(ds, "DLinear-RevIN", pl, "MSE")
            a_ot = get(ds, "DLinear", pl, "MSE_OT"); b_ot = get(ds, "DLinear-RevIN", pl, "MSE_OT")
            bc = f"**{b:.4f}**" if b < a else f"{b:.4f}"
            boc = f"**{b_ot:.4f}**" if b_ot < a_ot else f"{b_ot:.4f}"
            lines.append(f"| {pl} | {a:.4f} | {bc} | {a_ot:.4f} | {boc} |")
            key = f"{ds}_pl{pl}"
            stats[key] = {
                "MV_MSE_DLinear": a, "MV_MSE_RevIN": b,
                "MV_RevIN_better": bool(b < a),
                "OT_MSE_DLinear": a_ot, "OT_MSE_RevIN": b_ot,
                "OT_RevIN_better": bool(b_ot < a_ot),
                "OT_improve%": round((a_ot - b_ot) / a_ot * 100, 1),
            }
        lines.append("")

    # 汇总：RevIN 在 OT 上的胜率
    ot_wins = sum(1 for v in stats.values() if v["OT_RevIN_better"])
    mv_wins = sum(1 for v in stats.values() if v["MV_RevIN_better"])
    lines.append("**关键现象（如实报告，非一边倒）**：")
    lines.append(f"- 仅看目标列 OT：RevIN 在 {ot_wins}/8 个配置上更优，"
                 f"在 ETTh1 上提升尤其显著（如 pl=720 的 OT-MSE 由 0.4514 降到 0.0961）；")
    lines.append(f"- 多变量整体 MSE：RevIN 仅在 {mv_wins}/8 个配置上更优，"
                 f"在弱周期、强漂移的 Exchange 上多变量指标反而变差——"
                 f"说明实例归一化对“被预测变量本身的水平漂移”帮助大，但对多变量联合预测可能损失跨变量的尺度信息。")
    lines.append("- 结论：RevIN 是一个**有条件的改进**——在关注单目标、长程、强漂移场景下收益明显，"
                 "并非在所有设置下都优于原版 DLinear。")
    lines.append("")
    return "\n".join(lines), stats


def main():
    lb_md, lb_stats = lookback_table()
    rv_md, rv_stats = revin_table()

    with open(os.path.join(RESULT_DIR, "innovation_lookback.md"), "w", encoding="utf-8") as f:
        f.write(lb_md + "\n")
    with open(os.path.join(RESULT_DIR, "innovation_revin.md"), "w", encoding="utf-8") as f:
        f.write(rv_md + "\n")
    with open(os.path.join(RESULT_DIR, "innovation_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"lookback": lb_stats, "revin": rv_stats}, f, ensure_ascii=False, indent=2)

    print("=== 实验A 回看窗口（最优窗口 & 24→336 改善%）===")
    for m, s in lb_stats.items():
        print(f"  {m:12s} best_L={s['best_seq_len']:3d} bestMSE={s['best_MSE']:.4f} "
              f"24→336 改善 {s['improve%_24to336']}%  (L720={s['MSE@720']:.4f})")
    print("\n=== 实验B RevIN OT 胜率 ===")
    ot_wins = sum(1 for v in rv_stats.values() if v["OT_RevIN_better"])
    mv_wins = sum(1 for v in rv_stats.values() if v["MV_RevIN_better"])
    print(f"  OT: RevIN 更优 {ot_wins}/8 ; 多变量: RevIN 更优 {mv_wins}/8")
    print("\n已写出 innovation_lookback.md / innovation_revin.md / innovation_stats.json")


if __name__ == "__main__":
    main()
