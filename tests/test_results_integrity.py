"""Reproducibility and artifact integrity audit for committed benchmark results.

Verifies directly from the raw CSV files under `results/` that:
  - `main_results.csv` contains all 144 expected runs (9 methods x 4 datasets x 4 horizons)
  - `summary_stats.json` matches recomputed win counts, MSE ratios, and mean rank
  - `innovation_stats.json` matches recomputed look-back and RevIN tables
  - all local links and figures referenced in README.md / README_zh.md / docs/ exist
"""
import csv
import json
import math
import re
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


class TestCommittedResultsIntegrity(unittest.TestCase):
    def test_main_json_preserves_every_csv_batch(self):
        with (RESULTS / "main_results.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        records = json.loads((RESULTS / "main_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(records), len(rows))
        for row, record in zip(rows, records):
            with self.subTest(dataset=row["dataset"], model=row["model"], horizon=row["pred_len"]):
                self.assertEqual(record["seq_len"], 96)
                for key, raw in row.items():
                    if not raw or key in ("dataset", "kind", "model", "note"):
                        self.assertEqual(raw, record[key])
                    else:
                        self.assertTrue(math.isfinite(record[key]))
                        self.assertEqual(float(raw), record[key])
                if row["kind"] == "neural":
                    self.assertEqual(row["note"], f"epochs_run={record['epochs_run']}")

    def test_forecast_window_and_series_alignment(self):
        with (RESULTS / "etth1_forecast.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(row["step"]) for row in rows], list(range(-96, 96)))
        self.assertTrue(all(math.isfinite(float(row["OT"])) for row in rows))
        for name in ("DLinear", "Transformer"):
            self.assertTrue(all(row[name] == "" for row in rows[:96]))
            self.assertTrue(all(math.isfinite(float(row[name])) for row in rows[96:]))
        # When the raw dataset is present, reconstruct the target independently of the loader.
        path = ROOT / "data" / "ETTh1.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as f:
                ot = np.array([float(row["OT"]) for row in csv.DictReader(f)])
            train = ot[:12 * 30 * 24]
            start = 16 * 30 * 24 + (4 * 30 * 24 - 96 + 1) // 2
            expected = (ot[start-96:start+96] - train.mean()) / train.std()
            np.testing.assert_allclose([float(r["OT"]) for r in rows], expected, atol=1e-5)

    def test_main_results_complete_and_matches_summary_stats(self):
        with (RESULTS / "main_results.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 144)

        datasets = sorted({r["dataset"] for r in rows})
        horizons = sorted({int(r["pred_len"]) for r in rows})
        models = sorted({r["model"] for r in rows})
        self.assertEqual(datasets, ["ETTh1", "ETTm1", "Exchange", "Weather"])
        self.assertEqual(horizons, [96, 192, 336, 720])
        self.assertEqual(set(models), {"Last-Value", "HistMean", "LinearReg", "ARIMA",
                                       "DLinear", "Linear", "NLinear", "Transformer", "LSTM"})

        by_key = {(r["dataset"], int(r["pred_len"]), r["model"]): r for r in rows}
        self.assertEqual(len(by_key), 144)

        summary = json.loads((RESULTS / "summary_stats.json").read_text(encoding="utf-8"))

        # Recompute DLinear vs Transformer and DLinear vs LSTM win counts & mean ratios
        for deep, key in (("Transformer", "DLinear_vs_Transformer"), ("LSTM", "DLinear_vs_LSTM")):
            wins = 0
            ratios = []
            for ds in datasets:
                for h in horizons:
                    dl = float(by_key[(ds, h, "DLinear")]["MSE"])
                    dp = float(by_key[(ds, h, deep)]["MSE"])
                    if dl < dp:
                        wins += 1
                    ratios.append(dp / dl)
            self.assertEqual(wins, summary[key]["lin_wins"])
            self.assertEqual(round(sum(ratios) / len(ratios), 2), summary[key]["avg_deep/lin_MSE_ratio"])

        # Recompute DLinear average rank among the 8 multivariate methods
        mv_models = [m for m in models if m != "ARIMA"]
        ranks = []
        for ds in datasets:
            for h in horizons:
                ordered = sorted(mv_models, key=lambda m: float(by_key[(ds, h, m)]["MSE"]))
                ranks.append(ordered.index("DLinear") + 1)
        self.assertAlmostEqual(sum(ranks) / len(ranks), summary["DLinear_mean_rank_MV_MSE"], delta=0.01)

    def test_innovation_csvs_match_innovation_stats(self):
        stats = json.loads((RESULTS / "innovation_stats.json").read_text(encoding="utf-8"))

        # Look-back sensitivity
        with (RESULTS / "lookback_sensitivity.csv").open("r", encoding="utf-8", newline="") as f:
            lb_rows = {(r["model"], int(r["seq_len"])): float(r["MSE"]) for r in csv.DictReader(f)}
        for model in ("DLinear", "NLinear", "Transformer"):
            m24 = lb_rows[(model, 24)]
            m336 = lb_rows[(model, 336)]
            imp = (m24 - m336) / m24 * 100.0
            self.assertAlmostEqual(m24, stats["lookback"][model]["MSE@24"], places=4)
            self.assertAlmostEqual(m336, stats["lookback"][model]["MSE@336"], places=4)
            self.assertAlmostEqual(imp, stats["lookback"][model]["improve%_24to336"], delta=0.1)

        # RevIN comparison
        with (RESULTS / "revin_compare.csv").open("r", encoding="utf-8", newline="") as f:
            rv_rows = {(r["dataset"], int(r["pred_len"]), r["model"]): (float(r["MSE"]), float(r["MSE_OT"]))
                       for r in csv.DictReader(f)}
        mv_wins = 0
        ot_wins = 0
        for ds in ("ETTh1", "Exchange"):
            for h in (96, 192, 336, 720):
                b_mv, b_ot = rv_rows[(ds, h, "DLinear")]
                r_mv, r_ot = rv_rows[(ds, h, "DLinear-RevIN")]
                if r_mv < b_mv:
                    mv_wins += 1
                if r_ot < b_ot:
                    ot_wins += 1
                entry = stats["revin"][f"{ds}_pl{h}"]
                self.assertAlmostEqual(b_mv, entry["MV_MSE_DLinear"], places=4)
                self.assertAlmostEqual(r_mv, entry["MV_MSE_RevIN"], places=4)
                self.assertAlmostEqual(b_ot, entry["OT_MSE_DLinear"], places=4)
                self.assertAlmostEqual(r_ot, entry["OT_MSE_RevIN"], places=4)
        self.assertEqual(mv_wins, 3)
        self.assertEqual(ot_wins, 5)

    def test_ablation_individual_and_weights_artifact(self):
        with (RESULTS / "ablation_individual.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        by_key = {(r["dataset"], int(r["pred_len"]), r["individual"].strip().lower() == "true"): float(r["MSE"]) for r in rows}
        stats = json.loads((RESULTS / "ablation_stats.json").read_text(encoding="utf-8"))["individual_vs_shared"]

        # Verify shared runs reproduce main_results.csv exactly
        with (RESULTS / "main_results.csv").open("r", encoding="utf-8", newline="") as f:
            main_dl = {(r["dataset"], int(r["pred_len"])): float(r["MSE"])
                       for r in csv.DictReader(f) if r["model"] == "DLinear"}
        total_wins = 0
        for ds in ("ETTh1", "Weather", "Exchange"):
            ds_wins = 0
            deltas = []
            for h in (96, 192, 336, 720):
                self.assertEqual(by_key[(ds, h, False)], main_dl[(ds, h)])
                deltas.append(100 * (by_key[(ds, h, True)] / by_key[(ds, h, False)] - 1))
                if by_key[(ds, h, True)] < by_key[(ds, h, False)]:
                    ds_wins += 1
                    total_wins += 1
            self.assertEqual(ds_wins, stats["by_dataset"][ds]["individual_wins"])
            self.assertEqual(round(sum(deltas) / len(deltas), 2), stats["by_dataset"][ds]["avg_delta_pct"])
        self.assertEqual(total_wins, stats["total_individual_wins"])

        shared = next(r for r in rows if r["dataset"] == "ETTh1" and r["pred_len"] == "96"
                      and r["individual"] == "False")
        with np.load(RESULTS / "etth1_dlinear_weights.npz") as weights:
            for key in ("W_seasonal", "W_trend"):
                self.assertEqual(weights[key].shape, (96, 96))
                self.assertTrue(np.isfinite(weights[key]).all())
            for key in ("mse", "mae"):
                self.assertEqual(weights[key].item(), float(shared[key.upper()]))

    def test_all_readme_and_doc_local_links_resolve(self):
        md_link = re.compile(r"!?\[[^\]]*\]\(([^)#]+)(?:#[^)]+)?\)")
        img_src = re.compile(r'src="([^"]+)"')
        for doc_rel in ("README.md", "README_zh.md", "docs/method_and_protocol.md", "docs/core_algorithm.md"):
            doc = ROOT / doc_rel
            text = doc.read_text(encoding="utf-8")
            targets = md_link.findall(text) + img_src.findall(text)
            for target in targets:
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (doc.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"{doc_rel} -> broken local link: {target}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
