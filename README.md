# DLinear / LTSF-Linear: From-Scratch Reproduction and Extensions

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%28CPU%29-ee4c2c?style=flat-square)](requirements.txt)
[![Benchmarks](https://img.shields.io/badge/Benchmark%20Runs-144%20Main%20%2B%2024%20Ablation-0f6d5c?style=flat-square)](results/main_results.csv)
[![Verification](https://img.shields.io/badge/Tests-11%20Unit%20%26%20Integrity%20Checks-2e7d32?style=flat-square)](#verification-re-run-for-this-repository)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?style=flat-square)](LICENSE)

English | [中文](README_zh.md) · [Highlights](#highlights) · [Method & Protocol](docs/method_and_protocol.md) · [Results](#results) · [Extensions](#extension-a-look-back-window-sensitivity-etth1-horizon-96-test-mse) · [Quick Start](#quick-start) · [Verification](#verification-re-run-for-this-repository)

A clean PyTorch re-implementation of **DLinear / NLinear / Linear** from
*Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023*
([arXiv:2205.13504](https://arxiv.org/abs/2205.13504)). I benchmarked them against naive, classical and deep baselines
on 4 standard long-term forecasting datasets and ran two extension studies:
**look-back window sensitivity** and **DLinear + RevIN**.

> Final project for *Fundamentals of Machine Learning*, Beijing University of Technology (Spring 2026).
> All numbers below come from the CSV/JSON files in [`results/`](results/). Nothing is copied from the paper.

![Main results](figures/fig2_main_results.png)
*Multivariate test MSE vs. prediction length (lower is better). Linear models (red/orange/green) and closed-form LinearReg (brown) stay low; LSTM and the Transformer (cyan/blue) are much worse on ETTh1, ETTm1 and Exchange, while the Transformer is competitive on Weather.*

## Highlights

- **Consistent with the paper's main claim.** Against a small vanilla Transformer encoder (not the paper's Autoformer/FEDformer/Informer baselines), and across **16 configurations** (4 datasets × horizons {96, 192, 336, 720}, look-back 96), DLinear has lower multivariate MSE than that Transformer in **13/16** and than an LSTM in **16/16**. On average the Transformer's MSE is **2.8×** DLinear's and the LSTM's is **3.1×** (`results/summary_stats.json`). A closed-form linear regression is also competitive (lower MSE than DLinear in 7/16 configurations), which supports the paper's thesis that simple linear mappings are strong baselines.
- **144 result rows**: 9 methods × 16 configurations (Last-Value, Historical Mean, closed-form Linear Regression, ARIMA, Transformer, LSTM, Linear, NLinear, DLinear), with MSE and MAE on all variables and on the target column `OT` alone (ARIMA is univariate, so it has `OT` metrics only).
- **Extension A (look-back window):** on ETTh1, DLinear MSE drops **13.8%** as the look-back grows from 24 to 336 (0.4323 → 0.3727). Over the same range the Transformer does not improve, and at L=720 its MSE rises to 1.0481.
- **Extension B (DLinear + RevIN), a mixed result:** RevIN fixes DLinear's level-drift weakness on the target column (**5/8** settings; ETTh1, horizon 720: OT-MSE **0.4514 → 0.0961**, slightly ahead of the naive Last-Value/Historical-Mean baselines at 0.129/0.109 and close to NLinear at 0.090). It improves the multivariate MSE in only **3/8** settings and makes it worse on the weakly-periodic Exchange dataset.
- **Every model is built from scratch and has self-tests**: output shapes, decomposition reconstruction error (2.4e-7), parameter counts checked against a closed-form formula, and an overfitting sanity check.

## Method

![DLinear framework](figures/fig0_framework.png)

**DLinear** splits the input window `X ∈ R^{L×C}` into a **trend** part (moving average, kernel 25, replicate padding)
and a **seasonal** part (the remainder). Each part goes through its own linear layer that maps L steps to T steps, and the
two outputs are added. There are no non-linearities, no attention and no recurrence.
**NLinear** subtracts the last observed value before its linear layer and adds it back afterwards. **Linear** is a single linear layer.
All three support a shared mode (weights shared across channels) and an individual mode (one layer per channel).
**DLinear-RevIN** wraps DLinear with reversible instance normalization (the invertibility self-check error is 1.9e-6).
See [`docs/method_and_protocol.md`](docs/method_and_protocol.md) for the English mathematical specification and protocol, and [`docs/core_algorithm.md`](docs/core_algorithm.md) for the detailed Chinese derivation.

**Protocol** (follows Autoformer / LTSF-Linear):
- ETT datasets use the fixed 12/4/4-month split. Weather and Exchange use a 7:1:2 split.
- Data are z-score normalized with training-set statistics, and **MSE/MAE are reported in normalized space**.
- Neural models: Adam, MSE loss, early stopping, seed 2021. Learning rate is 0.01 for the linear family and 0.001 for Transformer/LSTM, halved every epoch; batch size 32; max 20 epochs / patience 5 (linear family), 15 / 4 (Transformer, LSTM).
- Transformer: encoder with d_model=64, 4 heads, 2 layers. LSTM: 2 layers, hidden size 64, direct multi-step output.
- ARIMA(2,1,1) is univariate. It is evaluated on `OT` only, over 100 sub-sampled test windows.
- Everything runs on CPU. The full main experiment took about 69 minutes in total: 781.9 s for ETTh1+Exchange ([`results/phase3_trial.log`](results/phase3_trial.log)) plus 3336.6 s for Weather+ETTm1 ([`results/phase3_backfill.log`](results/phase3_backfill.log)). The extension runs are logged in [`results/phase4_run.log`](results/phase4_run.log).

## Results

### Multivariate MSE (look-back 96; best of the 8 multivariate methods in **bold**)

| Dataset | Horizon | Last-Value | LinearReg | Transformer | LSTM | Linear | NLinear | **DLinear** |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96  | 1.294 | **0.383** | 0.530 | 0.862 | 0.392 | 0.390 | 0.385 |
| ETTh1 | 192 | 1.325 | **0.433** | 0.771 | 0.974 | 0.433 | 0.435 | 0.448 |
| ETTh1 | 336 | 1.330 | 0.477 | 0.836 | 1.050 | 0.504 | **0.476** | 0.479 |
| ETTh1 | 720 | 1.335 | 0.501 | 1.060 | 1.057 | 0.522 | **0.472** | 0.542 |
| ETTm1 | 96  | 1.214 | 0.347 | 0.442 | 0.737 | 0.344 | 0.350 | **0.342** |
| ETTm1 | 192 | 1.261 | 0.384 | 0.662 | 0.705 | **0.381** | 0.389 | 0.381 |
| ETTm1 | 336 | 1.287 | 0.415 | 0.731 | 0.877 | 0.415 | 0.421 | **0.412** |
| ETTm1 | 720 | 1.322 | 0.474 | 1.049 | 0.837 | 0.507 | 0.483 | **0.472** |
| Weather | 96  | 0.259 | 0.197 | **0.174** | 0.253 | 0.193 | 0.194 | 0.199 |
| Weather | 192 | 0.309 | 0.236 | **0.226** | 0.291 | 0.235 | 0.240 | 0.236 |
| Weather | 336 | 0.376 | **0.282** | 0.283 | 0.335 | 0.282 | 0.293 | 0.287 |
| Weather | 720 | 0.465 | 0.346 | 0.374 | 0.509 | **0.345** | 0.366 | 0.353 |
| Exchange | 96  | 0.081 | 0.080 | 0.613 | 0.893 | 0.091 | 0.087 | **0.077** |
| Exchange | 192 | 0.167 | 0.166 | 1.582 | 1.029 | 0.174 | 0.176 | **0.150** |
| Exchange | 336 | 0.306 | 0.302 | 1.476 | 1.524 | **0.275** | 0.332 | 0.291 |
| Exchange | 720 | 0.810 | 0.830 | 2.174 | 2.714 | 0.780 | 0.890 | **0.619** |

The Historical-Mean column is omitted here for width. The full MSE+MAE tables are in [`results/main_table.md`](results/main_table.md), and the `OT`-only tables, which include ARIMA, are in [`results/main_table_ot.md`](results/main_table_ot.md).
Averaged over the 16 configurations, DLinear ranks **2.38** among the multivariate methods.
One honest caveat: on **Weather**, a dataset with 21 variables and strong periodicity, the Transformer beats DLinear at horizons 96, 192 and 336 (these are DLinear's three losses in the 13/16 count), and beats every linear model at 96 and 192 (e.g. 0.174 vs 0.193 for the best linear model at horizon 96).

**Efficiency (ETTh1, horizon 96, from `results/main_results.csv`):** DLinear has 18,624 parameters and trained in 4.3 s, reaching MSE 0.385.
The Transformer has 77,223 parameters and took 55.3 s (MSE 0.530). The LSTM has 95,648 parameters and took 18.2 s (MSE 0.862).
Times are wall-clock on the original machine and vary by hardware; compare them relative to each other.
In the right-hand figure's left panel, LinearReg, Linear and NLinear all have 9,312 parameters and similar MSE, so their markers overlap.

<p align="center"><img src="figures/fig1_prediction_curve.png" width="48%"> <img src="figures/fig4_efficiency.png" width="48%"></p>

Left: one ETTh1 test window, `OT` column only. The MSEs in its legend (0.385 / 0.530) are full-test-set, all-variable MSEs, not the error of the plotted window.

### Extension A: look-back window sensitivity (ETTh1, horizon 96, test MSE)

| Model | L=24 | L=48 | L=96 | L=192 | L=336 | L=720 |
|---|---|---|---|---|---|---|
| DLinear | 0.4323 | 0.4019 | 0.3846 | 0.3783 | **0.3727** | 0.3815 |
| NLinear | 0.4416 | 0.3962 | 0.3897 | 0.3783 | **0.3781** | 0.3819 |
| Transformer | 0.6696 | 0.8363 | **0.5301** | 0.5317 | 0.7341 | 1.0481 |

The linear models keep improving as they see more history (−13.8% for DLinear and −14.4% for NLinear from L=24 to L=336).
The Transformer is non-monotonic and fails to use a long history, which matches the paper's analysis.

<p align="center"><img src="figures/fig3_lookback.png" width="60%"></p>

### Extension B: DLinear vs. DLinear + RevIN (look-back 96, test MSE)

| Dataset | Horizon | DLinear (all vars) | +RevIN (all vars) | DLinear (OT) | +RevIN (OT) |
|---|---|---|---|---|---|
| ETTh1 | 96  | 0.3846 | 0.3859 | 0.0820 | **0.0568** |
| ETTh1 | 192 | 0.4483 | **0.4356** | 0.1697 | **0.0758** |
| ETTh1 | 336 | 0.4794 | **0.4779** | 0.1813 | **0.0911** |
| ETTh1 | 720 | 0.5424 | **0.4771** | 0.4514 | **0.0961** |
| Exchange | 96  | 0.0772 | 0.0825 | 0.0622 | 0.0675 |
| Exchange | 192 | 0.1496 | 0.1767 | 0.1168 | 0.1357 |
| Exchange | 336 | 0.2907 | 0.3374 | 0.3273 | **0.2620** |
| Exchange | 720 | 0.6193 | 0.9342 | 0.8264 | 0.8403 |

Context: on the `OT` column, plain DLinear is worse than the naive Last-Value/Historical-Mean baselines at every ETTh1/ETTm1 horizon (e.g. ETTh1-720: 0.451 vs 0.129/0.109; see [`results/main_table_ot.md`](results/main_table_ot.md)). RevIN closes this level-drift gap: with RevIN, DLinear's OT-MSE is below both naive baselines at every ETTh1 horizon (horizon 720: 0.0961 vs 0.129/0.109), though still slightly above NLinear (0.090), which removes the last value by design.

RevIN is a **conditional** improvement, not a universal one. It helps a lot with level drift in the target series, especially on ETTh1.
It is worse on the multivariate metric for Exchange. One possible explanation is that per-instance normalization removes cross-variable scale information.

![Extension B: DLinear vs. DLinear + RevIN](figures/fig5_revin_comparison.png)
*Comparison of plain DLinear and DLinear + RevIN across ETTh1 and Exchange-Rate from [`results/revin_compare.csv`](results/revin_compare.csv) ([`src/viz/plot_revin.py`](src/viz/plot_revin.py)). Green annotations mark MSE reductions (up to −78.7% on ETTh1-720 target `OT`); red annotations mark degradations.*

### Extension C: Learned Temporal Weights & Shared vs. Individual Ablation

Because DLinear has no nonlinearities, its learned `96 × 96` temporal projection matrices (`W_seasonal`, `W_trend`) can be inspected directly. On hourly **ETTh1** (`L=96 → T=96`), `W_seasonal` exhibits sharp 24-hour diagonal periodicity stripes, while `W_trend` concentrates positive weights on the most recent look-back steps.

Comparing **shared** (`individual=False`) vs. **per-channel** (`individual=True`) DLinear across 12 configurations (`results/ablation_individual.csv`, `results/ablation_stats.json`):

| Dataset | Horizon | Shared DLinear | Individual DLinear | Delta | Transformer (ref) |
|---|---|---|---|---|---|
| ETTh1 (7 vars) | 96 / 192 / 336 / 720 | 0.3846 / 0.4483 / 0.4794 / 0.5424 | **0.3821** / **0.4366** / 0.4851 / **0.4978** | avg **−2.6%** (3/4 wins) | 0.530 / 0.771 / 0.836 / 1.060 |
| Weather (21 vars) | 96 / 192 / 336 / 720 | 0.1986 / 0.2359 / 0.2875 / 0.3533 | **0.1614** / **0.2044** / **0.2587** / **0.3402** | avg **−11.5%** (4/4 wins) | 0.174 / 0.226 / 0.283 / 0.374 |
| Exchange (8 vars) | 96 / 192 / 336 / 720 | **0.0772** / **0.1496** / 0.2907 / 0.6193 | 0.0922 / 0.1585 / **0.2469** / **0.5932** | avg **+1.5%** (2/4 wins) | 0.613 / 1.582 / 1.476 / 2.174 |

Notably, on **Weather** (21 heterogeneous channels—the only dataset where shared DLinear trailed the Transformer at horizons 96–336), switching to `individual=True` improves MSE across all 4 horizons and **beats the Transformer at every horizon** (`0.1614` vs. `0.174` at `T=96`). On the smaller **Exchange-Rate** dataset, per-channel weights overfit short horizons (`+19.4%` at `T=96`) while helping longer ones—highlighting a concrete bias-variance trade-off.

![Learned DLinear weights and Shared vs. Individual ablation](figures/fig6_weights_and_individual.png)
*Top: learned `W_seasonal` (24-hour periodic diagonals) and `W_trend` (recency weighting) on ETTh1 (`results/etth1_dlinear_weights.npz`). Bottom: Shared vs. Individual multivariate test MSE across ETTh1, Weather, and Exchange ([`src/viz/plot_ablations.py`](src/viz/plot_ablations.py)).*

## Quick start

Run all commands from the repository root (data paths such as `data/ETTh1.csv` are relative to it).

```bash
pip install -r requirements.txt                  # Python 3.10+, CPU is enough
make verify                                      # runs 10 unit + CSV/JSON integrity tests + syntax lint

# Optional: download the 4 datasets and re-run full training & plotting
python scripts/download_data.py --root ./data    # 4 CSVs from HF: pkr7098/time-series-forecasting-datasets

python src/smoke_test.py                         # data pipeline check
python src/test_models.py                        # DLinear/Linear/NLinear self-tests
python src/test_baselines.py                     # statistical + neural baseline self-tests

python src/exp/run_main.py --datasets ETTh1 ETTm1 Weather Exchange --pred_lens 96 192 336 720 --seq_len 96 --fresh
python src/exp/make_table.py                     # -> results/main_table*.md, summary_stats.json
python src/exp/run_innovation.py --fresh         # look-back + RevIN experiments
python src/exp/make_innovation_table.py
python src/exp/run_ablations.py                  # Shared vs. Individual ablation + ETTh1 weights
python src/report/framework_diagram.py           # figures/fig0
python src/viz/make_figures.py                   # figures/fig1-4 (fig1 retrains two models)
python src/viz/plot_revin.py                     # figures/fig5
python src/viz/plot_ablations.py                 # figures/fig6
```

Note that `run_main.py` appends to `results/main_results.csv`. Pass `--fresh` to start over.
The legacy self-tests (`src/test_*.py`) and `make_figures.py` rewrite `results/phase*_*.json` and `figures/fig1-4.png`; use `make verify` for side-effect-free validation, or `git checkout results figures` to restore committed artifacts.
If a serif font directory is provided via `FONT_DIR`, the plotting scripts load Times New Roman from it and otherwise fall back automatically to system serif fonts. All figure text is in English; fig1 is produced by retraining DLinear and the Transformer on ETTh1 (L=96, T=96, seed 2021), and its legend MSEs (0.385 / 0.530) match the stored rows in `results/main_results.csv`.

## Verification (re-run for this repository)

- **`make verify` (`tests/`, side-effect-free):** **11 passed** — verifies forward shapes for all 6 registered models (shared & individual modes), `SeriesDecomp` exact reconstruction & linear-trend invariance, `RevIN` invertibility & constant-input stability, closed-form parameter counts, synthetic convergence, exact MSE/MAE metrics, full 144-row CSV-to-JSON consistency against `results/summary_stats.json` and `results/innovation_stats.json`, 24-row Shared vs. Individual ablation & saved weight artifact consistency against `results/ablation_stats.json`, and all local README/doc links.
- **Full data-pipeline & baseline checks** (originally run on CPU-only Python 3.13, torch 2.12 CPU after downloading data):
  - `smoke_test.py` passes; split sizes match the protocol (e.g., ETTh1 has 8449/2785/2785 train/val/test windows).
  - `test_models.py` (`results/phase1_model_check.json`: `ALL_PASS: true`): max reconstruction error 2.38e-7, DLinear shared parameter count 18,624, synthetic overfit loss drops from 44.18 to 0.108.
  - `test_baselines.py` (`results/phase2_baseline_check.json`: `ALL_PASS: true`): Last-Value 1.2944, HistMean 0.7008, LinearReg 0.3827, Transformer/LSTM forward & backward pass OK.
  - Retraining DLinear on ETTh1 (L=96, T=96, seed 2021) gives **MSE 0.3846 / MAE 0.3962**, matching `results/main_results.csv`.

## Repository structure

```
src/
  data_provider/   data_loader.py (splits, sliding windows, z-score), timefeatures.py
  models/          decomposition, dlinear, nlinear, linear, revin, dlinear_revin, transformer, lstm, build_model factory
  baselines/       statistical.py: Last-Value, Historical Mean, Linear Regression, ARIMA
  exp/             trainer.py (shared training loop), run_main.py, run_innovation.py, run_ablations.py, make_*table.py
  viz/             plot_style.py, make_figures.py, plot_revin.py, plot_ablations.py
  report/          framework_diagram.py
  utils/           metrics, early stopping, LR schedule, seeding
  smoke_test.py, test_models.py, test_baselines.py
tests/             side-effect-free unit tests + 144-row main & 24-row ablation CSV/JSON integrity audit
scripts/download_data.py
results/           main_results.csv/json (144 rows), ablation_individual.csv (24 rows), etth1_dlinear_weights.npz, tables, logs
figures/           fig0-fig6 (PNG, 300 dpi)
docs/              method_and_protocol.md (English), core_algorithm.md (Chinese)
Makefile           one-command verify / test / verify-results / lint / plot-revin targets
pyproject.toml     package metadata and test configuration
```

## Citation

If you reference the original methods reproduced here, please cite:

```bibtex
@inproceedings{zeng2023transformers,
  title     = {Are Transformers Effective for Time Series Forecasting?},
  author    = {Zeng, Ailing and Chen, Muxi and Zhang, Lei and Xu, Qiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2023}
}

@inproceedings{kim2022revin,
  title     = {Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift},
  author    = {Kim, Taesung and Kim, Jinhee and Tae, Yunwon and Park, Cheonbok and Choi, Jang-Ho and Choo, Jaegul},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}
```

## Authorship and acknowledgements

- **Individual submission.** This was my individual course submission, designed and implemented by me; AI coding assistants were used for a small portion of the code and documentation. Every number comes from logged runs. The defense presentation was given by a group of three and is not included.
- No course skeleton code was used. The models are re-implemented from the paper's description rather than copied from the official repository.
- Paper: A. Zeng, M. Chen, L. Zhang, Q. Xu. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023.
  Official code: [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear).
  RevIN: Kim et al., ICLR 2022. Datasets: the Autoformer/Informer benchmark suite (ETT, Weather, Exchange-Rate).

License: MIT.
