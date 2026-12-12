# Method, Experimental Protocol & Analysis

This document provides the English technical reference for the models, experimental setup,
and extension analyses implemented in this repository (companion to the Chinese derivation in
[`core_algorithm.md`](core_algorithm.md)).

---

## 1. Problem Formulation

Given a multivariate look-back window `X in R^{L x C}` of length `L` (`seq_len`) over `C`
channels, long-term time-series forecasting (LTSF) predicts the next `T` steps `Y_hat in R^{T x C}`
(`pred_len in {96, 192, 336, 720}`). All reported MSE and MAE values are computed in
z-score-normalized space. The scaler is fitted on training data and reused on validation and test windows.

---

## 2. Linear Family & Ablation Design (`src/models/`)

| Model | Mechanism | Parameters (Shared) | Parameters (Individual) |
|---|---|---|---|
| **Linear** | Single temporal linear map `W: L -> T` | `L*T + T` | `C * (L*T + T)` |
| **NLinear** | Subtract last step `x_L`, apply `W: L -> T`, add `x_L` back | `L*T + T` | `C * (L*T + T)` |
| **DLinear** | Moving-average decomposition (`k = 25`, replicate edge padding): `X = X_s + X_t`; separate maps `W_s`, `W_t` summed | `2 * (L*T + T)` | `2 * C * (L*T + T)` |
| **DLinear-RevIN** | Per-instance reversible normalization `RevIN(norm) -> DLinear -> RevIN(denorm)` | `2*(L*T + T) + 2*C` | `2*C*(L*T + T) + 2*C` |

### Why Replicate Edge Padding Matters
`SeriesDecomp` pads `floor((k - 1) / 2)` copies of the first and last value before applying
1-D average pooling (`stride = 1`), preserving window length `L` without introducing artificial
zero-padding dips at boundaries. By construction, `X_s = X - X_t` guarantees exact additive
reconstruction (`max |X_s + X_t - X| ~ 2.4e-7` in float32).

---

## 3. Experimental Protocol (`src/exp/`)

- **Datasets & Splits:**
  - `ETTh1` (7 vars, hourly) and `ETTm1` (7 vars, 15-min): standard fixed 12 / 4 / 4 month split.
  - `Weather` (21 vars, 10-min) and `Exchange-Rate` (8 vars, daily): 70% / 10% / 20% chronological split.
- **Baselines (9 methods total):**
  - Naive / Statistical (`src/baselines/statistical.py`): Last-Value persistence, Historical Mean, ordinary least squares `LinearReg` fitted across channels, and univariate `ARIMA(2,1,1)` (evaluated on target column `OT` across 100 sub-sampled test windows). ARIMA is reported separately from the full-window rankings.
  - Deep baselines (`src/models/transformer.py`, `lstm.py`): 2-layer vanilla Transformer encoder (`d_model = 64`, 4 heads) and 2-layer direct multi-step LSTM (`hidden = 64`).
- **Training Schedule (`src/exp/trainer.py`):**
  - Optimizer: Adam, MSE loss, seed `2021`, batch size `32`.
  - Learning rate: `0.01` (linear family) / `0.001` (Transformer, LSTM), halved each epoch.
  - Early stopping on validation loss: max 20 epochs / patience 5 (linear family), 15 / 4 (deep baselines).

---

## 4. Reading the comparisons

- **Main benchmark.** Each dataset and horizon contributes one comparison. The ratios in [summary_stats.json](../results/summary_stats.json) average `MSE(deep model) / MSE(linear model)` across those pairs. They are not ratios of pooled errors. The architecture comparison changes model size, learning rate and stopping schedule together, so it cannot identify a causal effect of attention.
- **Look-back.** The [six lengths](../results/lookback_sensitivity.csv) are compared on ETTh1 at horizon 96. Increasing the history also changes the number of training windows and the size of the temporal projection. The minimum is descriptive, selected on this test grid.
- **RevIN.** The [paired results](../results/revin_compare.csv) report both the mean error across all variables and the error for the last column (`OT`). Neither measure separately estimates level drift.
- **Channel weights.** For each [dataset and horizon](../results/ablation_individual.csv), compute `100 * (individual MSE / shared MSE - 1)` and average those percentages over horizons. Negative values favor individual weights. Both models are channel-independent at inference. Switching from shared to individual also multiplies the parameter count by the number of channels.
- **Uncertainty.** All comparisons are single-seed observations. Horizons on the same dataset reuse observations and are not independent replications.
