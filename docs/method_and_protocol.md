# Method, Experimental Protocol & Analysis

This document provides the English technical reference for the models, experimental setup,
and extension analyses implemented in this repository (companion to the Chinese derivation in
[`core_algorithm.md`](core_algorithm.md)).

---

## 1. Problem Formulation

Given a multivariate look-back window `X in R^{L x C}` of length `L` (`seq_len`) over `C`
channels, long-term time-series forecasting (LTSF) predicts the next `T` steps `Y_hat in R^{T x C}`
(`pred_len in {96, 192, 336, 720}`). All reported MSE and MAE values are computed in
z-score-normalized space using training-split statistics only (zero leakage from validation/test).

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
  - Naive / Statistical (`src/baselines/statistical.py`): Last-Value persistence, Historical Mean, closed-form Ridge/OLS `LinearReg`, and univariate `ARIMA(2,1,1)` (evaluated on target column `OT` across 100 sub-sampled test windows).
  - Deep baselines (`src/models/transformer.py`, `lstm.py`): 2-layer vanilla Transformer encoder (`d_model = 64`, 4 heads) and 2-layer direct multi-step LSTM (`hidden = 64`).
- **Training Schedule (`src/exp/trainer.py`):**
  - Optimizer: Adam, MSE loss, seed `2021`, batch size `32`.
  - Learning rate: `0.01` (linear family) / `0.001` (Transformer, LSTM), halved each epoch.
  - Early stopping on validation loss: max 20 epochs / patience 5 (linear family), 15 / 4 (deep baselines).

---

## 4. Analytical Takeaways (Honest Scope)

1. **Simple linear projections remain formidable baselines.** Across 16 `(dataset, horizon)` pairs at `L = 96`, DLinear achieves lower multivariate MSE than the vanilla Transformer in **13/16** cases (mean MSE ratio **2.8×**) and than LSTM in **16/16** cases (**3.1×**). Closed-form `LinearReg` beats DLinear in 7/16 cases, reinforcing Zeng et al.'s thesis that temporal linear mappings capture dominant trend/seasonal structure.
2. **Where attention wins.** On **Weather** (21 correlated meteorological channels with strong periodicity), the Transformer outperforms DLinear at horizons `96`, `192`, and `336`, showing that cross-channel non-linear interactions help when channel coupling is strong.
3. **Look-back sensitivity confirms temporal-order preservation.** On ETTh1 (`T = 96`), extending `L` from `24` to `336` reduces MSE monotonically for DLinear (`0.4323 -> 0.3727`, `-13.8%`) and NLinear (`0.4416 -> 0.3781`, `-14.4%`), whereas the vanilla Transformer degrades at longer histories (`1.0481` at `L = 720`).
4. **RevIN is conditional, not universal.** Wrapping DLinear in RevIN eliminates level-drift error on ETTh1's target column `OT` (`-30.7%` to `-78.7%` MSE across all 4 horizons; at `T = 720`, `0.4514 -> 0.0961`). However, on weakly periodic Exchange-Rate, per-instance normalization degrades multivariate MSE across all 4 horizons (`+6.9%` to `+50.8%`), likely because normalizing short windows with low variance amplifies noise and strips cross-currency level cues.
5. **Channel sharing vs. per-channel weights (`individual=True`).** Across 12 configurations (`ETTh1`, `Weather`, `Exchange` x 4 horizons, `results/ablation_individual.csv`), `individual=True` improves 9/12 runs overall and wins **4/4** on heterogeneous 21-variable **Weather** (average `-11.5%` MSE), reversing all three horizons (`96, 192, 336`) where shared DLinear had trailed the vanilla Transformer (`0.1614` vs. `0.174` at `T=96`). On smaller Exchange-Rate, per-channel weights overfit short horizons (`+19.4%` at `T=96`), confirming that shared weights act as useful regularization when sample size is small.
