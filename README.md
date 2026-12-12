# DLinear: when does a linear forecast beat a Transformer?

[中文](README_zh.md) · [Reproduce the figures](#quick-start) · [Model code](src/models/) · [Protocol](docs/method_and_protocol.md) · [Full results](results/main_table.md)

I implemented DLinear, NLinear and Linear in PyTorch for my machine learning course at Beijing University of Technology. I compared them with six baselines on four datasets, then tested how much the result depended on the input window, normalization and sharing weights across variables.

**With 96 past observations, shared DLinear had lower test MSE than a small Transformer encoder in 13 of 16 comparisons. All three exceptions were on Weather.** That made Weather a useful case for a follow-up: should temperature, wind and the other variables all use the same forecasting weights?

![Test MSE at four forecast horizons for six models on ETTh1, ETTm1, Weather and Exchange](figures/fig2_main_results.png)

Each panel shows six of the nine methods. The [multivariate table](results/main_table.md) includes persistence and the historical mean. [ARIMA](results/main_table_ot.md) uses only the target column and a sample of 100 test windows, so it is excluded from the rankings.

## Quick start

From the repository root, with Python 3.10+ and Make:

```bash
python -m pip install numpy matplotlib
make verify-results    # Check the saved data and documentation links
make figures           # Render all seven figures offline, without training
```

For model tests and training, install the [full dependencies](requirements.txt). A CPU is sufficient.

```bash
python -m pip install -r requirements.txt
make verify
```

See [training commands](#training-from-raw-data) to regenerate the measurements. To explore the numerical results directly, open the [144-row CSV](results/main_results.csv) or its [JSON equivalent](results/main_results.json).

## What the models see

Each example consists of a window of past observations and the next `T` values of each variable. The neural models minimize mean squared error against those future values. The training split supplies the mean and standard deviation for each variable. All reported errors use that normalized scale.

![DLinear splits the history into a moving average and a residual, projects each forward and adds the forecasts](figures/fig0_framework.png)

[DLinear](src/models/dlinear.py) takes a 25-step moving average with replicated endpoints. It fits one linear map to the trend and another to the residual, then adds their forecasts. [Linear](src/models/linear.py) uses one map; [NLinear](src/models/nlinear.py) subtracts the last observation before the projection and adds it back afterwards.

This is a reproduction of the linear models in [Zeng et al. (AAAI 2023)](https://arxiv.org/abs/2205.13504). The [Transformer](src/models/transformer.py) here is a two-layer encoder with a direct forecasting head. It does not reproduce the paper's full set of Transformer baselines. The comparisons use **one seed (2021)**, four forecast horizons (96, 192, 336 and 720) and separate training schedules for the model families.

## Results

### What changed on Weather?

The main experiment shares the two DLinear projections across all channels. In a [follow-up experiment](src/exp/run_ablations.py), I compared that setup with a separate pair of projections per channel. Both versions forecast each channel from its own history.

![ETTh1 weight matrices and paired MSE comparisons for shared and individual forecasting weights](figures/fig6_weights_and_individual.png)

The top row shows the [saved ETTh1 weights](results/etth1_dlinear_weights.npz), with separate color scales. Diagonal bands in the residual projection repeat every 24 hours. The bottom row summarizes [24 runs forming 12 pairs](results/ablation_individual.csv). Per-channel weights reduced MSE in **9 of 12** pairs:

- **Weather:** lower at all four horizons. At 96 steps, MSE fell from `0.1986` to `0.1614`, below the Transformer's `0.1739`. The mean of the four relative changes was **−11.45%**.
- **ETTh1:** lower at three horizons, but slightly higher at 336 steps (`0.4794` to `0.4851`).
- **Exchange:** higher at 96 and 192 steps, lower at 336 and 720. The short-horizon errors alone do not establish overfitting.

The per-channel model also has more parameters: 21 times as many on Weather. The comparison does not isolate the effect of specialization from that of increased capacity.

### A single forecast and the full test set

![Observed and predicted oil temperature in the middle ETTh1 test window](figures/fig1_prediction_curve.png)

The example is the middle ETTh1 test window (zero-based index 1392). Both models miss the drop near hour 75. The legend measures error on the **96 plotted oil-temperature values only**. The [point-by-point CSV](results/etth1_forecast.csv) includes the preceding 96 hours as well.

![Full multivariate MSE, parameter counts and elapsed times for ETTh1 with horizon 96](figures/fig4_efficiency.png)

Across **all test windows and all seven variables**, ordinary least squares narrowly beat DLinear here (`0.3827` vs. `0.3846`). It also beat DLinear in 7 of the 16 main comparisons. Times come from the original CPU runs: the neural timers include training and validation, while LinearReg includes fitting and prediction. These are not inference latencies.

### How much history helps?

On [ETTh1 at horizon 96](results/lookback_sensitivity.csv), DLinear's MSE fell from `0.4323` at 24 hours to `0.3727` at 336 hours, then rose to `0.3815` at 720. The best of the six tested windows for the Transformer was 96 hours.

![Test error by look-back length for DLinear, NLinear and the Transformer](figures/fig3_lookback.png)

### Does normalization help every variable?

[RevIN](https://iclr.cc/virtual/2022/poster/6034) normalizes each input window per channel, then restores its scale after prediction. It lowered target-column MSE in **5 of 8** comparisons but multivariate MSE in only **3 of 8**. On ETTh1 at horizon 720, the target error fell from `0.4514` to `0.0961`. On Exchange, multivariate error rose at every horizon. [Paired results](results/revin_compare.csv)

![DLinear with and without RevIN: all-variable and target-only errors on ETTh1 and Exchange](figures/fig5_revin_comparison.png)

## Training from raw data

Use a separate checkout to keep the archived results for comparison. The following commands replace local outputs; `--fresh` starts new result files.

```bash
python scripts/download_data.py --root ./data
python src/smoke_test.py
python src/exp/run_main.py --datasets ETTh1 ETTm1 Weather Exchange --pred_lens 96 192 336 720 --seq_len 96 --fresh
python src/exp/make_table.py
python src/exp/run_innovation.py --fresh
python src/exp/make_innovation_table.py
python src/exp/run_ablations.py
python src/viz/make_figures.py --only fig1 --refit
make figures
```

To rerun only the example forecast, use the download and `--refit` commands. That run uses seed 2021 and the best validation checkpoint of each model. The saved forecast was regenerated with PyTorch 2.9.1 on CPU; both full-test MSEs matched the original rows to four decimal places. Exact timings and floating-point results can vary.

The original CPU logs cover [ETTh1 and Exchange](results/phase3_trial.log), [Weather and ETTm1](results/phase3_backfill.log) and the [look-back and RevIN studies](results/phase4_run.log). The [tests](tests/) cover model behavior, metrics, CSV/JSON agreement, paired comparisons, weights and forecast alignment. With `data/ETTh1.csv` present they also check the plotted observations against the raw series.

## Authorship and references

This was my individual submission for *Fundamentals of Machine Learning* at BJUT (Spring 2026). I implemented the linear models from the paper without a course skeleton. Three students gave the course presentation together. AI coding tools assisted with a small part of the original code and documentation, and with the later channel-sharing study, tests, figures and write-up.

- Zeng, Chen, Zhang and Xu. [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504) AAAI 2023. [Authors' implementation](https://github.com/cure-lab/LTSF-Linear)
- Kim et al. [Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift](https://iclr.cc/virtual/2022/poster/6034). ICLR 2022.

[MIT license](LICENSE)
