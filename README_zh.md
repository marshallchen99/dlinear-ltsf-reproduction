# DLinear / LTSF-Linear 从零复现与扩展

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%28CPU%29-ee4c2c?style=flat-square)](requirements.txt)
[![Benchmarks](https://img.shields.io/badge/Benchmark%20Runs-144%20Main%20%2B%2024%20Ablation-0f6d5c?style=flat-square)](results/main_results.csv)
[![Verification](https://img.shields.io/badge/Tests-11%20Unit%20%26%20Integrity%20Checks-2e7d32?style=flat-square)](#本仓库的复核运行)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?style=flat-square)](LICENSE)

[English](README.md) | 中文 · [英文方法与协议](docs/method_and_protocol.md) · [中文推导](docs/core_algorithm.md)

用 PyTorch 从零重写论文 *Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023*
（[arXiv:2205.13504](https://arxiv.org/abs/2205.13504)）中的 **DLinear / NLinear / Linear**，在 4 个标准长时序预测数据集上与朴素、传统、深度基线公平对比，并完成两个扩展实验：**回看窗口敏感性分析**与 **DLinear + RevIN**。

> 北京工业大学《机器学习基础》结课大作业（2026 春）。下文所有数字均来自 [`results/`](results/) 中真实运行产生的 CSV/JSON，未抄录论文数值。
> 英文 [README.md](README.md) 为主版本，内容更完整；两者数字一致。

![主结果](figures/fig2_main_results.png)
*多变量测试 MSE 随预测步长的变化（越低越好）。线性模型（红/橙/绿）与闭式线性回归（棕）保持较低；LSTM 与 Transformer（青/蓝）在 ETTh1、ETTm1、Exchange 上明显更差，但 Transformer 在 Weather 上有竞争力。*

## 亮点

- **与论文核心结论一致**（对比的是小型 vanilla Transformer 编码器，而非论文中的 Autoformer/FEDformer/Informer 等）：在 16 个配置上（4 数据集 × 预测步长 {96,192,336,720}，回看 96），DLinear 的多变量 MSE 在 **13/16** 个配置上优于 Transformer，**16/16** 优于 LSTM；Transformer 平均 MSE 是 DLinear 的 **2.8 倍**，LSTM 为 **3.1 倍**（`results/summary_stats.json`）。闭式线性回归同样很有竞争力（16 个配置中有 7 个 MSE 低于 DLinear），这也印证了论文“简单线性映射就是强基线”的观点。
- **144 行结果**：9 种方法（Last-Value、历史均值、闭式线性回归、ARIMA、Transformer、LSTM、Linear、NLinear、DLinear）× 16 个配置，同时报告全变量与仅目标列 `OT` 的 MSE/MAE（ARIMA 是单变量模型，只有 `OT` 指标）。
- **扩展 A（回看窗口）**：ETTh1 上回看窗口从 24 增至 336 时，DLinear 的 MSE 下降 **13.8%**（0.4323 → 0.3727）；Transformer 不仅没有改善，在 L=720 时还恶化到 1.0481。
- **扩展 B（DLinear + RevIN，结果有好有坏，如实报告）**：RevIN 修复了 DLinear 在目标列 OT 上的水平漂移弱点（5/8 个配置更优；ETTh1 步长 720：**0.4514 → 0.0961**，略优于朴素的 Last-Value/历史均值基线（0.129/0.109），接近 NLinear（0.090））；看多变量整体 MSE 时仅 **3/8** 更优，在弱周期的 Exchange 上反而变差。
- **全部模型从零实现并带自检**：输出形状、分解重构误差（2.4e-7）、参数量与公式一致、过拟合检查。

## 方法

![DLinear 框架](figures/fig0_framework.png)

DLinear 先用滑动平均（核 25，边界复制填充）把输入窗口分解为**趋势项**，再用输入减去趋势项得到**季节项**。两部分各经过一个线性层（L→T）后相加得到预测，整个模型不含非线性、注意力或循环结构。NLinear 先减去最后一个观测值，经线性层后再加回；Linear 就是单层线性映射。三者都支持共享和逐通道独立（individual）两种模式。DLinear-RevIN 在 DLinear 外包一层可逆实例归一化（可逆性自检误差 1.9e-6）。详细推导见 [`docs/core_algorithm.md`](docs/core_algorithm.md)。

**实验协议**（沿用 Autoformer / LTSF-Linear）：
- 划分：ETT 系列按 12/4/4 月固定边界；Weather、Exchange 按 7:1:2。
- 标准化与指标：用训练集统计量做 z-score，MSE/MAE 在标准化空间计算。
- 训练：Adam + MSE 损失 + 早停，种子 2021。学习率：线性族 0.01，Transformer/LSTM 0.001，每个 epoch 减半；batch 32；最大 epoch/早停耐心：线性族 20/5，Transformer、LSTM 15/4。
- ARIMA(2,1,1) 是单变量模型，只在 `OT` 列上评测，测试集子采样 100 个窗口。
- 耗时：全部实验在 CPU 上完成，主实验总计约 69 分钟：ETTh1+Exchange 781.9 s（[`results/phase3_trial.log`](results/phase3_trial.log)），Weather+ETTm1 3336.6 s（[`results/phase3_backfill.log`](results/phase3_backfill.log)）；扩展实验日志见 [`results/phase4_run.log`](results/phase4_run.log)。

## 主要结果

完整的多变量 MSE/MAE 表见 [`results/main_table.md`](results/main_table.md)，仅 OT 列（含 ARIMA）的表见 [`results/main_table_ot.md`](results/main_table_ot.md)。
### 多变量 MSE（回看 96；8 种多变量方法中最优者加粗；历史均值列因篇幅省略）

| 数据集 | 步长 | Last-Value | LinearReg | Transformer | LSTM | Linear | NLinear | **DLinear** |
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

- DLinear 在多变量方法中的平均排名为 **2.38**。
- 需要如实说明：在 **Weather**（21 个变量、强周期）上，Transformer 在步长 96、192、336 上都优于 DLinear（即 13/16 统计中 DLinear 输掉的 3 个配置），并在 96 和 192 上优于所有线性模型（如步长 96：0.174 对最优线性模型 0.193）。
- 效率（ETTh1，步长 96）：DLinear 参数量 18,624，训练 4.3 s，MSE 0.385；Transformer 参数量 77,223，训练 55.3 s，MSE 0.530；LSTM 参数量 95,648，训练 18.2 s，MSE 0.862。耗时为原始机器上的实测墙钟时间，随硬件变化，只宜相对比较。右图左面板中 LinearReg、Linear、NLinear 参数量均为 9,312 且 MSE 接近，标记互相重叠。

<p align="center"><img src="figures/fig1_prediction_curve.png" width="48%"> <img src="figures/fig4_efficiency.png" width="48%"></p>

左图：ETTh1 的一个测试窗口，仅 `OT` 列。图例中的 MSE（0.385 / 0.530）是整个测试集、全部变量上的 MSE，并非所画窗口的误差。

### 扩展 A：回看窗口敏感性（ETTh1，步长 96，测试 MSE）

| 回看窗口（ETTh1, 步长 96） | L=24 | L=48 | L=96 | L=192 | L=336 | L=720 |
|---|---|---|---|---|---|---|
| DLinear | 0.4323 | 0.4019 | 0.3846 | 0.3783 | **0.3727** | 0.3815 |
| NLinear | 0.4416 | 0.3962 | 0.3897 | 0.3783 | **0.3781** | 0.3819 |
| Transformer | 0.6696 | 0.8363 | **0.5301** | 0.5317 | 0.7341 | 1.0481 |

线性模型随回看窗口加长持续改善（L=24→336：DLinear −13.8%，NLinear −14.4%）；Transformer 非单调，无法利用长历史。

<p align="center"><img src="figures/fig3_lookback.png" width="60%"></p>

### 扩展 B：DLinear 与 DLinear + RevIN（回看 96，测试 MSE）

| 数据集 | 步长 | DLinear（全变量） | +RevIN（全变量） | DLinear（OT） | +RevIN（OT） |
|---|---|---|---|---|---|
| ETTh1 | 96  | 0.3846 | 0.3859 | 0.0820 | **0.0568** |
| ETTh1 | 192 | 0.4483 | **0.4356** | 0.1697 | **0.0758** |
| ETTh1 | 336 | 0.4794 | **0.4779** | 0.1813 | **0.0911** |
| ETTh1 | 720 | 0.5424 | **0.4771** | 0.4514 | **0.0961** |
| Exchange | 96  | 0.0772 | 0.0825 | 0.0622 | 0.0675 |
| Exchange | 192 | 0.1496 | 0.1767 | 0.1168 | 0.1357 |
| Exchange | 336 | 0.2907 | 0.3374 | 0.3273 | **0.2620** |
| Exchange | 720 | 0.6193 | 0.9342 | 0.8264 | 0.8403 |

背景：在 `OT` 列上，普通 DLinear 在 ETTh1/ETTm1 的所有步长上都不如朴素的 Last-Value/历史均值基线（例如 ETTh1-720：0.451 对 0.129/0.109，见 [`results/main_table_ot.md`](results/main_table_ot.md)）。RevIN 弥补了这一水平漂移差距：加入 RevIN 后，DLinear 在 ETTh1 所有步长上的 OT-MSE 都低于两个朴素基线（步长 720：0.0961 对 0.129/0.109），但仍略高于按设计会减去最后观测值的 NLinear（0.090）。RevIN 是**有条件**的改进：在 Exchange 上多变量 MSE 反而变差，一种可能的解释是逐实例归一化抹去了变量间的尺度信息。

![扩展 B：DLinear 与 DLinear + RevIN 对比](figures/fig5_revin_comparison.png)

### 扩展 C：学习到的时间权重可视化与共享/独立通道消融

由于 DLinear 不含任何非线性，可以直接可视化 ETTh1（`L=96 → T=96`）上学到的 `96 × 96` 季节权重矩阵 `W_s`（呈现清晰的 24 小时周期对角条纹）与趋势权重矩阵 `W_t`（权重集中在最近历史步）。

在 ETTh1、Weather、Exchange 三个数据集的 12 组配置上对比共享权重（`individual=False`）与逐通道独立权重（`individual=True`）（`results/ablation_individual.csv`、`results/ablation_stats.json`）：

- **Weather（21 异质气象变量）：** 独立通道 **4/4 全胜**（平均 MSE 降 **11.5%**，如 `T=96` 从 `0.1986` 降至 **`0.1614`**），在原来共享权重输给 Transformer 的 96/192/336 三个步长上全部反超 Transformer（`0.174 / 0.226 / 0.283`）。
- **ETTh1（7 变量）：** 独立通道 **3/4 胜出**（平均 MSE 降 **2.6%**，`T=720` 的 `OT` 列 MSE 从 `0.4514` 降至 `0.1620`）。
- **Exchange（8 汇率变量，小样本）：** **2/4 持平偏弱**（平均 **+1.5%**），短步长过拟合（`T=96: 0.0772 → 0.0922`），长步长略有收益（`T=336/720`），体现了清晰的偏差-方差权衡。

![学习到的权重矩阵与共享/独立消融](figures/fig6_weights_and_individual.png)

## 快速开始

以下命令均需在仓库根目录执行（`data/ETTh1.csv` 等数据路径相对于仓库根目录）。

```bash
pip install -r requirements.txt
make verify                                      # 运行 10 项无副作用单测、144 行结果一致性审计与语法检查

# 如需重新下载数据并跑完训练与绘图：
python scripts/download_data.py --root ./data    # 从 HuggingFace pkr7098/time-series-forecasting-datasets 下载
python src/smoke_test.py && python src/test_models.py && python src/test_baselines.py
python src/exp/run_main.py --datasets ETTh1 ETTm1 Weather Exchange --pred_lens 96 192 336 720 --seq_len 96 --fresh
python src/exp/make_table.py
python src/exp/run_innovation.py --fresh && python src/exp/make_innovation_table.py
python src/report/framework_diagram.py && python src/viz/make_figures.py && python src/viz/plot_revin.py
```

绘图字体目录可通过环境变量 `FONT_DIR` 指定，未设置或缺失时自动回退到系统衬线字体。图中文字均为英文；fig1 通过在 ETTh1 上重训 DLinear 与 Transformer（L=96、T=96、种子 2021）生成，图例中的 MSE（0.385 / 0.530）与 `results/main_results.csv` 中的已存结果一致。

注意 `run_main.py` 默认向 `results/main_results.csv` 追加结果，传入 `--fresh` 才会从头开始。

自检脚本 `src/test_*.py` 与 `make_figures.py` 会改写 `results/phase*_*.json` 与 `figures/fig1-4.png`；日常验证请用无副作用的 `make verify`，或用 `git checkout results figures` 恢复提交版本。

## 本仓库的复核运行

- **`make verify`（`tests/`，无副作用）：** **11 项全部通过**，覆盖全部 6 个已注册模型的前向形状（共享/独立模式）、`SeriesDecomp` 精确重构与线性趋势检验、`RevIN` 可逆性与常数序列稳定性、闭式参数量校验、合成信号收敛、MSE/MAE 精确性、144 行主实验与 24 行共享/独立消融 CSV/JSON 及保存权重文件的一致性复算，以及所有 README/文档本地链接检查。
- 完整数据与基线检查（此前在 CPU-only Python 3.13、torch 2.12 CPU 上跑完）：
  - `smoke_test.py` 通过，数据划分与协议一致（如 ETTh1 训练/验证/测试窗口数为 8449/2785/2785）。
  - `test_models.py` 输出 `全部通过：True`（`results/phase1_model_check.json` 中 `ALL_PASS: true`）：最大重构误差 2.38e-7，DLinear 共享模式参数量 18,624，合成数据过拟合测试中损失从 44.18 降至 0.108。
  - `test_baselines.py` 输出 `全部通过：True`（`results/phase2_baseline_check.json` 中 `ALL_PASS: true`）：Last-Value 1.2944、历史均值 0.7008、线性回归 0.3827，Transformer/LSTM 前向与反向传播正常。
  - 重训 DLinear（ETTh1，L=96，T=96，种子 2021）得到 **MSE 0.3846 / MAE 0.3962**，与 `results/main_results.csv` 中存档的数值完全一致。

## 仓库结构

```
src/
  data_provider/   数据划分、滑动窗口、z-score 标准化、时间特征
  models/          分解、DLinear、NLinear、Linear、RevIN、DLinear-RevIN、Transformer、LSTM、build_model 工厂
  baselines/       statistical.py：Last-Value、历史均值、线性回归、ARIMA
  exp/             trainer.py（统一训练循环）、run_main.py、run_innovation.py、make_*table.py
  viz/             plot_style.py、make_figures.py、plot_revin.py
  report/          framework_diagram.py
  utils/           指标、早停、学习率调度、随机种子
  smoke_test.py、test_models.py、test_baselines.py
tests/             无副作用单测 + 144 行结果一致性与链接完整性审计
scripts/download_data.py
results/           main_results.csv/json（144 行）、结果表（.md）、回看/RevIN CSV、自检 JSON、运行日志
figures/           fig0-fig5（PNG，300 dpi）
docs/              method_and_protocol.md（英文）、core_algorithm.md（中文）
Makefile           一键运行 verify / test / verify-results / lint / plot-revin
pyproject.toml     包元数据与测试配置
```

## 作者与致谢

- **个人提交**：本项目是我的个人课程作业，由我设计并实现；AI 编程助手仅用于一小部分代码和文档。所有数字均来自有日志记录的真实运行。课程答辩由三人小组进行，答辩材料不包含在本仓库中。
- 未使用课程提供的框架代码。模型依据论文描述重写，没有复制官方仓库 [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) 的代码。
- 参考文献：Zeng et al., AAAI 2023；RevIN（Kim et al., ICLR 2022）。数据集来自 Autoformer/Informer 基准。

许可证：MIT。
