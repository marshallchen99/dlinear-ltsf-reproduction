# DLinear：什么时候线性预测能超过 Transformer？

[English](README.md) · [算法推导](docs/core_algorithm.md) · [实验协议](docs/method_and_protocol.md) · [完整结果](results/main_table.md)

这是我在北京工业大学《机器学习基础》课程中完成的个人项目。我用 PyTorch 实现了 [Zeng 等人（AAAI 2023）](https://arxiv.org/abs/2205.13504)提出的 DLinear、NLinear 和 Linear，在四个数据集上与六种基线比较。

**给定过去 96 步的观测值，共享权重的 DLinear 在 16 组比较中有 13 组测试 MSE 低于小型 Transformer 编码器。三个例外全部出现在 Weather。** 这引出了后续实验：气温、风速等变量是否应该共用一套预测权重？

![四个数据集上六种模型的多变量测试误差](figures/fig2_main_results.png)

图中展示六种方法。另两种朴素基线见[完整多变量结果](results/main_table.md)。[ARIMA](results/main_table_ot.md) 仅在目标列 `OT` 上抽取 100 个窗口评测，不参与全窗口排名。

## 快速开始

在仓库根目录执行，使用 Python 3.10 及以上版本和 Make。只看结果时无需下载数据集或安装 PyTorch。

```bash
python -m pip install numpy matplotlib
make verify-results
make figures
```

完整模型测试：

```bash
python -m pip install -r requirements.txt
make verify
```

主实验有 [144 条 CSV 记录](results/main_results.csv)和[对应的 JSON](results/main_results.json)。从原始数据开始训练的命令见[英文说明](README.md#training-from-raw-data)。重训会改写本地结果，建议在独立副本中运行。

## 模型与实验设置

输入是一段历史观测，监督信号是此后 `T` 步各变量的真实值，神经模型以均方误差为损失。标准化只使用训练集的均值和标准差，误差也在标准化空间计算。预测步长为 96、192、336 和 720，随机种子为 2021。

![DLinear 分解并预测趋势项与残差项](figures/fig0_framework.png)

[DLinear](src/models/dlinear.py) 用长度为 25 的滑动平均提取趋势，剩余部分作为季节项，两者分别做线性预测后相加。[Linear](src/models/linear.py) 只用一个线性层；[NLinear](src/models/nlinear.py) 先减去最后一个观测值，预测后再加回。对照的 [Transformer](src/models/transformer.py) 是两层编码器，并未覆盖原论文中的全部深度模型。

## 共享权重还是逐通道建模？

后续实验对比了共享一对线性层和每个变量各用一对线性层的效果。两种设置都只用该变量自身的历史做预测。[24 次运行](results/ablation_individual.csv)组成 12 对，逐通道模型在其中 **9 对**的多变量 MSE 更低。

![ETTh1 时间权重与三个数据集的通道共享消融](figures/fig6_weights_and_individual.png)

上排是 [ETTh1 的两张权重矩阵](results/etth1_dlinear_weights.npz)，各自使用独立色标。季节项的对角条纹间隔为 24 小时。下排是各预测步长的比较：

- **Weather**：四个步长均改善，各步长相对变化的平均值为 **−11.45%**。步长 96 时，MSE 从 `0.1986` 降至 `0.1614`，低于 Transformer 的 `0.1739`。此时参数量也变为原来的 21 倍，实验无法单独区分参数量和权重共享的影响。
- **ETTh1**：三个步长改善，步长 336 时从 `0.4794` 升到 `0.4851`。
- **Exchange**：步长 96、192 的误差升高，336、720 的误差降低。仅凭测试误差不能判定过拟合。

## 单窗口预测与整体表现

![ETTh1 测试集正中间的油温预测窗口](figures/fig1_prediction_curve.png)

图中是 ETTh1 测试集正中间的窗口（从 0 开始编号为 1392）。图例只计算这 96 个小时的油温误差。可查看[逐点观测和预测](results/etth1_forecast.csv)。本地有原始数据时，`make verify-results` 会独立校验窗口位置及标准化后的观测值。

![ETTh1 步长 96 时的多变量误差、参数量和耗时](figures/fig4_efficiency.png)

在全部测试窗口、七个变量上，普通最小二乘回归的 MSE 为 `0.3827`，略低于 DLinear 的 `0.3846`。图中为原始 CPU 运行耗时，神经模型包含训练和验证，线性回归包含拟合与预测，不能当作推理延迟。

## 回看窗口与归一化

[回看窗口实验](results/lookback_sensitivity.csv)：在 ETTh1 上预测未来 96 小时，历史窗口从 24 小时增加到 336 小时时，DLinear 的 MSE 从 `0.4323` 降到 `0.3727`；继续加到 720 小时后回升至 `0.3815`。Transformer 在六个窗口中表现最好的是 96 小时。

![回看窗口与测试误差](figures/fig3_lookback.png)

[RevIN](https://iclr.cc/virtual/2022/poster/6034) 在每个输入窗口内分通道归一化，预测后再恢复尺度。[八组比较](results/revin_compare.csv)中，目标列误差有五组下降，多变量误差只有三组下降。ETTh1 步长 720 的目标列误差从 `0.4514` 降到 `0.0961`，而 Exchange 四个步长的多变量误差均升高。

![加入 RevIN 前后的多变量和目标列误差](figures/fig5_revin_comparison.png)

## 项目分工

这是我在 2026 年春季独立提交的课程作业。线性模型依据论文实现，未使用课程框架代码。课堂答辩由三人共同完成。原始作业中的少量代码和文档使用了 AI 编程助手，后续的通道共享实验、测试、绘图与文档整理也使用了 AI 辅助。

[MIT 许可证](LICENSE)
