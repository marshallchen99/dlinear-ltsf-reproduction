# 核心算法描述

> 本文档系统说明主线方法 **DLinear** 及其两个消融对照 **Linear / NLinear** 的实现细节，
> 含数学形式化、关键代码片段与设计动机。
> 所有代码均为本项目从零重写（`src/models/`），并通过 `src/test_models.py` 的形状、
> 分解重构、参数量、过拟合四项自检（结果见 `results/phase1_model_check.json`）。

## 4.1 问题形式化

长时序预测（Long-term Time Series Forecasting, LTSF）：给定多变量历史观测窗口

$$\mathbf{X} = [\mathbf{x}_1, \mathbf{x}_2, \dots, \mathbf{x}_L] \in \mathbb{R}^{L \times C},$$

其中 $L$ 为回看窗口长度（`seq_len`），$C$ 为变量数；目标是预测未来 $T$ 步

$$\hat{\mathbf{Y}} = [\hat{\mathbf{x}}_{L+1}, \dots, \hat{\mathbf{x}}_{L+T}] \in \mathbb{R}^{T \times C},$$

$T$ 为预测步长（`pred_len`），本项目取 $T \in \{96,192,336,720\}$。
评价指标为标准化空间下的 MSE 与 MAE。

## 4.2 主线方法 DLinear

### 4.2.1 总体结构

DLinear 的设计哲学是“**用最简单的模型逼近时序的本质规律**”。它只包含两步：
**序列分解**与**两路线性映射**，不含任何非线性激活、注意力或循环结构。整体数据流：

```
X (L×C)
  │  序列分解 (moving average)
  ├──────────────► X_s  季节/残差项 (L×C)
  └──────────────► X_t  趋势项     (L×C)
        │ 线性层 W_s (L→T)            │ 线性层 W_t (L→T)
        ▼                            ▼
      Y_s (T×C)                    Y_t (T×C)
        └──────────── 相加 ──────────┘
                      ▼
                Ŷ = Y_s + Y_t  (T×C)
```

### 4.2.2 序列分解（Series Decomposition）

任意序列可近似分解为缓变的**趋势项**与围绕趋势波动的**季节/残差项**之和。
趋势项由核大小为 $k$ 的**滑动平均**得到：

$$\mathbf{X}_t = \mathrm{AvgPool}_{k}\big(\mathrm{Pad}(\mathbf{X})\big), \qquad
\mathbf{X}_s = \mathbf{X} - \mathbf{X}_t .$$

为使输出长度与输入一致，先在序列两端各做 $\lfloor (k-1)/2 \rfloor$ 步的**边界复制填充**
（front/end padding）——用首/尾值复制而非补零，避免在序列两端引入虚假趋势。
本项目默认 $k=25$（论文设置）。关键实现：

```python
class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):                       # x: (B, L, C)
        pad_len = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad_len, 1)   # 用首值左填充
        end   = x[:, -1:, :].repeat(1, pad_len, 1)   # 用尾值右填充
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))             # 在时间维池化
        return x.permute(0, 2, 1)                     # (B, L, C)

class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend          # 恒满足 seasonal + trend == x
        return seasonal, trend
```

> 自检验证：对任意输入，`seasonal + trend` 与原序列逐元素之差的最大值为 $2.4\times10^{-7}$
> （float32 舍入级别），重构关系严格成立；对纯线性上升序列，分解所得季节项中段均值为 $0$，
> 说明趋势被正确剥离。

### 4.2.3 双路线性映射

对分解得到的两项，DLinear 在**时间维**上各接一个线性层，把 $L$ 维历史映射为 $T$ 维未来：

$$\mathbf{Y}_s = \mathbf{X}_s^\top \mathbf{W}_s^\top + \mathbf{b}_s, \quad
\mathbf{Y}_t = \mathbf{X}_t^\top \mathbf{W}_t^\top + \mathbf{b}_t, \quad
\hat{\mathbf{Y}} = \mathbf{Y}_s + \mathbf{Y}_t,$$

其中 $\mathbf{W}_s, \mathbf{W}_t \in \mathbb{R}^{T \times L}$。关键实现：

```python
class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, channels=7, individual=False, kernel_size=25):
        super().__init__()
        self.decomp = SeriesDecomp(kernel_size)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend    = nn.Linear(seq_len, pred_len)
        # individual=True 时改用 nn.ModuleList，每个变量一对独立线性层

    def forward(self, x):                              # x: (B, L, C)
        seasonal, trend = self.decomp(x)
        seasonal = seasonal.permute(0, 2, 1)          # (B, C, L)
        trend    = trend.permute(0, 2, 1)
        out = self.linear_seasonal(seasonal) + self.linear_trend(trend)  # (B, C, T)
        return out.permute(0, 2, 1)                    # (B, T, C)
```

### 4.2.4 两种参数共享模式

- **共享（individual=False，默认）**：所有 $C$ 个变量共用同一对 $\mathbf{W}_s,\mathbf{W}_t$。
  参数量 $=2(LT+T)$，与变量数无关，适合变量动态相似的数据（如 ETT）。
- **独立（individual=True）**：每个变量各用一对线性层，参数量 $=2C(LT+T)$，
  表达力更强但更易过拟合，适合变量差异大的数据。

以 $L=T=96, C=7$ 为例，自检实测参数量与解析公式完全一致：

| 模型 | 共享模式参数量 | 独立模式参数量 |
|------|---------------|----------------|
| DLinear | $2(LT+T)=18\,624$ | $2C(LT+T)=130\,368$ |
| Linear  | $LT+T=9\,312$ | $C(LT+T)=65\,184$ |
| NLinear | $LT+T=9\,312$ | $C(LT+T)=65\,184$ |

可见即便独立模式，DLinear 参数量也仅十万量级，远小于 Informer/Autoformer 等动辄百万至千万参数的 Transformer。

## 4.3 消融对照模型

为定量分析 DLinear 中“分解”与“归一化”各自的作用，实现两个对照模型。

### 4.3.1 Linear（去掉分解与归一化）

最朴素的单层线性，直接把历史窗口映射到未来：
$\hat{\mathbf{Y}} = \mathbf{X}^\top \mathbf{W}^\top + \mathbf{b}$，$\mathbf{W}\in\mathbb{R}^{T\times L}$。
与 DLinear 对比即可量化**序列分解**带来的增益。

### 4.3.2 NLinear（仅加最后值归一化）

针对训练/测试间存在**分布漂移**的数据，NLinear 先减去历史窗口的最后一个观测值，
线性映射后再加回：

$$\mathbf{z} = \mathbf{X} - \mathbf{x}_L,\quad
\hat{\mathbf{Y}} = \big(\mathbf{z}^\top \mathbf{W}^\top + \mathbf{b}\big) + \mathbf{x}_L .$$

```python
class NLinear(nn.Module):
    def forward(self, x):                       # x: (B, L, C)
        seq_last = x[:, -1:, :].detach()        # 取每个变量的最后值作基准
        x = x - seq_last                        # 平移到相对坐标
        out = self.linear(x.permute(0, 2, 1)).permute(0, 2, 1)
        return out + seq_last                   # 还原绝对坐标
```

这样模型只需预测“相对于当前水平的变化量”，对 Exchange-Rate 这类随时间整体漂移的序列尤为有效。
它是一种零额外参数的轻量实例归一化，可视为扩展实验中的 **RevIN** 的特例。

## 4.4 训练与评测设置

- **损失函数**：MSE（与评测主指标一致）。
- **优化器**：Adam。**学习率**：DLinear 系列默认 $5\times10^{-3}\sim10^{-2}$，逐 epoch 减半。
- **早停**：以验证集 loss 为准，patience 较小（DLinear 收敛极快，通常数个 epoch 内完成）。
- **标准化**：仅用训练集统计量做 z-score，应用于验证/测试，杜绝信息泄漏；
  指标在标准化空间计算，与 Autoformer/LTSF-Linear 论文协议一致，便于横向对照。
- **公平性**：所有模型（含 Transformer 基线）共享完全相同的数据划分与滑动窗口切分。

## 4.5 实现正确性自检（results/phase1_model_check.json）

`src/test_models.py` 做四项健全性检查，全部通过（`ALL_PASS=true`）：

1. **前向形状**：3 模型 × {共享, 独立} 共 6 种配置，输入 $(B,L,C)$ 均输出 $(B,T,C)$。
2. **分解重构**：多种核大小下 $\text{seasonal}+\text{trend}=\mathbf{X}$ 恒成立（最大误差 $2.4\times10^{-7}$）。
3. **参数量**：与上表解析公式逐一吻合。
4. **过拟合自检**：在合成的“趋势+多周期”正弦序列上训练 300 步，三模型 MSE 均从约 $44$
   （NLinear 约 $10.5$，因其已隐式预测“维持最后值”）降至 $0.1$ 量级（降至初值的 $0.2\%\sim1.2\%$），
   证明“分解 → 线性映射 → 反向传播 → 参数更新”整条训练链路真实可用。

> 注：4.5 的过拟合数值仅用于验证实现正确性，**不是**论文复现结果；正式 MSE/MAE 对比见 README 与 `results/main_table.md`。
