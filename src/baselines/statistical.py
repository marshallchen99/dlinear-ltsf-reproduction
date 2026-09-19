"""
statistical.py
==============
非神经网络的对比基线（朴素 + 传统）。它们**无需梯度训练**，直接在与神经模型
**完全相同的标准化测试窗口**上产生预测，保证对比公平。

包含
----
1. Last-Value（重复最后值）       —— 朴素基线
2. Historical-Mean（历史窗口均值）—— 朴素基线
3. Linear-Regression（闭式最小二乘）—— 传统/经典方法
4. ARIMA（差分自回归滑动平均）     —— 传统/经典方法

统一返回 `(preds, trues)`，形状均为 (N, pred_len, C')：
- 前三者 C' = 全部变量数 C；
- ARIMA 计算量大且为单变量模型，仅在**目标列 OT**上评测（C'=1），并对测试窗口**子采样**，
  评测时需与其它方法在“同一目标列、同一组窗口”上对照才公平（见 Phase 3 实现）。

所有指标在标准化空间计算，与论文协议一致。
"""

import numpy as np


# ---------------------------------------------------------------------------
# 通用：从 Dataset 抽取滑动窗口为数组，可选等间隔子采样
# ---------------------------------------------------------------------------
def extract_windows(dataset, pred_len, max_samples=None):
    """返回 X:(n, seq_len, C) 历史输入, Y:(n, pred_len, C) 预测目标。

    max_samples 不为 None 且窗口数超过它时，用等间隔索引子采样到 max_samples 个。
    """
    n = len(dataset)
    idx = np.arange(n)
    if max_samples is not None and n > max_samples:
        idx = np.linspace(0, n - 1, max_samples).astype(int)
    X = np.stack([dataset[i][0] for i in idx])              # (n, seq_len, C)
    Y = np.stack([dataset[i][1][-pred_len:] for i in idx])  # (n, pred_len, C)
    return X.astype(np.float64), Y.astype(np.float64)


# ---------------------------------------------------------------------------
# 1) Last-Value：预测 = 历史窗口最后一个时刻的值，重复 pred_len 次
# ---------------------------------------------------------------------------
def last_value(test_ds, pred_len, max_samples=None):
    X, Y = extract_windows(test_ds, pred_len, max_samples)
    pred = np.repeat(X[:, -1:, :], pred_len, axis=1)
    return pred, Y


# ---------------------------------------------------------------------------
# 2) Historical-Mean：预测 = 历史窗口的均值，重复 pred_len 次
# ---------------------------------------------------------------------------
def historical_mean(test_ds, pred_len, max_samples=None):
    X, Y = extract_windows(test_ds, pred_len, max_samples)
    mean = X.mean(axis=1, keepdims=True)                    # (n, 1, C)
    pred = np.repeat(mean, pred_len, axis=1)
    return pred, Y


# ---------------------------------------------------------------------------
# 3) Linear-Regression：闭式最小二乘，把 seq_len 历史线性映射到 pred_len 未来
#    —— 各变量共享同一映射（与 DLinear 的 shared 模式对应），在训练窗口上拟合。
#    这是“Linear”神经模型的闭式版本，作为经典统计基线。
# ---------------------------------------------------------------------------
def linear_regression(train_ds, test_ds, seq_len, pred_len, max_train=5000):
    from sklearn.linear_model import LinearRegression

    Xtr, Ytr = extract_windows(train_ds, pred_len, max_samples=max_train)
    n, _, C = Xtr.shape
    # 把 (窗口, 变量) 都摊平成样本：每个变量的每个窗口视为一条 seq_len->pred_len 样本
    Xtr_p = Xtr.transpose(0, 2, 1).reshape(-1, seq_len)    # (n*C, seq_len)
    Ytr_p = Ytr.transpose(0, 2, 1).reshape(-1, pred_len)   # (n*C, pred_len)
    reg = LinearRegression().fit(Xtr_p, Ytr_p)

    Xte, Yte = extract_windows(test_ds, pred_len)          # 全部测试窗口
    nte = Xte.shape[0]
    Xte_p = Xte.transpose(0, 2, 1).reshape(-1, seq_len)
    pred_p = reg.predict(Xte_p)                            # (nte*C, pred_len)
    pred = pred_p.reshape(nte, C, pred_len).transpose(0, 2, 1)
    return pred, Yte


# ---------------------------------------------------------------------------
# 4) ARIMA：单变量（目标列 OT），逐窗口在 96 点历史上拟合并向前预测 pred_len 步。
#    计算量大，故对测试窗口子采样（max_windows）；拟合失败时回退为重复最后值。
# ---------------------------------------------------------------------------
def arima(test_ds, pred_len, order=(2, 1, 1), max_windows=100, target_index=-1):
    from statsmodels.tsa.arima.model import ARIMA as _ARIMA
    import warnings
    warnings.filterwarnings("ignore")

    Xte, Yte = extract_windows(test_ds, pred_len, max_samples=max_windows)
    n = Xte.shape[0]
    preds = np.zeros((n, pred_len), dtype=np.float64)
    trues = Yte[:, :, target_index]                        # (n, pred_len)
    n_fail = 0
    for i in range(n):
        hist = Xte[i, :, target_index]
        try:
            model = _ARIMA(hist, order=order).fit()
            fc = np.asarray(model.forecast(pred_len), dtype=np.float64)
            if not np.all(np.isfinite(fc)):
                raise ValueError("non-finite forecast")
            preds[i] = fc
        except Exception:
            preds[i] = hist[-1]                            # 回退：重复最后值
            n_fail += 1
    return preds[:, :, None], trues[:, :, None], n_fail
