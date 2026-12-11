"""
trainer.py  —— 阶段 3 统一训练/评测引擎
=========================================
把数据加载、模型构造、训练循环、评测串成一条统一流程，供所有**神经模型**
（DLinear / Linear / NLinear / Transformer / LSTM）公平对比使用。

设计原则
--------
1. **公平**：所有模型共用同一 Dataset 划分、同一滑动窗口、同一标准化（已在 data_loader 保证）。
2. **可复现**：固定随机种子；早停以验证集 loss 为准并保存最优权重。
3. **双指标**：同时报告
   - 多变量指标 MSE/MAE（对全部 C 个变量）；
   - 目标列指标 MSE_OT/MAE_OT（仅 OT 列）——这样单变量的 ARIMA 能与其它模型在 OT 上对齐比较。
4. 评测指标在**标准化空间**计算（与 Autoformer/LTSF-Linear 协议一致）。

对外主接口
----------
    train_eval_neural(model_name, dataset, seq_len, pred_len, ...) -> dict(结果)
"""

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_provider.data_loader import build_dataset
from models import build_model
from utils.metrics import MSE, MAE
from utils.tools import set_seed, EarlyStopping, adjust_learning_rate


# ---------------------------------------------------------------------------
# 默认超参：线性族与深度模型分开给（深度模型学习率更小、训练更久）
# ---------------------------------------------------------------------------
DEFAULT_HP = {
    "DLinear":       dict(lr=0.01,  epochs=20, batch=32, patience=5, lradj="type1"),
    "Linear":        dict(lr=0.01,  epochs=20, batch=32, patience=5, lradj="type1"),
    "NLinear":       dict(lr=0.01,  epochs=20, batch=32, patience=5, lradj="type1"),
    "DLinear-RevIN": dict(lr=0.01,  epochs=20, batch=32, patience=5, lradj="type1"),
    "Transformer":   dict(lr=0.001, epochs=15, batch=32, patience=4, lradj="type1"),
    "LSTM":          dict(lr=0.001, epochs=15, batch=32, patience=4, lradj="type1"),
}

# 深度模型的结构超参（保持“轻量但完整”，参数量远小于官方 Transformer 基线即可）
MODEL_STRUCT = {
    "Transformer":   dict(d_model=64, n_heads=4, e_layers=2, d_ff=128, dropout=0.1),
    "LSTM":          dict(hidden=64, num_layers=2, dropout=0.1),
    "DLinear":       dict(kernel_size=25),
    "DLinear-RevIN": dict(kernel_size=25, affine=True),
}


def _make_loaders(dataset, seq_len, label_len, pred_len, batch, features="M"):
    sets = {flag: build_dataset(dataset, "data", flag, seq_len, label_len, pred_len,
                                features=features)
            for flag in ("train", "val", "test")}
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch, shuffle=True, drop_last=True),
        "val":   DataLoader(sets["val"], batch_size=batch, shuffle=False),
        "test":  DataLoader(sets["test"], batch_size=batch, shuffle=False),
    }
    return sets, loaders


def _run_epoch(model, loader, pred_len, optimizer=None, device="cpu"):
    """跑一个 epoch。optimizer 为 None 时为评测模式（不更新参数）。返回平均 loss。"""
    train = optimizer is not None
    model.train(train)
    lossf = nn.MSELoss()
    total, n = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y, _, _ in loader:
            x = x.float().to(device)
            target = y[:, -pred_len:, :].float().to(device)   # 只取预测段
            if train:
                optimizer.zero_grad()
            out = model(x)
            loss = lossf(out, target)
            if train:
                loss.backward()
                optimizer.step()
            bs = x.size(0)
            total += loss.item() * bs
            n += bs
    return total / max(n, 1)


@torch.no_grad()
def _predict(model, loader, pred_len, device="cpu"):
    """收集整段测试集的预测与真值，返回 (preds, trues)，形状 (N, pred_len, C)。"""
    model.eval()
    preds, trues = [], []
    for x, y, _, _ in loader:
        x = x.float().to(device)
        out = model(x).cpu().numpy()
        preds.append(out)
        trues.append(y[:, -pred_len:, :].numpy())
    return np.concatenate(preds), np.concatenate(trues)


def train_eval_neural(model_name, dataset, seq_len, pred_len, label_len=48,
                      hp=None, seed=2021, device="cpu", ckpt_dir="checkpoints",
                      verbose=False, struct_override=None, return_model=False):
    """训练并评测一个神经模型，返回结果字典（含双指标、参数量、训练时间）。"""
    import os
    set_seed(seed)
    hp = {**DEFAULT_HP[model_name], **(hp or {})}
    struct = {**MODEL_STRUCT.get(model_name, {}), **(struct_override or {})}

    sets, loaders = _make_loaders(dataset, seq_len, label_len, pred_len, hp["batch"])
    channels = sets["train"].data_x.shape[1]

    model = build_model(model_name, seq_len, pred_len, channels, **struct).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"])

    os.makedirs(ckpt_dir, exist_ok=True)
    tag = "_".join(f"{k}{v}" for k, v in sorted((struct_override or {}).items()))
    suffix = f"_{tag}_s{seed}" if tag or seed != 2021 else ""
    ckpt = os.path.join(ckpt_dir, f"{model_name}_{dataset}_{seq_len}_{pred_len}{suffix}.pth")
    stopper = EarlyStopping(patience=hp["patience"], verbose=verbose)

    t0 = time.time()
    for epoch in range(1, hp["epochs"] + 1):
        tr_loss = _run_epoch(model, loaders["train"], pred_len, optimizer, device)
        va_loss = _run_epoch(model, loaders["val"], pred_len, None, device)
        if verbose:
            print(f"    [{model_name}/{dataset}/pl{pred_len}] epoch {epoch} "
                  f"train={tr_loss:.4f} val={va_loss:.4f}")
        stopper(va_loss, model, ckpt)
        if stopper.early_stop:
            if verbose:
                print(f"    早停于 epoch {epoch}")
            break
        adjust_learning_rate(optimizer, epoch + 1, hp["lr"], hp["lradj"])
    train_time = time.time() - t0

    # 载入最优权重做测试
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    preds, trues = _predict(model, loaders["test"], pred_len, device)

    # 双指标：全变量 + 仅目标列 OT（约定 OT 为最后一列）
    mse, mae = MSE(preds, trues), MAE(preds, trues)
    mse_ot, mae_ot = MSE(preds[..., -1:], trues[..., -1:]), MAE(preds[..., -1:], trues[..., -1:])

    res = {
        "model": model_name, "dataset": dataset, "seq_len": seq_len, "pred_len": pred_len,
        "MSE": round(float(mse), 4), "MAE": round(float(mae), 4),
        "MSE_OT": round(float(mse_ot), 4), "MAE_OT": round(float(mae_ot), 4),
        "n_params": int(n_params), "train_time_sec": round(train_time, 1),
        "n_test": int(preds.shape[0]), "channels": int(channels),
        "epochs_run": epoch, "kind": "neural",
    }
    if return_model:
        return res, model
    return res
