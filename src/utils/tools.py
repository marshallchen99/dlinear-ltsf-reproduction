"""
tools.py
========
训练过程通用工具：随机种子、早停、学习率调整。
"""

import random

import numpy as np
import torch


def set_seed(seed: int = 2021):
    """固定所有随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 让 cudnn 走确定性路径（CPU 训练时无影响）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """验证集 loss 不再下降则提前停止，并保存当前最优权重。

    与官方设置一致：patience 默认较小，配合少量 epoch 即可收敛（DLinear 收敛很快）。
    """

    def __init__(self, patience: int = 3, verbose: bool = False, delta: float = 0.0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"    EarlyStopping 计数: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save_checkpoint(val_loss, model, path)
            self.counter = 0

    def _save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f"    验证 loss 下降 ({self.val_loss_min:.6f} -> {val_loss:.6f})，保存模型")
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss


def adjust_learning_rate(optimizer, epoch, learning_rate, lradj="type1"):
    """学习率调度。type1：每个 epoch 减半（官方 DLinear 常用设置）。"""
    if lradj == "type1":
        lr = learning_rate * (0.5 ** ((epoch - 1) // 1))
    elif lradj == "type2":
        lr = learning_rate * (0.5 ** ((epoch - 1) // 2))
    else:
        lr = learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr
