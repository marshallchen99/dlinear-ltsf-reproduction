"""
test_models.py  —— 阶段 1 模型自检脚本
======================================
在不接入真实数据集训练的前提下，验证三个模型实现是否正确、可训练。共四项检查：

  1) 前向形状：DLinear/Linear/NLinear 在 individual=False/True 两种模式下，
     输入 (B,seq_len,C) 都应输出 (B,pred_len,C)。
  2) 分解重构：SeriesDecomp 的 seasonal + trend 必须逐元素等于原序列（恒等关系）。
  3) 参数量：与解析公式核对，确认共享/独立两种模式的参数规模符合预期。
  4) 过拟合自检：在一小段**合成正弦序列**上训练若干步，loss 必须显著下降，
     证明“分解→线性→反传→更新”整条训练链路真实可用（这是健全性检查，非论文结果）。

结果写入 results/phase1_model_check.json。
运行：
    python src/test_models.py
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import build_model, SeriesDecomp
from models import DLinear, Linear, NLinear  # noqa: F401  (便于直接引用)

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(PROJ, "results")

SEQ_LEN, PRED_LEN, C, B = 96, 96, 7, 8
torch.manual_seed(2021)
np.random.seed(2021)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --- 1) 前向形状 ---
def check_forward_shapes():
    res = {}
    x = torch.randn(B, SEQ_LEN, C)
    for name in ["DLinear", "Linear", "NLinear"]:
        for individual in (False, True):
            m = build_model(name, SEQ_LEN, PRED_LEN, C, individual=individual)
            y = m(x)
            ok = tuple(y.shape) == (B, PRED_LEN, C)
            res[f"{name}_individual={individual}"] = {
                "out_shape": list(y.shape), "ok": bool(ok)}
    return res


# --- 2) 分解重构 ---
def check_decomposition():
    x = torch.randn(B, SEQ_LEN, C)
    for k in (5, 25, 49):
        decomp = SeriesDecomp(kernel_size=k)
        seasonal, trend = decomp(x)
        recon_err = float((seasonal + trend - x).abs().max())
        shape_ok = (seasonal.shape == x.shape and trend.shape == x.shape)
        if not (recon_err < 1e-5 and shape_ok):
            return {"kernel": k, "recon_max_err": recon_err,
                    "shape_ok": shape_ok, "ok": False}
    # 额外：纯趋势序列（线性上升）应使 seasonal≈0
    t = torch.arange(SEQ_LEN, dtype=torch.float32).view(1, SEQ_LEN, 1).repeat(B, 1, C)
    s, tr = SeriesDecomp(25)(t)
    # 端点受边界填充影响，取中间段评估
    mid_seasonal = float(s[:, 25:-25, :].abs().mean())
    return {"recon_max_err": recon_err, "shape_ok": True,
            "linear_trend_mid_seasonal_mean": round(mid_seasonal, 6), "ok": True}


# --- 3) 参数量核对 ---
def check_param_counts():
    res = {}
    # 共享模式：DLinear=2*(seq*pred+pred)，Linear/NLinear=seq*pred+pred
    one_linear = SEQ_LEN * PRED_LEN + PRED_LEN
    expect_shared = {"DLinear": 2 * one_linear, "Linear": one_linear, "NLinear": one_linear}
    expect_indiv = {k: v * C for k, v in expect_shared.items()}
    for name in ["DLinear", "Linear", "NLinear"]:
        ms = build_model(name, SEQ_LEN, PRED_LEN, C, individual=False)
        mi = build_model(name, SEQ_LEN, PRED_LEN, C, individual=True)
        ps, pi = count_params(ms), count_params(mi)
        res[name] = {
            "shared": ps, "shared_expect": expect_shared[name], "shared_ok": ps == expect_shared[name],
            "individual": pi, "individual_expect": expect_indiv[name], "individual_ok": pi == expect_indiv[name],
        }
    return res


# --- 4) 过拟合自检（合成正弦序列）---
def make_synthetic(n_samples=256):
    """生成一批含趋势+多周期的合成序列，长度 seq_len+pred_len，切成输入/目标。"""
    L = SEQ_LEN + PRED_LEN
    X = np.zeros((n_samples, L, C), dtype=np.float32)
    tt = np.arange(L)
    for i in range(n_samples):
        for c in range(C):
            period = 12 + 4 * c
            phase = np.random.uniform(0, 2 * np.pi)
            trend = 0.01 * (c + 1) * tt                       # 线性趋势
            season = np.sin(2 * np.pi * tt / period + phase)  # 周期波动
            noise = 0.05 * np.random.randn(L)
            X[i, :, c] = trend + season + noise
    x = torch.from_numpy(X[:, :SEQ_LEN, :])
    y = torch.from_numpy(X[:, SEQ_LEN:, :])
    return x, y


def overfit_test(steps=300, lr=0.01):
    x, y = make_synthetic()
    res = {}
    for name in ["DLinear", "Linear", "NLinear"]:
        torch.manual_seed(0)
        m = build_model(name, SEQ_LEN, PRED_LEN, C, individual=False)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        lossf = nn.MSELoss()
        with torch.no_grad():
            init_loss = float(lossf(m(x), y))
        for _ in range(steps):
            opt.zero_grad()
            loss = lossf(m(x), y)
            loss.backward()
            opt.step()
        final_loss = float(loss.detach())
        res[name] = {
            "init_loss": round(init_loss, 5),
            "final_loss": round(final_loss, 5),
            "drop_ratio": round(final_loss / init_loss, 5),
            # loss 至少降到初始的一半以下才算训练链路正常
            "ok": final_loss < 0.5 * init_loss,
        }
    return res


def main():
    out = {
        "config": {"seq_len": SEQ_LEN, "pred_len": PRED_LEN, "channels": C, "batch": B},
        "forward_shapes": check_forward_shapes(),
        "decomposition": check_decomposition(),
        "param_counts": check_param_counts(),
        "overfit": overfit_test(),
    }

    # 汇总通过情况
    all_ok = True
    all_ok &= all(v["ok"] for v in out["forward_shapes"].values())
    all_ok &= out["decomposition"]["ok"]
    all_ok &= all(v["shared_ok"] and v["individual_ok"] for v in out["param_counts"].values())
    all_ok &= all(v["ok"] for v in out["overfit"].values())
    out["ALL_PASS"] = bool(all_ok)

    os.makedirs(RESULT_DIR, exist_ok=True)
    path = os.path.join(RESULT_DIR, "phase1_model_check.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 控制台简要打印
    print("=== 阶段 1 模型自检 ===")
    print("前向形状：", {k: v["ok"] for k, v in out["forward_shapes"].items()})
    print("分解重构：", out["decomposition"]["ok"],
          "| 最大重构误差 =", out["decomposition"]["recon_max_err"])
    print("参数量：")
    for k, v in out["param_counts"].items():
        print(f"  {k:8s} shared={v['shared']} (ok={v['shared_ok']})  "
              f"individual={v['individual']} (ok={v['individual_ok']})")
    print("过拟合自检（loss 初值->终值，降比）：")
    for k, v in out["overfit"].items():
        print(f"  {k:8s} {v['init_loss']:.4f} -> {v['final_loss']:.4f}  "
              f"(×{v['drop_ratio']:.4f}, ok={v['ok']})")
    print(f"\n全部通过：{out['ALL_PASS']}  结果已写入 {path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
