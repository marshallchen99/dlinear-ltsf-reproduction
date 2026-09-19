"""
download_data.py
================
下载本项目所需的 4 个公开基准数据集到 ./data/ 目录：
    ETTh1 (强周期, 小时级)        ETTm1 (强周期, 15 分钟级)
    Weather (强周期, 10 分钟级)   Exchange-Rate (弱周期, 日级)

数据来源
--------
统一取自 HuggingFace 数据集 **pkr7098/time-series-forecasting-datasets**——它完整镜像了
Autoformer / Informer 论文使用的、社区通用的预处理基准（与官方 Google Drive 内容一致），
下载稳定、无需翻墙、无配额限制。

下载后会做形状校验，期望与论文一致：
    ETTh1 (17420, 8)  ETTm1 (69680, 8)  weather (52696, 22)  exchange_rate (7588, 9)

官方等价来源（如需自行核对）：
    Google Drive 文件夹 https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy

用法
----
    python scripts/download_data.py --root ./data
"""

import argparse
import io
import os
import sys
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}
REPO = "pkr7098/time-series-forecasting-datasets"

# 本地文件名 -> 远端仓库内路径（pkr7098 仓库所有 csv 均位于根目录）
FILES = {
    "ETTh1.csv": "ETTh1.csv",
    "ETTm1.csv": "ETTm1.csv",
    "weather.csv": "weather.csv",
    "exchange_rate.csv": "exchange_rate.csv",
}

# 期望 (行数, 列数)，用于下载后完整性校验（与论文协议一致）
EXPECTED_SHAPE = {
    "ETTh1.csv": (17420, 8),
    "ETTm1.csv": (69680, 8),
    "weather.csv": (52696, 22),
    "exchange_rate.csv": (7588, 9),
}


def _get(url, timeout=240):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _hf_url(remote_path):
    return f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(remote_path)}"


def download(name, remote_path, dst):
    print(f"[HF] 下载 {name}  (<- {REPO}/{remote_path}) ...")
    data = _get(_hf_url(remote_path))
    with open(dst, "wb") as f:
        f.write(data)
    print(f"     -> {dst} ({len(data)} bytes)")


def validate(name, path):
    if not os.path.exists(path):
        return False, (0, 0)
    import pandas as pd
    df = pd.read_csv(path)
    return df.shape == EXPECTED_SHAPE[name], df.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data", help="数据保存目录")
    ap.add_argument("--force", action="store_true", help="已存在也重新下载")
    args = ap.parse_args()
    os.makedirs(args.root, exist_ok=True)

    for name, remote in FILES.items():
        dst = os.path.join(args.root, name)
        if os.path.exists(dst) and not args.force:
            print(f"[skip] {name} 已存在")
            continue
        try:
            download(name, remote, dst)
        except Exception as e:
            print(f"[ERROR] {name} 下载失败：{e}")

    print("\n=== 数据校验（与论文协议形状对照） ===")
    all_ok = True
    for name in FILES:
        ok, shape = validate(name, os.path.join(args.root, name))
        exp = EXPECTED_SHAPE[name]
        print(f"  [{'OK ' if ok else 'BAD'}] {name:18s} shape={str(shape):14s} (期望 {exp})")
        all_ok = all_ok and ok

    if not all_ok:
        print("\n部分文件缺失或形状不符，请检查网络后重跑（可加 --force）。")
        sys.exit(1)
    print("\n全部数据就绪 ✅")


if __name__ == "__main__":
    main()
