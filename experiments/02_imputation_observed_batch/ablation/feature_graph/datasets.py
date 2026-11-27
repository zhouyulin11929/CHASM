# -*- coding: utf-8 -*-
"""3_imputation_llm 共享评估的数据集配置：路径映射、敲除批次、方法顺序与输出目录推导。

布局：
    <repo>/eval/                     共享脚本（本目录）
    <repo>/<dataset>/run/            run_CHASM.py / run.sh
    <repo>/<dataset>/<method>/<method>/   pred_CHASM.csv（+ log_<method>.log）
    <repo>/<dataset>/summary/        评估输出
        imputation_evaluation_summary.csv
        imputation_evaluation_full.pkl
        imputation_boxplots.png
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent      # .../3_imputation_llm/eval
REPO_DIR = EVAL_DIR.parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]                      # .../3_imputation_llm

DATA_PATHS = {
    "BMMC": str(PROJECT_ROOT / "data/BMMC/data_hvg.h5mu"),
    "HSPC": str(PROJECT_ROOT / "data/HSPC/data_hvg.h5mu"),
    "PBMC": str(PROJECT_ROOT / "data/PBMC/data_hvg.h5mu"),
}

# 各数据集被敲除（遮蔽后插补）的蛋白批次
BATCH_MASKS = {
    "BMMC": "s1d1_cite",
    "HSPC": "donor_13176_cite",
    "PBMC": "batch_1",
}

TARGET_MOD = "protein"
PRED_FILENAME = "pred_CHASM.csv"

# 方法顺序（即输出/绘图顺序）
MODELS = [
    "DeepSeek-V4-Flash-0731",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    "GLM-5.2-NVFP4",
]
THRESHOLDS = [0.5, 0.7, 0.9]

METHODS = ["no_llm", "sapbert"]
for _m in MODELS:
    for _t in THRESHOLDS:
        METHODS.append(f"ask_llm-{_m}-t{_t}")


def data_path(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}")
    return DATA_PATHS[dataset]


def batch_mask(dataset):
    if dataset not in BATCH_MASKS:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{list(BATCH_MASKS)}")
    return BATCH_MASKS[dataset]


def dataset_dir(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}")
    return REPO_DIR / dataset


def res_dir(dataset):
    return dataset_dir(dataset)


def results_dir(dataset, sub=None):
    base = dataset_dir(dataset) / "summary"
    return base / sub if sub else base


def pred_path(dataset, method):
    return dataset_dir(dataset) / method / PRED_FILENAME


def parse_method(method):
    """把 method 名解析为 {kind, model, threshold} 元数据。"""
    if method == "no_llm":
        return {"kind": "no_llm", "model": None, "threshold": None}
    if method == "sapbert":
        return {"kind": "sapbert", "model": None, "threshold": None}
    if method.startswith("ask_llm-"):
        rest = method[len("ask_llm-"):]
        model, th = rest.rsplit("-t", 1)
        return {"kind": "ask_llm", "model": model, "threshold": float(th)}
    raise ValueError(f"无法解析 method {method!r}")
