# -*- coding: utf-8 -*-
"""6_random_effect_modelling_imputation_1_batch 共享评估的数据集配置：
路径映射、敲除批次、三种批次效应建模顺序与输出目录推导。

布局：
    <repo>/eval/                     共享脚本（本目录）
    <repo>/<dataset>/run/            run_CHASM.py / run.sh
    <repo>/<dataset>/<method>/<re>/       pred_CHASM.csv（+ log_<re>.log）
    <repo>/<dataset>/summary/        评估输出
        imputation_evaluation_summary.csv
        imputation_evaluation_full.pkl
        imputation_boxplots.png

method = random_effect：graph-smoothed / unconstrained / no。
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[4]      # .../6_random_effect_modelling_imputation_1_batch/eval
REPO_DIR = EVAL_DIR                      # .../6_random_effect_modelling_imputation_1_batch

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

# 方法顺序（即输出/绘图顺序）：三种批次效应建模
METHODS = ["graph-smoothed", "unconstrained", "no"]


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
    """把 method（random_effect）名解析为 {kind, model, threshold} 元数据。"""
    if method not in METHODS:
        raise ValueError(f"未知 random_effect {method!r}，可选：{METHODS}")
    return {"kind": method, "model": None, "threshold": None}
