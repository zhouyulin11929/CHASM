# -*- coding: utf-8 -*-
"""2_imputation 共享插补评估的数据集配置：路径映射、敲除批次、方法顺序与输出目录推导。

所有共享 eval 脚本通过 --dataset <name> 指定数据集，其余路径（data_hvg、res/、
summary/ 各子目录）均由本模块根据 REPO 布局统一推导。
（结构与 3_imputation_llm/eval/datasets.py 一致，仅将 "<method>/pred_CHASM.csv"
布局换成扁平的 "<method>/pred_<method>.csv"，METHODS 换成 base 插补方法，无 ask_llm/阈值。）

布局：
    <repo>/eval/                     共享脚本（本目录）
    <repo>/<dataset>/run/            ACE/MIDAS/Palette/scVAEIT/StabMap/.ipynb + run_CHASM.py
    <repo>/<dataset>/<method>/            pred_<method>.csv（+ true.csv，参考用）
    <repo>/<dataset>/summary/        评估输出
        imputation_evaluation_summary.csv
        imputation_evaluation_full.pkl
        imputation_boxplots.png
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_DIR = EVAL_DIR  # comparison/<batch-scenario>/<dataset>/
PROJECT_ROOT = Path(__file__).resolve().parents[4]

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
PRED_TEMPLATE = "pred_{method}.csv"

# 插补方法（顺序即输出/绘图顺序）。评估时只评估结果文件实际存在的方法
# （HSPC 无 Palette）。
METHODS = ["CHASM", "ACE", "MIDAS", "Palette", "scVAEIT", "StabMap"]


def require_dataset(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}")
    return dataset


def data_path(dataset):
    require_dataset(dataset)
    return DATA_PATHS[dataset]


def batch_mask(dataset):
    require_dataset(dataset)
    return BATCH_MASKS[dataset]


def dataset_dir(dataset):
    return REPO_DIR / require_dataset(dataset)


def res_dir(dataset):
    return dataset_dir(dataset)


def results_dir(dataset, sub=None):
    base = dataset_dir(dataset) / "summary"
    return base / sub if sub else base


def pred_path(dataset, method):
    """<method>/pred_<method>.csv（扁平布局）。"""
    return dataset_dir(dataset) / method / PRED_TEMPLATE.format(method=method)


def method_available(dataset, method):
    return pred_path(dataset, method).exists()
