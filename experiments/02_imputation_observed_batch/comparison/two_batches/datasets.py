# -*- coding: utf-8 -*-
"""3_imputation_2_batch 共享插补评估的数据集配置：路径映射、敲除批次、方法顺序与输出目录推导。

与 2_imputation_1_batch/eval/datasets.py 同构，区别是一次敲除并插补**两个**蛋白批次：
每个数据集配置 BATCH_MASKS（list[str]），pred_<method>.csv 行 = 两个被敲除批次中被遮蔽的
蛋白细胞（concat）。评估按细胞名对齐真值，与批次数无关。

布局：
    <repo>/eval/                     共享脚本（本目录）
    <repo>/<dataset>/run/            ACE/MIDAS/Palette/scVAEIT/StabMap/.ipynb + run_CHASM.py
    <repo>/<dataset>/<method>/            pred_<method>.csv（+ true.csv，参考用）
    <repo>/<dataset>/summary/        评估输出
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
REPO_DIR = EVAL_DIR  # comparison/<batch-scenario>/<dataset>/
PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATHS = {
    "PBMC": str(PROJECT_ROOT / "data/PBMC/data_hvg.h5mu"),
    "BMMC": str(PROJECT_ROOT / "data/BMMC/data_hvg.h5mu"),
    "HSPC": str(PROJECT_ROOT / "data/HSPC/data_hvg.h5mu"),
}

# 各数据集被敲除（遮蔽后插补）的蛋白批次（2-batch）
# PBMC：batch_1=RNA+protein, batch_3=ATAC+protein（有 ATAC+蛋白 配对批次）
# BMMC / HSPC：蛋白都来自 CITE 批次（RNA+protein），无 ATAC+protein 配对，
#   故敲除两个 CITE 批次，保留蛋白细胞最多的一个作训练参考
BATCH_MASKS = {
    "PBMC": ["batch_1", "batch_3"],
    "BMMC": ["s1d1_cite", "s1d2_cite"],
    "HSPC": ["donor_13176_cite", "donor_31800_cite"],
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
