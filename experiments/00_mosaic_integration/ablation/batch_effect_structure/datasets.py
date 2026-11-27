# -*- coding: utf-8 -*-
"""共享 eval 的数据集配置：路径映射、random_effect 顺序与输出目录推导。

所有共享 eval 脚本通过 --dataset <name> 指定数据集，其余路径（data_hvg、
方法目录、summary/ 各子目录、merge.csv）均由本模块根据 REPO 布局统一推导，
避免各数据集脚本因绝对路径重复而漂移。

布局：
    <repo>/eval/                   共享脚本（本目录）
    <repo>/<dataset>/merge.csv     可选：细标签 -> 大类 映射（仅 BMMC）；存在即跑 merged 评估
    <repo>/<dataset>/<method>/          模型产出（z.csv / recon_{mod}.csv / bias_csv/）
    <repo>/<dataset>/summary/      评估输出
        umap/                      umap.csv、umap_{random_effect}.png
        scores/                    scores.csv（+ scores_merged.csv，有 merge.csv 时）
                                   + 基准图 scores.png/pdf/eps（+ scores_merged.*）
        recon/                     recon_evaluation_summary.csv / full.pkl / boxplots
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent          # .../4_random_effect_modelling/eval
REPO_DIR = EVAL_DIR
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# 数据集 -> data_hvg.h5mu（服务器路径，~ 在脚本运行时展开）
DATA_PATHS = {
    "PBMC": str(PROJECT_ROOT / "data/PBMC/data_hvg.h5mu"),
    "PBMC2": str(PROJECT_ROOT / "data/PBMC2/data_hvg.h5mu"),
    "HSPC": str(PROJECT_ROOT / "data/HSPC/data_hvg.h5mu"),
    "BMMC": str(PROJECT_ROOT / "data/BMMC/data_hvg.h5mu"),
}

# random_effect 设置（顺序即输出/绘图顺序）
GROUPS = ["graph-smoothed", "unconstrained", "no"]


def require_dataset(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(
            f"未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}"
        )
    return dataset


def data_path(dataset):
    require_dataset(dataset)
    return DATA_PATHS[dataset]


def dataset_dir(dataset):
    return REPO_DIR / require_dataset(dataset)


def res_dir(dataset):
    return dataset_dir(dataset)


def results_dir(dataset, sub=None):
    base = dataset_dir(dataset) / "summary"
    return base / sub if sub else base


def umap_dir(dataset):
    return results_dir(dataset)


def scores_dir(dataset):
    return results_dir(dataset)


def recon_dir(dataset):
    return results_dir(dataset, "recon")


def merge_csv(dataset):
    """细标签 -> 大类 映射文件；仅存在于对应数据集目录内（BMMC），其余返回 None。"""
    p = dataset_dir(dataset) / "summary" / "merge.csv"
    return p if p.exists() else None
