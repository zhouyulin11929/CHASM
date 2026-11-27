# -*- coding: utf-8 -*-
"""6_integration_llm 共享评估的数据集配置：路径映射、LLM 方法顺序与输出目录推导。

布局：
    <repo>/eval/                     共享脚本（本目录）
    <repo>/<dataset>/run/            run_CHASM.py / run.sh
    <repo>/<dataset>/<method>/<method>/   z.csv（整合 latent，+ log_<method>.log）
    <repo>/<dataset>/summary/        评估输出
        umap/    umap.csv、umap_{method}.png
        scores/  scores.csv + 基准图 scores.pdf/eps/png
"""
import os
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent      # .../6_integration_llm/eval
REPO_DIR = EVAL_DIR
PROJECT_ROOT = Path(__file__).resolve().parents[4]

DATA_PATHS = {
    "PBMC": str(PROJECT_ROOT / "data/PBMC/data_hvg.h5mu"),
    "PBMC2": str(PROJECT_ROOT / "data/PBMC2/data_hvg.h5mu"),
    "BMMC": str(PROJECT_ROOT / "data/BMMC/data_hvg.h5mu"),
    "HSPC": str(PROJECT_ROOT / "data/HSPC/data_hvg.h5mu"),
}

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

# 各方法在 res/ 下的整合（latent）产出文件
METHOD_FILES = {
    method: "{dataset}/" + method + "/z.csv" for method in METHODS
}


def require_dataset(dataset):
    if dataset not in DATA_PATHS:
        raise ValueError(
            f"未知数据集 {dataset!r}，可选：{list(DATA_PATHS)}"
        )
    return dataset


def data_path(dataset):
    require_dataset(dataset)
    return DATA_PATHS[dataset]


def method_available(dataset, method):
    """判断某方法在 res/ 下是否已有整合（latent）产出文件。"""
    rel = METHOD_FILES[method].format(dataset=dataset)
    return (REPO_DIR / rel).exists()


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


def merge_csv(dataset):
    """细标签 -> 大类 映射文件；仅存在于对应数据集目录内（BMMC），其余返回 None。"""
    p = dataset_dir(dataset) / "summary" / "merge.csv"
    return p if p.exists() else None
