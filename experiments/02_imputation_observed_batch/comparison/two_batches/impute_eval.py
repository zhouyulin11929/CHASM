# -*- coding: utf-8 -*-
"""3_imputation_2_batch base 插补效果评估（共享脚本）。

比较 <method>/pred_<method>.csv 与 data_hvg.h5mu 中被敲除（两个批次）的蛋白真值。
评估分两层：

* 合并评估（merged）：把被敲除的细胞当作一个整体评估；
* 单批次评估（per-batch）：按每个被敲除批次的细胞分别评估。

指标与聚合方式同 2_imputation_1_batch/eval/impute_eval.py：
    RMSE / MAE / feature-level Pearson / cell-level Pearson

约定
----
- pred 行 = 被敲除批次中被遮蔽的蛋白细胞，列 = 该蛋白特征；
  蛋白为 count 模态，impute_modality 输出期望 count（fw * library），
  真值 = data_hvg 中相同细胞/特征的原始 count。
- 组名：merged = "ALL"；其余为 pred 细胞在蛋白 adata 中的 batch 标签。
- 该方法（如 HSPC 的 Palette）结果文件缺失时自动跳过。

输出（<dataset>/summary/）
    imputation_evaluation_summary.csv      逐 (method, group) 汇总指标
    imputation_evaluation_full.pkl         完整逐组/逐方法结果
    imputation_boxplots_<group>.png        feature/cell Pearson 箱线图（每组的合并与单批次分开）
    imputation_boxplots_all.png            合并（ALL）箱线图

用法: conda activate CHASM && python impute_eval.py --dataset PBMC
"""
import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experiments" / "common"))

import numpy as np
import pandas as pd
import muon as mu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imputation_eval import (evaluate_pair, align_true as _align_true,
                            plot_boxplots, cell_batches)
from functools import partial
align_true = partial(_align_true, feature_alignment="position")

from datasets import (DATA_PATHS, data_path, results_dir, METHODS,
                      pred_path)

ALL_GROUP = "ALL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help=f"{' / '.join(DATA_PATHS)}")
    args = ap.parse_args()
    dataset = args.dataset

    out_dir = results_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    mdata = mu.read_h5mu(data_path(dataset))
    mod = "protein"

    # 记录最近一次的 groups，供箱线图循环使用
    groups_by_method = {}

    results = []
    for method in METHODS:
        path = pred_path(dataset, method)
        if not path.exists():
            print(f"[skip] {path} 不存在")
            continue
        pred_df = pd.read_csv(path, index_col=0).astype(np.float32)
        cells = pred_df.index.tolist()
        features = pred_df.columns.tolist()

        Y_true, mask, keep_f = align_true(mdata, mod, cells, features)
        Y_pred = pred_df.loc[:, keep_f].values.astype(float)

        if Y_true.shape != Y_pred.shape:
            raise ValueError(f"{method}: 对齐后形状不一致 "
                             f"{Y_true.shape} vs {Y_pred.shape}")

        Y_true = Y_true[mask]
        Y_pred = Y_pred[mask]
        cells_aligned = [c for i, c in enumerate(cells) if mask[i]]

        # 组划分：合并 + 按批次
        labels = cell_batches(mdata, mod, cells_aligned)
        batches = sorted(set(labels) - {"<unknown>"}) or ["<unknown>"]
        groups = [ALL_GROUP] + batches

        for g in groups:
            if g == ALL_GROUP:
                sel = np.ones(len(cells_aligned), dtype=bool)
            else:
                sel = labels == g
            if sel.sum() == 0:
                continue
            res = evaluate_pair(Y_true[sel], Y_pred[sel],
                                name=f"{method} [{g}]")
            res["method"] = method
            res["group"] = g
            results.append(res)

        groups_by_method[method] = groups

    # ---- summary CSV（含 group 列） ----
    summary_rows = [["method", "group", "n_cells", "n_features", "rmse", "mae",
                     "mean_feature_pearson", "mean_cell_pearson"]]
    for r in results:
        summary_rows.append([
            r["method"], r["group"], r["n_cells"], r["n_features"],
            f"{r['rmse']:.6f}", f"{r['mae']:.6f}",
            f"{r['mean_feature_pearson']:.6f}", f"{r['mean_cell_pearson']:.6f}",
        ])
    out_csv = out_dir / "imputation_evaluation_summary.csv"
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(summary_rows)
    print("\nSummary saved to:", out_csv)

    # ---- 完整结果 pkl ----
    out_pkl = out_dir / "imputation_evaluation_full.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)
    print("Full summary saved to:", out_pkl)

    # ---- 箱线图（每组一张；合并=ALL） ----
    order = [m for m in METHODS if any(r["method"] == m for r in results)]
    all_groups = [g for _, gs in groups_by_method.items() for g in gs]
    all_groups = list(dict.fromkeys(all_groups))
    for g in all_groups:
        gres = [r for r in results if r["group"] == g]
        gname = ALL_GROUP if g == ALL_GROUP else g
        out_png = out_dir / f"imputation_boxplots_{gname}.png"
        plot_boxplots(gres, out_png, order, dataset, g)


if __name__ == "__main__":
    main()
