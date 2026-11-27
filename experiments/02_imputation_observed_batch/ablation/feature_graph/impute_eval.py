# -*- coding: utf-8 -*-
"""LLM 对插补影响评估（共享脚本）。

比较 <method>/pred_CHASM.csv 与 data_hvg.h5mu 中被敲除批次的蛋白真值，
指标与聚合方式同 4_random_effect_modelling/eval/eval_recon.py：
    RMSE / MAE / feature-level Pearson / cell-level Pearson

约定
----
- pred 行 = 被敲除批次中被遮蔽的蛋白细胞，列 = 该蛋白特征；
  蛋白为 count 模态，impute_modality 输出期望 count（fw * library），
  真值 = data_hvg 中相同细胞/特征的原始 count。

输出（<dataset>/summary/）
    imputation_evaluation_summary.csv   逐 (method) 汇总指标
    imputation_evaluation_full.pkl      完整逐特征/逐细胞相关数组
    imputation_boxplots.png             feature/cell Pearson 箱线图

用法: conda activate CHASM && python impute_eval.py --dataset BMMC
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
                            plot_boxplots)
align_true = _align_true

from datasets import (DATA_PATHS, data_path, res_dir, results_dir, METHODS,
                      pred_path, parse_method)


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

        res = evaluate_pair(Y_true[mask], Y_pred[mask], name=method)
        meta = parse_method(method)
        res.update(meta)
        res["method"] = method
        results.append(res)

    # ---- summary CSV ----
    summary_rows = [["method", "kind", "model", "threshold", "n_cells",
                     "n_features", "rmse", "mae",
                     "mean_feature_pearson", "mean_cell_pearson"]]
    for r in results:
        summary_rows.append([
            r["method"], r["kind"],
            r["model"] if r["model"] else "",
            f"{r['threshold']}" if r["threshold"] is not None else "",
            r["n_cells"], r["n_features"],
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

    # ---- 箱线图 ----
    order = [m for m in METHODS if any(r["method"] == m for r in results)]
    plot_boxplots(results, out_dir / "imputation_boxplots.png", order, dataset)


if __name__ == "__main__":
    main()
