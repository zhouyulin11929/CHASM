# -*- coding: utf-8 -*-
"""重建效果评估（共享脚本）。

比较 res/{random_effect}/recon_{mod}.csv 与原始数据 data_hvg.h5mu 的真值，
仅原始 count 空间，指标与聚合方式同 imp_eval_old/evaluate_all.py：
    RMSE / MAE / feature-level Pearson / cell-level Pearson。

关键约定
--------
- recon 行 = 全部细胞（含缺失该模态的细胞，值为 0），列 = 该模态选中特征；
  mean_exp = fw * library（count 模态），即预测期望 count。
- 真值 = data_hvg 中相同细胞/特征对齐后的原始 count；
  只有"观测到该模态"的细胞参与计算，缺失模态细胞的 0 值不参与。

输出（<dataset>/summary/recon/）
    recon_evaluation_summary.csv   逐 (random_effect, modality) 汇总指标
    recon_evaluation_full.pkl      完整逐特征/逐细胞相关数组
    recon_boxplots.png             feature/cell Pearson 箱线图

用法: conda activate CHASM && python eval_recon.py --dataset PBMC
"""
import argparse
import csv
import os
import pickle
import sys
from glob import glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import muon as mu
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import data_path, res_dir, recon_dir, GROUPS


def evaluate_pair(Y_true, Y_pred, name):
    """同 imp_eval_old.evaluate_matrix：原始 count 空间。"""
    Y_true = np.asarray(Y_true, dtype=float)
    Y_pred = np.asarray(Y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(Y_true, Y_pred)))
    mae = float(mean_absolute_error(Y_true, Y_pred))

    feature_corr = []
    for j in range(Y_true.shape[1]):
        if np.std(Y_true[:, j]) > 0 and np.std(Y_pred[:, j]) > 0:
            feature_corr.append(pearsonr(Y_true[:, j], Y_pred[:, j])[0])
        else:
            feature_corr.append(np.nan)

    cell_corr = []
    for i in range(Y_true.shape[0]):
        if np.std(Y_true[i, :]) > 0 and np.std(Y_pred[i, :]) > 0:
            cell_corr.append(pearsonr(Y_true[i, :], Y_pred[i, :])[0])
        else:
            cell_corr.append(np.nan)

    print(name)
    print("  n_cells:", Y_true.shape[0], " n_features:", Y_true.shape[1])
    print("  RMSE:", rmse, " MAE:", mae)
    print("  mean_feature_pearson:", np.nanmean(feature_corr))
    print("  mean_cell_pearson:", np.nanmean(cell_corr))

    return {
        "name": name,
        "random_effect": name.split("/")[0],
        "modality": name.split("/")[1],
        "n_cells": int(Y_true.shape[0]),
        "n_features": int(Y_true.shape[1]),
        "rmse": rmse,
        "mae": mae,
        "mean_feature_pearson": float(np.nanmean(feature_corr)),
        "mean_cell_pearson": float(np.nanmean(cell_corr)),
        "feature_corr": np.asarray(feature_corr, dtype=float),
        "cell_corr": np.asarray(cell_corr, dtype=float),
    }


def align_true(mdata, mod, cells, features):
    """按 recon 的细胞/特征顺序对齐真值。

    返回 (Y_true, mask, keep_feature_mask)；keep_feature_mask 供裁剪 recon 中
    未在 h5mu 里找到的特征（正常情况应全部命中）。
    """
    ad = mdata.mod[mod]
    row_pos = ad.obs_names.get_indexer(cells)
    col_pos = ad.var_names.get_indexer(features)

    present = row_pos >= 0
    if present.sum() == 0:
        raise ValueError(f"modality '{mod}': recon 中没有任何观测到该模态的细胞")

    keep_f = col_pos >= 0
    if not keep_f.all():
        print(f"WARNING: modality '{mod}': "
              f"{(~keep_f).sum()} 个 recon 特征在 h5mu 中不存在，将被跳过")

    col_pos = col_pos[keep_f]
    X = ad.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)

    D = int(keep_f.sum())
    Y_true = np.zeros((len(cells), D), dtype=np.float32)
    Y_true[present, :] = X[np.ix_(row_pos[present], col_pos)]
    return Y_true, present, keep_f


def plot_boxplots(results, out_path, re_order):
    """按模态分面板的 feature/cell Pearson 箱线图（仿 plot_boxplots.py）。"""
    results = [r for r in results if r is not None]
    mods = sorted({r["modality"] for r in results})

    masks = ["feature_corr", "cell_corr"]
    titles = ["Feature-level correlation", "Cell-level correlation"]

    fig, axes = plt.subplots(len(masks), len(mods),
                             figsize=(2.4 * len(mods) + 1, 8), squeeze=False)

    for col, mod in enumerate(mods):
        sub = [r for r in results if r["modality"] == mod
               and r["random_effect"] in re_order]
        sub.sort(key=lambda r: re_order.index(r["random_effect"]))
        names = [r["random_effect"] for r in sub]

        for row, (mask, title) in enumerate(zip(masks, titles)):
            ax = axes[row][col]
            vals = [np.asarray(r[mask], dtype=float) for r in sub]

            ax.boxplot(vals, tick_labels=names, orientation="vertical",
                       patch_artist=True, showfliers=False, widths=0.6)
            for i, v in enumerate(vals):
                ax.text(i + 1, ax.get_ylim()[0], f"{np.nanmean(v):.3f}",
                        ha="center", va="bottom", fontsize=8)
            ax.set_title(f"{mod}\n{title}", fontsize=10)
            ax.set_ylabel("Pearson correlation")
            ax.tick_params(axis="x", rotation=45)

    fig.suptitle("Reconstruction performance across random_effect settings")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("Saved:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PBMC / HSPC / BMMC")
    args = ap.parse_args()

    res_root = res_dir(args.dataset)
    out_dir = recon_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    mdata = mu.read_h5mu(data_path(args.dataset))
    modalities = list(mdata.mod.keys())

    pairs = []  # (random_effect, modality, path)
    for re in GROUPS:
        re_dir = os.path.join(res_root, re)
        for fn in sorted(glob(os.path.join(re_dir, "recon_*.csv"))):
            mod = os.path.basename(fn)[len("recon_"):-len(".csv")]
            pairs.append((re, mod, fn))

    missing = sorted(set(modalities) - {m for _, m, _ in pairs})
    if missing:
        print(f"WARNING: 以下模态没有 recon 文件，跳过: {missing}")

    results = []
    for re, mod, path in pairs:
        recon_df = pd.read_csv(path, index_col=0).astype(np.float32)
        cells = recon_df.index.tolist()
        features = recon_df.columns.tolist()

        Y_true, mask, keep_f = align_true(mdata, mod, cells, features)
        Y_pred = recon_df.loc[:, keep_f].values.astype(float)

        if Y_true.shape != Y_pred.shape:
            raise ValueError(f"{re}/{mod}: 对齐后形状不一致 "
                             f"{Y_true.shape} vs {Y_pred.shape}")

        res = evaluate_pair(Y_true[mask], Y_pred[mask], name=f"{re}/{mod}")
        results.append(res)

    # ---- summary CSV ----
    summary_rows = [["name", "random_effect", "modality", "n_cells",
                     "n_features", "rmse", "mae",
                     "mean_feature_pearson", "mean_cell_pearson"]]
    for res in results:
        summary_rows.append([
            res["name"], res["random_effect"], res["modality"],
            res["n_cells"], res["n_features"],
            f"{res['rmse']:.6f}", f"{res['mae']:.6f}",
            f"{res['mean_feature_pearson']:.6f}", f"{res['mean_cell_pearson']:.6f}",
        ])
    out_csv = out_dir / "recon_evaluation_summary.csv"
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(summary_rows)
    print("\nSummary saved to:", out_csv)

    # ---- 完整结果 pkl ----
    out_pkl = out_dir / "recon_evaluation_full.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)
    print("Full summary saved to:", out_pkl)

    # ---- 箱线图 ----
    re_order = [re for re in GROUPS if any(r["random_effect"] == re for r in results)]
    plot_boxplots(results, out_dir / "recon_boxplots.png", re_order)


if __name__ == "__main__":
    main()
