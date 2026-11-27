#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-cell normalized prediction metrics for 02_imputation_observed_batch.

各方法输出的数值量纲不同（CHASM/ACE 等为期望 count，MIDAS 为概率），
因此先在**每个细胞内部**做总量归一化（relative abundance，行和 = 1），
再计算与量纲无关的预测指标：

    cell Pearson     每个细胞内跨蛋白的 Pearson，按细胞取均值
    protein Pearson  每个蛋白跨细胞的 Pearson，按蛋白取均值
    RMSE / MAE       归一化（相对丰度）空间的误差

真值与预测各自独立按行（细胞）归一化。评估细胞/特征与
`<scenario>/<dataset>/<method>/pred_<method>.csv` 及 data_hvg.h5mu 的
protein 模态对齐（position 对齐，与 impute_eval.py 一致）。

输出（comparison/summary/）
    cell_normalized_metrics.csv          主表：scenario, dataset, method, 指标
    cell_normalized_metrics_by_batch.csv  two_batches 的按批次拆分
    per_cell/<scenario>_<dataset>_cell_pearson.csv     逐细胞 Pearson
    per_protein/<scenario>_<dataset>_protein_pearson.csv 逐蛋白 Pearson
    scale_diagnostics.csv                归一化前各方法行和量级（说明为何归一化）
    README.md                            指标定义与说明

用法: conda activate CHASM && python compute_cell_normalized_metrics.py
"""
import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import muon as mu

HERE = Path(__file__).resolve().parent          # comparison/summary
COMPARISON = HERE.parent                        # comparison
ROOT = next(p for p in HERE.parents
            if (p / "data").is_dir() and (p / "experiments").is_dir())
sys.path.insert(0, str(ROOT / "experiments" / "common"))
from imputation_eval import align_true as _align_true, cell_batches  # noqa: E402

align_true = partial(_align_true, feature_alignment="position")

SCENARIOS = ["single_batch", "two_batches"]
DATASETS = ["BMMC", "HSPC", "PBMC"]
METHODS = ["CHASM", "ACE", "MIDAS", "Palette", "scVAEIT", "StabMap"]
MOD = "protein"
EPS = 1e-12


def data_path(dataset):
    return ROOT / "data" / dataset / "data_hvg.h5mu"


def pred_path(scenario, dataset, method):
    return COMPARISON / scenario / dataset / method / f"pred_{method}.csv"


def _pearson(A, B, axis):
    """Row-wise (axis=1) or column-wise (axis=0) Pearson, NaN if undefined."""
    A = A - A.mean(axis=axis, keepdims=True)
    B = B - B.mean(axis=axis, keepdims=True)
    num = (A * B).sum(axis=axis)
    den = np.sqrt((A * A).sum(axis=axis) * (B * B).sum(axis=axis))
    out = np.full(den.shape, np.nan, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def row_normalize(X):
    """Per-cell normalization to relative abundance (row sums = 1)."""
    sums = X.sum(axis=1, keepdims=True)
    return X / np.maximum(sums, EPS), sums.ravel()


def metrics(Tn, Pn):
    cell = _pearson(Tn, Pn, axis=1)
    protein = _pearson(Tn, Pn, axis=0)
    err = Pn - Tn
    return {
        "cell_pearson": float(np.nanmean(cell)) if np.isfinite(cell).any() else np.nan,
        "protein_pearson": float(np.nanmean(protein)) if np.isfinite(protein).any() else np.nan,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "cell": cell,
        "protein": protein,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    args = ap.parse_args()

    (HERE / "per_cell").mkdir(exist_ok=True)
    (HERE / "per_protein").mkdir(exist_ok=True)

    md = {d: mu.read_h5mu(data_path(d)) for d in args.datasets}
    adata = {d: md[d].mod[MOD] for d in args.datasets}
    var_names = {d: list(adata[d].var_names) for d in args.datasets}

    main_rows, batch_rows, scale_rows = [], [], []

    for scenario in args.scenarios:
        for dataset in args.datasets:
            feat = var_names[dataset]
            for method in METHODS:
                path = pred_path(scenario, dataset, method)
                if not path.exists():
                    print(f"[skip] {path} does not exist")
                    continue

                pred_df = pd.read_csv(path, index_col=0).astype(np.float64)
                cells = pred_df.index.tolist()
                features = pred_df.columns.tolist()
                if len(features) != len(feat):
                    raise ValueError(
                        f"{scenario}/{dataset}/{method}: pred has {len(features)} "
                        f"features, h5mu has {len(feat)}")

                Y_true, present, keep_f = align_true(md[dataset], MOD, cells, features)
                Y_pred = pred_df.loc[:, keep_f].values.astype(np.float64)
                Y_true = Y_true[present]
                Y_pred = Y_pred[present]
                kept_cells = [c for c, ok in zip(cells, present) if ok]

                if not np.isfinite(Y_pred).all():
                    raise ValueError(f"{scenario}/{dataset}/{method}: non-finite predictions")

                # ---- per-cell normalization (truth and prediction independently) ----
                Tn, tsum = row_normalize(Y_true)
                Pn, psum = row_normalize(Y_pred)

                valid = (tsum > 0) & (psum > 0)
                n_excl = int((~valid).sum())
                if n_excl:
                    print(f"[{scenario}/{dataset}/{method}] excluding {n_excl} "
                          f"cells with zero total counts")
                Tn, Pn = Tn[valid], Pn[valid]
                cells_v = [c for c, ok in zip(kept_cells, valid) if ok]

                res = metrics(Tn, Pn)
                scale_rows.append({
                    "scenario": scenario, "dataset": dataset, "method": method,
                    "n_cells": len(cells_v), "n_features": Tn.shape[1],
                    "truth_rowsum_median": float(np.median(tsum[valid])),
                    "pred_rowsum_median": float(np.median(psum[valid])),
                })
                main_rows.append({
                    "scenario": scenario, "dataset": dataset, "method": method,
                    "n_cells": len(cells_v), "n_features": Tn.shape[1],
                    "cell_pearson": res["cell_pearson"],
                    "protein_pearson": res["protein_pearson"],
                    "rmse": res["rmse"], "mae": res["mae"],
                    "n_excluded": n_excl,
                })

                # ---- per-cell / per-protein Pearson values ----
                cell_frame = pd.DataFrame({"batch": cell_batches(md[dataset], MOD, cells_v),
                                           "cell_pearson": res["cell"]}, index=cells_v)
                cell_frame.index.name = "cell"
                cell_frame.to_csv(HERE / "per_cell" /
                                  f"{scenario}_{dataset}_{method}_cell_pearson.csv")
                prot_frame = pd.DataFrame({"protein": feat[:Tn.shape[1]],
                                           "protein_pearson": res["protein"]})
                prot_frame.to_csv(HERE / "per_protein" /
                                  f"{scenario}_{dataset}_{method}_protein_pearson.csv",
                                  index=False)

                # ---- by-batch breakdown (two_batches only; single_batch is one batch) ----
                if scenario == "two_batches":
                    labels = cell_frame["batch"].values
                    for group in ["ALL"] + sorted(set(labels)):
                        sel = np.ones(len(labels), bool) if group == "ALL" else labels == group
                        if not sel.any():
                            continue
                        g = metrics(Tn[sel], Pn[sel])
                        batch_rows.append({
                            "scenario": scenario, "dataset": dataset, "group": group,
                            "method": method, "n_cells": int(sel.sum()),
                            "cell_pearson": g["cell_pearson"],
                            "protein_pearson": g["protein_pearson"],
                            "rmse": g["rmse"], "mae": g["mae"],
                        })

                print(f"{scenario:12s} {dataset:5s} {method:8s} n={len(cells_v):6d} "
                      f"cellR={res['cell_pearson']:.4f} protR={res['protein_pearson']:.4f} "
                      f"rmse={res['rmse']:.4f} mae={res['mae']:.4f}")

    cols = ["scenario", "dataset", "method", "n_cells", "n_features",
            "cell_pearson", "protein_pearson", "rmse", "mae", "n_excluded"]
    main_df = pd.DataFrame(main_rows)[cols]
    main_df.to_csv(HERE / "cell_normalized_metrics.csv", index=False,
                   float_format="%.6f")
    pd.DataFrame(batch_rows).to_csv(HERE / "cell_normalized_metrics_by_batch.csv",
                                    index=False, float_format="%.6f")
    pd.DataFrame(scale_rows).to_csv(HERE / "scale_diagnostics.csv", index=False,
                                    float_format="%.3f")
    print("\nSaved:", HERE / "cell_normalized_metrics.csv")


if __name__ == "__main__":
    main()
