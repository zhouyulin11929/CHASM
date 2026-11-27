"""Reusable count-space imputation evaluation helpers."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


def evaluate_pair(Y_true, Y_pred, name):
    """Calculate count-space errors and per-feature/per-cell Pearson arrays."""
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
    return {"name": name, "n_cells": int(Y_true.shape[0]),
            "n_features": int(Y_true.shape[1]), "rmse": rmse, "mae": mae,
            "mean_feature_pearson": float(np.nanmean(feature_corr)),
            "mean_cell_pearson": float(np.nanmean(cell_corr)),
            "feature_corr": np.asarray(feature_corr, dtype=float),
            "cell_corr": np.asarray(cell_corr, dtype=float)}


def align_true(mdata, mod, cells, features, feature_alignment="names"):
    """Align the raw modality matrix to prediction cells/features.

    feature_alignment='names' safely selects named features. 'position' preserves
    the legacy prediction format whose columns encode positions rather than names.
    """
    adata = mdata.mod[mod]
    row_pos = adata.obs_names.get_indexer(cells)
    present = row_pos >= 0
    if present.sum() == 0:
        raise ValueError(f"modality '{mod}': 没有观测到该模态的细胞")
    if feature_alignment == "position":
        if len(features) != adata.n_vars:
            print(f"WARNING: modality '{mod}': pred 特征数 {len(features)} != "
                  f"h5mu 特征数 {adata.n_vars}，按位置对齐可能错位")
        col_pos = np.arange(min(len(features), adata.n_vars))
        keep_features = np.ones(len(features), dtype=bool)
    elif feature_alignment == "names":
        col_pos = adata.var_names.get_indexer(features)
        keep_features = col_pos >= 0
        if not keep_features.all():
            print(f"WARNING: modality '{mod}': "
                  f"{(~keep_features).sum()} 个特征在 h5mu 中不存在，将被跳过")
        col_pos = col_pos[keep_features]
    else:
        raise ValueError("feature_alignment must be 'names' or 'position'")
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)
    true = np.zeros((len(cells), int(keep_features.sum())), dtype=np.float32)
    true[present, :] = X[np.ix_(row_pos[present], col_pos)]
    return true, present, keep_features


def cell_batches(mdata, mod, cells):
    """Return batch labels for cells in modality obs order; unknown if absent."""
    adata = mdata.mod[mod]
    pos = adata.obs_names.get_indexer(cells)
    labels = np.full(len(cells), "<unknown>", dtype=object)
    ok = pos >= 0
    labels[ok] = adata.obs["batch"].iloc[pos[ok]].astype(str).values
    return labels


def plot_boxplots(results, out_path, order, dataset, group=None):
    """Plot feature- and cell-level Pearson distributions in method order."""
    results = [r for r in results if r is not None]
    item_key = "method" if group is not None else "name"
    selected = [r for r in results if r[item_key] in order]
    selected.sort(key=lambda r: order.index(r[item_key]))
    names = [r[item_key] for r in selected]
    keys = ["feature_corr", "cell_corr"]
    titles = ["Feature-level Pearson", "Cell-level Pearson"]
    fig, axes = plt.subplots(1, 2, figsize=(2.6 * len(names) + 2, 5.5), squeeze=False)
    for col, (key, title) in enumerate(zip(keys, titles)):
        ax = axes[0][col]
        values = [np.asarray(r[key], dtype=float) for r in selected]
        ax.boxplot(values, tick_labels=names, patch_artist=True,
                   showfliers=False, widths=0.6)
        for i, value in enumerate(values):
            ax.text(i + 1, ax.get_ylim()[0], f"{np.nanmean(value):.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Pearson correlation")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
    title = f"Imputation performance ({dataset}, protein"
    if group is not None:
        title += f", group={group}"
    fig.suptitle(title + ")")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print("Saved:", out_path)
