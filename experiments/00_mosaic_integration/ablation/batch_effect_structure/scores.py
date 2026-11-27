#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基于 umap.csv 计算各 random_effect 设置（method = group）的整合指标（共享脚本）。

输入:  <dataset>/summary/umap.csv
输出:  <dataset>/summary/scores.csv
       若有 <repo>/configs/<dataset>/merge.csv（细->大类映射，仅 BMMC），
       另输出 <dataset>/summary/scores_merged.csv。

指标（与原 eval 一致）：
    Batch correction : Graph iLISI / Graph connectivity / kBET / BRAS
    Biological conserve: NMI / ARI / Isolated label F1 / Graph cLISI

用法: conda activate CHASM && python scores.py --dataset PBMC
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score,
                             f1_score, silhouette_samples)
from sklearn.cluster import KMeans
from scipy.stats import chisquare

from datasets import scores_dir, umap_dir, merge_csv

# ---------- Try scib-metrics (BRAS) ----------
_SCIB_AVAILABLE = False
_BRAS_FN = None
try:
    from scib_metrics.metrics import bras as _bras_fn
    _SCIB_AVAILABLE = True
    _BRAS_FN = _bras_fn
except Exception:
    try:
        from scib_metrics import bras as _bras_fn2
        _SCIB_AVAILABLE = True
        _BRAS_FN = _bras_fn2
    except Exception:
        _SCIB_AVAILABLE = False


# ---------- Utils ----------
def autodetect_columns(df):
    method_col = df.columns[-1]  # 最后一列按方法（group）
    umap_candidates = [
        ("UMAP1", "UMAP2"), ("umap1", "umap2"), ("UMAP_1", "UMAP_2"),
        ("X_umap", "Y_umap"), ("x", "y"),
    ]
    umap_cols = None
    for a, b in umap_candidates:
        if a in df.columns and b in df.columns:
            umap_cols = (a, b)
            break
    if umap_cols is None:
        float_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(float_cols) >= 2:
            umap_cols = (float_cols[0], float_cols[1])
        else:
            raise ValueError("Cannot detect UMAP coordinate columns.")

    batch_candidates = ["batch", "Batch", "BATCH", "orig.batch", "sample", "dataset"]
    batch_col = None
    for c in batch_candidates:
        if c in df.columns and c != method_col:
            batch_col = c
            break
    if batch_col is None:
        cat_cols = [c for c in df.columns
                    if (not pd.api.types.is_numeric_dtype(df[c])) and c != method_col]
        if len(cat_cols) >= 1:
            batch_col = cat_cols[0]
        else:
            raise ValueError("Cannot detect 'batch' column.")

    label_candidates = ["cell_type", "CellType", "celltype", "label", "labels",
                        "cell_type_major", "celltype_major"]
    label_col = None
    for c in label_candidates:
        if c in df.columns and c not in (batch_col, method_col):
            label_col = c
            break
    if label_col is None:
        cat_cols = [c for c in df.columns
                    if (not pd.api.types.is_numeric_dtype(df[c]))
                    and c not in (batch_col, method_col)]
        if len(cat_cols) >= 1:
            label_col = cat_cols[0]
        else:
            raise ValueError("Cannot detect 'cell type/label' column.")
    return method_col, umap_cols, batch_col, label_col


def build_knn_graph(X, n_neighbors=30):
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nn.fit(X)
    _, idx = nn.kneighbors(X, return_distance=True)
    return idx[:, 1:]


def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def lisi_per_point(neigh_values, universe_values):
    uniq = np.unique(universe_values)
    out = []
    for arr in neigh_values:
        counts = pd.Series(arr).value_counts().reindex(uniq, fill_value=0).values
        p = counts / counts.sum()
        out.append(np.exp(entropy(p)))
    return np.array(out)


def graph_connectivity(idx_neighbors, labels):
    from collections import defaultdict, deque
    n = len(labels)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)

    rows = np.repeat(np.arange(n), idx_neighbors.shape[1])
    cols = idx_neighbors.ravel()
    mask_same = labels[rows] == labels[cols]
    edges = np.vstack([rows[mask_same], cols[mask_same]]).T

    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    def largest_cc_size(nodes_set):
        seen = set()
        best = 0
        for s in nodes_set:
            if s in seen:
                continue
            q = deque([s])
            seen.add(s)
            cur = 1
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v in nodes_set and v not in seen:
                        seen.add(v)
                        q.append(v)
                        cur += 1
            if cur > best:
                best = cur
        return best

    vals = []
    for lab in unique_labels:
        nodes = np.where(labels == lab)[0]
        if len(nodes) <= 1:
            vals.append(1.0)
        else:
            lcc = largest_cc_size(set(nodes))
            vals.append(lcc / len(nodes))
    return float(np.mean(vals))


def kbet_acceptance(idx_neighbors, batches):
    batches = np.asarray(batches)
    uniq, counts_global = np.unique(batches, return_counts=True)
    p_global = counts_global / counts_global.sum()
    rejections = 0
    m = idx_neighbors.shape[0]
    for i in range(m):
        neigh = batches[idx_neighbors[i]]
        counts = pd.Series(neigh).value_counts().reindex(uniq, fill_value=0).values
        expected = p_global * counts.sum()
        if (expected < 1e-9).any():
            continue
        _, p = chisquare(counts, expected)
        if p < 0.05:
            rejections += 1
    return 1.0 - rejections / m


def isolated_label_f1(X, labels, rare_frac=0.05, n_neighbors=15):
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels, return_counts=True)
    frac = counts / counts.sum()
    rare = set(uniq[frac <= rare_frac]) if (frac <= rare_frac).any()\
        else set([uniq[np.argmin(frac)]])

    nn = NearestNeighbors(n_neighbors=n_neighbors + 1)
    nn.fit(X)
    _, idx = nn.kneighbors(X)
    neigh_idx = idx[:, 1:]
    preds, y_true = [], []
    for i in range(X.shape[0]):
        y = labels[i]
        if y in rare:
            neigh_labels = labels[neigh_idx[i]]
            pred = pd.Series(neigh_labels).mode().iloc[0]
            preds.append(pred)
            y_true.append(y)
    if len(y_true) == 0:
        return 0.0
    return f1_score(y_true, preds, average="macro")


def bras_metric(X, batch, label):
    """BRAS via scib-metrics；不可用时回退到 ASW_batch 代理
    （proxy = 1 - (ASW_batch+1)/2，越大越好）。"""
    if _SCIB_AVAILABLE and callable(_BRAS_FN):
        try:
            return float(_BRAS_FN(X, batch=batch, label=label))
        except TypeError:
            return float(_BRAS_FN(X, batch, label))
        except Exception:
            pass

    batch = np.asarray(batch)
    if len(np.unique(batch)) < 2:
        return 1.0
    try:
        s = silhouette_samples(X, batch, metric="euclidean")
        asw_batch = float(np.mean(s))
        asw_scaled = (asw_batch + 1.0) / 2.0
        return float(1.0 - asw_scaled)
    except Exception:
        return 0.5


def compute_scores(df_raw, method_col, umap_cols, batch_col, label_col, order=None):
    """对每个 method（group）计算指标，返回按 order 排序的 DataFrame[index=method]。

    列定位（method_col/umap_cols/batch_col）必须在合并标签列之前，对原始 umap.csv
    检测一次后传入，避免 merge 追加的列干扰 method 列检测。
    """
    all_metrics = []
    methods = df_raw[method_col].astype(str).unique().tolist()

    for m in methods:
        sub = df_raw[df_raw[method_col].astype(str) == m].reset_index(drop=True)
        X = sub[list(umap_cols)].values.astype(float)
        batches = sub[batch_col].astype(str).values
        labels = sub[label_col].astype(str).values

        idx = build_knn_graph(X, n_neighbors=30)
        neigh_batches = batches[idx]
        neigh_labels = labels[idx]

        ilisi_vals = lisi_per_point(neigh_batches, batches)
        n_batch = len(np.unique(batches))
        graph_iLISI = float(np.clip(ilisi_vals.mean() / max(n_batch, 1), 0, 1))

        g_connect = graph_connectivity(idx, labels)
        kbet_acc = kbet_acceptance(idx, batches)

        n_clusters = max(len(np.unique(labels)), 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
            pred = km.fit_predict(X)
        nmi = float(normalized_mutual_info_score(labels, pred))
        ari = float(adjusted_rand_score(labels, pred))

        iso_f1 = float(isolated_label_f1(X, labels, rare_frac=0.05, n_neighbors=15))

        clisi_vals = lisi_per_point(neigh_labels, labels)
        n_labels = len(np.unique(labels))
        clisi_norm = np.clip(clisi_vals.mean() / max(n_labels, 1), 0, 1)
        graph_cLISI_inv = float(1.0 - clisi_norm)

        bras = bras_metric(X, batches, labels)

        batch_correction = float(np.mean([graph_iLISI, g_connect, kbet_acc, bras]))
        bio_conservation = float(np.mean([nmi, ari, iso_f1, graph_cLISI_inv]))
        overall = float(np.mean([batch_correction, bio_conservation]))

        all_metrics.append({
            "method": m,
            "Graph iLISI": graph_iLISI,
            "Graph connectivity": g_connect,
            "kBET": kbet_acc,
            "BRAS": bras,
            "Batch correction": batch_correction,
            "NMI": nmi,
            "ARI": ari,
            "Isolated label F1": iso_f1,
            "Graph cLISI": graph_cLISI_inv,
            "Biological conservation": bio_conservation,
            "Overall score": overall,
        })

    scores_df = pd.DataFrame(all_metrics).set_index("method").sort_index()
    if order is not None:
        scores_df = scores_df.reindex([o for o in order if o in scores_df.index])
    return scores_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="PBMC / HSPC / BMMC")
    args = ap.parse_args()

    out_dir = scores_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(umap_dir(args.dataset) / "umap.csv")
    method_col, umap_cols, batch_col, label_col = autodetect_columns(df_raw)
    order = ["graph-smoothed", "unconstrained", "no"]

    scores_df = compute_scores(df_raw.copy(), method_col, umap_cols, batch_col,
                               label_col, order=order)
    out_raw = out_dir / "scores.csv"
    scores_df.to_csv(out_raw, index=True)
    print(f"saved to {out_raw}")

    merge_path = merge_csv(args.dataset)
    if merge_path is not None:
        map_df = pd.read_csv(merge_path)
        merge_map = dict(zip(map_df.iloc[:, 0].astype(str), map_df.iloc[:, 1].astype(str)))
        merged_col = f"{label_col}_merged"
        df_merged = df_raw.copy()
        df_merged[merged_col] = df_merged[label_col].astype(str).map(merge_map)\
                                     .fillna(df_merged[label_col].astype(str))
        n_orig = df_merged[label_col].nunique()
        n_merged = df_merged[merged_col].nunique()
        print(f"[{args.dataset}] merge.csv: {n_orig} fine -> {n_merged} populations")
        out_merged = out_dir / "scores_merged.csv"
        compute_scores(df_merged, method_col, umap_cols, batch_col, merged_col,
                       order=order).to_csv(out_merged, index=True)
        print(f"saved to {out_merged}")


if __name__ == "__main__":
    main()
