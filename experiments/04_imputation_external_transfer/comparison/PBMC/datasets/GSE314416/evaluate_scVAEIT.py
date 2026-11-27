#!/usr/bin/env python3
"""Evaluate frozen PBMC scVAEIT on the conservative GSE314416 protein panel."""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
TEST = ROOT / "experiments/04_imputation_external_transfer/comparison"
sys.path.insert(0, str(TEST / "PBMC" / "scVAEIT"))
from scVAEIT_utils import build_reference_model


def correlations(x, y, axis):
    if x.shape[0] == 0:
        return np.asarray([], dtype=np.float64)
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    valid = (denominator > 1e-12) & (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    return numerator[valid] / denominator[valid]


def main():
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timepoint", choices=("all", "baseline", "followup"), default="all")
    args = parser.parse_args()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(args.seed)

    reference = md.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu")
    model, _ = build_reference_model(reference)
    model_dir = TEST / "PBMC" / "scVAEIT"
    with np.load(model_dir / "metadata.npz", allow_pickle=False) as meta:
        dims = meta["dims"]
        offsets = meta["offsets"]
        batches = meta["decode_batches"].astype(str).tolist()
        features = [meta[f"features_{name}"].astype(str).tolist() for name in ("rna", "atac", "protein")]
    model.load_model(str(model_dir / "model"))

    prep = json.loads((HERE / "processed" / "preparation.json").read_text())
    channels = prep["protein_channels"]
    mapping = prep["target_to_reference_features"]
    query_dirs = sorted((HERE / "processed" / "donors").glob("*/"))
    eligible = []
    excluded = []
    for sample_dir in query_dirs:
        with np.load(sample_dir / "query_adt.npz", allow_pickle=False) as truth_file:
            nonzero_cells = int(np.count_nonzero(truth_file["counts"].sum(axis=1)))
        if nonzero_cells:
            eligible.append(sample_dir)
        else:
            excluded.append({"sample": sample_dir.name, "reason": "all selected reliable ADT truth counts are zero"})
    query_dirs = eligible
    if args.timepoint != "all":
        query_dirs = [d for d in query_dirs if d.name.startswith(args.timepoint + "_")]
    (HERE / "processed" / "evaluation_exclusions.json").write_text(json.dumps(excluded, indent=2) + "\n")
    metrics_path = HERE / "processed" / "scVAEIT_metrics.csv"
    results = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    done = {row["sample"] for row in results}
    protein_index = pd.Index(features[2])
    for index, sample_dir in enumerate(query_dirs, 1):
        if sample_dir.name in done:
            continue
        output = sample_dir / "scVAEIT"
        pred_path = output / "pred_relative.npz"
        if pred_path.exists():
            raise FileExistsError(f"Prediction exists without a metrics row: {pred_path}")
        with np.load(sample_dir / "query_rna.npz", allow_pickle=False) as query:
            cells = pd.Index(query["cells"].astype(str))
            query_features = query["reference_features"].astype(str).tolist()
            query_counts = query["counts"].astype(np.float32)
        with np.load(sample_dir / "query_adt.npz", allow_pickle=False) as query:
            target_cells = pd.Index(query["cells"].astype(str))
            truth = query["counts"].astype(np.float64)
        if not cells.equals(target_cells):
            raise ValueError(f"RNA/ADT cell order mismatch: {sample_dir.name}")

        rpos = pd.Index(features[0]).get_indexer(query_features)
        if (rpos < 0).any():
            raise ValueError(f"Query contains unknown RNA features: {sample_dir.name}")
        query_x = np.zeros((len(cells), int(dims.sum())), dtype=np.float32)
        query_x[:, rpos] = query_counts
        query_mask = np.full((1, int(dims.sum())), -1.0, dtype=np.float32)
        query_mask[:, rpos] = 0.0

        decoded = np.zeros((len(cells), dims[2]), dtype=np.float64)
        for batch in batches:
            covariate = model.cat_enc.transform(np.full((len(cells), 1), batch, dtype=object)).toarray().astype(np.float32)
            dataset = tf.data.Dataset.from_tensor_slices((
                query_x, covariate, np.zeros(len(cells), dtype=np.int32), np.arange(len(cells), dtype=np.int32),
            ))
            options = tf.data.Options()
            options.threading.private_threadpool_size = 2
            dataset = dataset.with_options(options).batch(128).prefetch(1)
            recon = model.vae.get_recon(
                dataset, len(cells), False, masks=tf.constant(query_mask), zero_out=True,
                return_mean=True, L=args.samples, training=False,
            )
            values = np.maximum(recon[:, offsets[2]:offsets[3]], 0.0)
            decoded += values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12) / len(batches)

        marker_values = []
        for channel in channels:
            refs = mapping[channel]
            positions = protein_index.get_indexer(refs)
            if (positions < 0).any():
                raise ValueError(f"Missing scVAEIT feature for {channel}: {refs}")
            marker_values.append(decoded[:, positions].mean(axis=1))
        pred = np.column_stack(marker_values)
        pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        keep = truth.sum(axis=1) > 0
        y, p = truth[keep], pred[keep]
        cell = correlations(y, p, 1)
        protein = correlations(y, p, 0)
        metrics = {
            "sample": sample_dir.name, "timepoint": sample_dir.name.split("_", 1)[0],
            "method": "scVAEIT", "n_cells": int(keep.sum()), "n_proteins": len(channels),
            "mean_cell_pearson": float(np.mean(cell)) if len(cell) else float("nan"),
            "median_cell_pearson": float(np.median(cell)) if len(cell) else float("nan"),
            "mean_feature_pearson": float(np.mean(protein)) if len(protein) else float("nan"),
            "relative_rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "relative_mae": float(np.mean(np.abs(y - p))),
        }
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_path, cells=cells.astype(str).to_numpy(), channels=np.asarray(channels, dtype=str),
                            prediction=pred.astype(np.float32))
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        results.append(metrics)
        pd.DataFrame(results).to_csv(metrics_path, index=False)
        print(f"[{index}/{len(query_dirs)}] {sample_dir.name}: scored_cells={metrics['n_cells']} "
              f"cell_r={metrics['mean_cell_pearson']:.4f} protein_r={metrics['mean_feature_pearson']:.4f} "
              f"rmse={metrics['relative_rmse']:.6f} elapsed={time.monotonic():.1f}s", flush=True)


if __name__ == "__main__":
    main()
