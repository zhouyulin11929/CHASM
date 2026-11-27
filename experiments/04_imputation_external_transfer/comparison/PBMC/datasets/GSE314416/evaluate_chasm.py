#!/usr/bin/env python3
"""Evaluate frozen PBMC CHASM models on reliable GSE314416 donor panels."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
TEST = ROOT / "experiments/04_imputation_external_transfer/comparison"
sys.path.insert(0, str(ROOT / "experiments" / "common"))
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed

torch.set_num_threads(4)
CONFIG = {"preprocess": {"modal_min": 5000, "ann_max_genes": 5000}, "masking": {"enabled": True}}


def correlations(x, y, axis):
    if x.shape[0] == 0:
        return np.asarray([], dtype=np.float64)
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    valid = (denominator > 1e-12) & (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    return numerator[valid] / denominator[valid]


def score(sample, timepoint, truth, prediction, method):
    keep = truth.sum(axis=1) > 0
    truth, prediction = truth[keep], prediction[keep]
    cell = correlations(truth, prediction, 1)
    protein = correlations(truth, prediction, 0)
    return {
        "sample": sample, "timepoint": timepoint, "method": method,
        "n_cells": int(len(truth)), "n_proteins": int(truth.shape[1]),
        "mean_cell_pearson": float(np.mean(cell)) if len(cell) else float("nan"),
        "median_cell_pearson": float(np.median(cell)) if len(cell) else float("nan"),
        "mean_feature_pearson": float(np.mean(protein)) if len(protein) else float("nan"),
        "relative_rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "relative_mae": float(np.mean(np.abs(truth - prediction))),
    }


def load_model(method, device, seed):
    reference = md.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu")
    config = dict(CONFIG)
    config["modality_masking"] = {"enabled": True}
    set_seed(seed)
    model = CHASM(preprocess(reference, config=config), llm_graph=None, device=device, seed=seed)
    model_dir = TEST / "PBMC" / method
    checkpoint = model_dir / "CHASM.pt"
    model.load_model(checkpoint)
    graph_path = model_dir / "CHASM_graphs.pt"
    if graph_path.exists():
        state = torch.load(graph_path, map_location="cpu", weights_only=True)
        features = {name: list(model.in_data["hvgs_by_mod"][name]) for name in model.modalities}
        if state["modalities"] != list(model.modalities) or state["features_by_mod"] != features:
            raise ValueError(f"Saved graph feature order does not match {method}")
        model.corrs = (state["corr_llm"].to(model.device), state["corr_kg"].to(model.device))
    else:
        model._build_graphs()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("CHASM",), default="CHASM")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--timepoint", choices=("all", "baseline", "followup"), default="all")
    args = parser.parse_args()

    prep = json.loads((HERE / "processed" / "preparation.json").read_text())
    model = load_model(args.method, args.device, args.seed)
    directories = sorted((HERE / "processed" / "donors").glob("*/"))
    eligible = []
    excluded = []
    for sample_dir in directories:
        with np.load(sample_dir / "query_adt.npz", allow_pickle=False) as truth_file:
            counts = truth_file["counts"]
            nonzero_cells = int(np.count_nonzero(counts.sum(axis=1)))
        if nonzero_cells:
            eligible.append(sample_dir)
        else:
            excluded.append({"sample": sample_dir.name, "reason": "all selected reliable ADT truth counts are zero"})
    directories = eligible
    if args.timepoint != "all":
        directories = [d for d in directories if d.name.startswith(args.timepoint + "_")]
    (HERE / "processed" / "evaluation_exclusions.json").write_text(json.dumps(excluded, indent=2) + "\n")
    metrics_path = HERE / "processed" / f"{args.method}_metrics.csv"
    results = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    done = {row["sample"] for row in results}

    for index, sample_dir in enumerate(directories, 1):
        if sample_dir.name in done:
            continue
        output = sample_dir / args.method
        pred_path = output / "pred_relative.npz"
        if pred_path.exists():
            raise FileExistsError(f"Prediction exists without a completed metrics row: {pred_path}")
        query = md.read_h5mu(sample_dir / "query.h5mu")
        if set(query.obs_names) & set(model.obs_names):
            raise ValueError(f"Query cells overlap PBMC reference: {sample_dir.name}")
        target = query.mod["protein"]
        prediction = model.predict_new(
            query.mod["rna"], target_modality="protein", output="relative",
            partial_features="mask", batch_size=256, n_samples=args.samples, seed=args.seed,
        )
        if not prediction.index.equals(target.obs_names):
            raise ValueError(f"Cell order mismatch: {sample_dir.name}")
        channels = prep["protein_channels"]
        columns = [f"protein:{name}" for name in channels]
        missing = [name for name in columns if name not in prediction.columns]
        if missing:
            raise ValueError(f"Missing model prediction channels: {missing[:10]}")
        pred = prediction.loc[:, columns].to_numpy(dtype=np.float64)
        pred = np.maximum(pred, 0.0)
        pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
        raw = target.X
        truth = (raw.toarray() if sparse.issparse(raw) else np.asarray(raw)).astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_path, cells=prediction.index.astype(str).to_numpy(),
                            channels=np.asarray(channels, dtype=str), prediction=pred.astype(np.float32))
        metrics = score(sample_dir.name, str(target.obs["timepoint"].iloc[0]), truth, pred, args.method)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        results.append(metrics)
        pd.DataFrame(results).to_csv(metrics_path, index=False)
        print(f"[{index}/{len(directories)}] {sample_dir.name}: scored_cells={metrics['n_cells']} "
              f"cell_r={metrics['mean_cell_pearson']:.4f} "
              f"protein_r={metrics['mean_feature_pearson']:.4f} "
              f"rmse={metrics['relative_rmse']:.6f} elapsed={time.monotonic():.1f}s", flush=True)


if __name__ == "__main__":
    main()
