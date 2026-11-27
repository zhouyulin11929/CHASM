#!/usr/bin/env python3
"""Evaluate frozen PBMC CHASM checkpoints on the four healthy GSE345981 donors."""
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
CONFIG = {
    "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
    "masking": {"enabled": True},
}


def correlations(x, y, axis):
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(a * b, axis=axis)
    denominator = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    valid = (denominator > 1e-12) & (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    return numerator[valid] / denominator[valid]


def score(sample, truth, prediction, method):
    keep = truth.sum(axis=1) > 0
    truth, prediction = truth[keep], prediction[keep]
    cell = correlations(truth, prediction, 1)
    protein = correlations(truth, prediction, 0)
    return {
        "sample": sample,
        "method": method,
        "n_cells": int(len(truth)),
        "n_proteins": int(truth.shape[1]),
        "mean_cell_pearson": float(np.mean(cell)),
        "median_cell_pearson": float(np.median(cell)),
        "mean_feature_pearson": float(np.mean(protein)),
        "relative_rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "relative_mae": float(np.mean(np.abs(truth - prediction))),
    }


def load_reference(args, method):
    reference = md.read_h5mu(ROOT / "data" / "PBMC" / "data_hvg.h5mu")
    config = dict(CONFIG)
    config["modality_masking"] = {"enabled": True}
    set_seed(args.seed)
    model = CHASM(preprocess(reference, config=config), llm_graph=None,
                  device=args.device, seed=args.seed)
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
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    prep = json.loads((HERE / "processed" / "preparation.json").read_text())
    mapping = prep["target_to_reference_features"]
    model = load_reference(args, args.method)
    sample_dirs = sorted((HERE / "processed").glob("Healthy_*"))
    results = []
    for index, sample_dir in enumerate(sample_dirs, 1):
        output = sample_dir / args.method
        if (output / "pred_relative.csv").exists():
            raise FileExistsError(f"Refusing to overwrite prediction: {output}")
        query = md.read_h5mu(sample_dir / "query.h5mu")
        if set(query.obs_names) & set(model.obs_names):
            raise ValueError(f"Query cells overlap PBMC reference: {sample_dir.name}")
        target = query.mod["protein"]
        prediction = model.predict_new(
            query.mod["rna"], target_modality="protein", output="relative",
            partial_features="mask", batch_size=256,
            n_samples=args.samples, seed=args.seed,
        )
        if not prediction.index.equals(target.obs_names):
            raise ValueError(f"Cell order mismatch: {sample_dir.name}")
        marker_values = []
        for label in target.var_names.astype(str):
            columns = mapping[label]
            missing = [column for column in columns if column not in prediction.columns]
            if missing:
                raise ValueError(f"Missing prediction features for {label}: {missing}")
            marker_values.append(prediction.loc[:, columns].to_numpy(dtype=np.float64).mean(axis=1))
        pred = np.column_stack(marker_values)
        pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
        raw = target.X
        truth = (raw.toarray() if sparse.issparse(raw) else np.asarray(raw)).astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(truth, index=prediction.index, columns=target.var_names).to_csv(output / "true_relative.csv")
        pd.DataFrame(pred, index=prediction.index, columns=target.var_names).to_csv(output / "pred_relative.csv")
        metrics = score(sample_dir.name, truth, pred, args.method)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        results.append(metrics)
        pd.DataFrame(results).to_csv(HERE / "processed" / f"{args.method}_metrics.csv", index=False)
        print(f"[{index}/{len(sample_dirs)}] {sample_dir.name}: cells={metrics['n_cells']} "
              f"cell_r={metrics['mean_cell_pearson']:.4f} "
              f"protein_r={metrics['mean_feature_pearson']:.4f} "
              f"rmse={metrics['relative_rmse']:.6f} "
              f"elapsed={time.monotonic():.1f}", flush=True)


if __name__ == "__main__":
    main()
