#!/usr/bin/env python3
"""Train/evaluate one matched unseen-batch protein prediction run."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "common"))
os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from imputation_metrics import evaluate
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed

DATASETS = ("PBMC", "BMMC", "HSPC")
HOLDOUTS = {"PBMC": "batch_1", "BMMC": "s1d1_cite", "HSPC": "donor_13176_cite"}
METHODS = ("no_masking", "masking")


def batch_labels(data):
    labels = pd.Series(index=data.obs_names, dtype=object)
    for modality in data.mod.values():
        if "batch" in modality.obs:
            labels = labels.combine_first(
                modality.obs["batch"].astype(str).reindex(data.obs_names))
    if labels.isna().any():
        raise ValueError("Batch labels are missing for some cells")
    return labels


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if "modality_masking" not in CHASM.default_config():
        raise RuntimeError("The imported CHASM package does not support modality masking")

    output = TASK / args.dataset / args.method
    output.mkdir(parents=True, exist_ok=True)
    holdout = HOLDOUTS[args.dataset]
    torch.set_num_threads(4)
    data_path = ROOT / "data" / args.dataset / "data_hvg.h5mu"
    data = md.read_h5mu(data_path)
    labels = batch_labels(data)
    heldout = data.obs_names[labels.to_numpy() == holdout]
    if len(heldout) == 0:
        raise ValueError(f"No cells found for held-out batch {holdout!r}")
    reference = md.MuData({
        name: modality[~modality.obs_names.isin(heldout)].copy()
        for name, modality in data.mod.items()
    })
    reference.varp["net"] = data.varp["net"].copy()
    config = {
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "network": {"random_effect": "graph-smoothed"},
        "masking": {"enabled": args.method == "masking"},
        "modality_masking": {"enabled": args.method == "masking"},
    }
    set_seed(args.seed)
    prepared = preprocess(reference, config=config)
    if not all(info["is_count"] for info in prepared.preprocess_info.values()):
        raise ValueError("Expected count matrices for every modality")
    set_seed(args.seed)
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    features = {m: list(prepared.in_data["hvgs_by_mod"][m]) for m in model.modalities}
    history = model.train(num_epoch=args.epochs, batch_size=256, learning_rate=5e-4)
    losses = np.asarray(history["train_losses"], dtype=float)
    if len(losses) != args.epochs or not np.isfinite(losses).all():
        raise RuntimeError("Training did not produce finite loss values for every epoch")

    rna_features = features["rna"]
    query = data.mod["rna"][heldout, rna_features].copy()
    if list(query.var_names) != rna_features:
        raise ValueError("Query RNA features do not match the trained feature panel")
    prediction = model.predict_new(query, target_modality="protein", output="relative",
                                   batch_size=256, n_samples=5, seed=args.seed,
                                   partial_features="error")
    if not np.isfinite(prediction.to_numpy()).all():
        raise ValueError("Prediction contains non-finite values")
    if not np.allclose(prediction.to_numpy().sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Relative protein predictions do not sum to one")
    prediction.to_csv(output / "pred_relative.csv")
    truth = dense(data.mod["protein"][prediction.index, prediction.columns].X).astype(float)
    totals = truth.sum(axis=1, keepdims=True)
    valid = totals[:, 0] > 0
    truth = truth / np.maximum(totals, 1e-12)
    with tempfile.TemporaryDirectory() as tmp_dir:
        scores = evaluate(truth[valid], prediction.to_numpy()[valid], args.method,
                          {"dir": Path(tmp_dir), "cells": prediction.index[valid],
                           "features": prediction.columns})
    pd.DataFrame([{k: v for k, v in scores.items()
                   if k not in ("feature_corr", "cell_corr")}]).to_csv(
        output / "imputation_scores.csv", index=False)
    print(f"COMPLETE {args.dataset} {args.method}: {output}", flush=True)


if __name__ == "__main__":
    main()

