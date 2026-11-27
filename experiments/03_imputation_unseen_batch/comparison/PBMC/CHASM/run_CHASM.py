#!/usr/bin/env python
"""Train no-LLM CHASM on reference batches and predict held-out protein."""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse
torch.set_num_threads(4)

TASK = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "experiments" / "common"))

from CHASM import CHASM, preprocess
from CHASM.utils import set_seed

SEED = 1234


def get_batch_labels(data):
    labels = pd.Series(index=data.obs_names, dtype=object)
    for modality in data.mod.values():
        if "batch" in modality.obs:
            labels = labels.combine_first(
                modality.obs["batch"].astype(str).reindex(data.obs_names)
            )
    if labels.isna().any():
        raise ValueError("Batch labels are missing for some cells")
    return labels


def dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def main():
    parser = argparse.ArgumentParser(
        description="Train no-LLM CHASM and predict protein for a held-out batch."
    )
    parser.add_argument("--dataset", choices=["PBMC", "BMMC", "HSPC"], required=True)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    output = TASK
    output.mkdir(parents=True, exist_ok=True)
    true_path = output / "true_relative.csv"
    pred_path = output / "pred_relative.csv"
    if true_path.exists() or pred_path.exists():
        raise FileExistsError(f"Prediction already exists under {output}")

    started = time.time()
    data = md.read_h5mu(ROOT / "data" / args.dataset / "data_hvg.h5mu")
    batches = get_batch_labels(data)
    heldout = data.obs_names[batches.to_numpy() == args.holdout]
    if len(heldout) == 0:
        raise ValueError(f"No cells found for held-out batch {args.holdout!r}")

    reference = md.MuData({
        name: modality[~modality.obs_names.isin(heldout)].copy()
        for name, modality in data.mod.items()
    })
    reference.varp["net"] = data.varp["net"].copy()

    config = {
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True},
        "modality_masking": {"enabled": True},
    }
    set_seed(SEED)
    prepared = preprocess(reference, config=config)
    if not all(info["is_count"] for info in prepared.preprocess_info.values()):
        raise ValueError("Expected count matrices for every modality")
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=SEED)
    model.train(num_epoch=args.epochs, batch_size=256)

    rna_features = prepared.in_data["hvgs_by_mod"]["rna"]
    query = data.mod["rna"][heldout, rna_features].copy()
    if list(query.var_names) != list(rna_features):
        raise ValueError("Query RNA features do not match the trained feature panel")

    prediction = model.predict_new(
        query, batch_size=256, n_samples=5, seed=SEED, partial_features="error"
    )
    if not np.isfinite(prediction.to_numpy()).all():
        raise ValueError("Prediction contains non-finite values")

    truth = dense(
        data.mod["protein"][prediction.index, prediction.columns].X
    ).astype(float)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1e-12)
    truth_df = pd.DataFrame(
        truth, index=prediction.index, columns=prediction.columns
    )
    truth_df.to_csv(true_path)
    prediction.to_csv(pred_path)

    print(
        f"Saved truth and prediction for {args.dataset} "
        f"({len(prediction)} cells, {prediction.shape[1]} proteins) "
        f"in {time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
