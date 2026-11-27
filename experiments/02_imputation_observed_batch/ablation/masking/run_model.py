#!/usr/bin/env python3
"""Train/evaluate one matched observed-batch protein imputation run."""
import argparse
import os
import sys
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
from imputation_eval import align_true, evaluate_pair
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed

DATASETS = ("BMMC", "HSPC", "PBMC")
METHODS = ("no_masking", "masking")
BATCH_MASKS = {"BMMC": "s1d1_cite", "HSPC": "donor_13176_cite", "PBMC": "batch_1"}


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
    torch.set_num_threads(4)
    data_path = ROOT / "data" / args.dataset / "data_hvg.h5mu"
    mdata = md.read_h5mu(data_path)
    batch_mask = BATCH_MASKS[args.dataset]
    protein_keep = mdata.mod["protein"].obs["batch"] != batch_mask
    mdata.mod["protein"] = mdata.mod["protein"][protein_keep].copy()
    mdata.update()
    config = {
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "network": {"random_effect": "graph-smoothed"},
        "masking": {"enabled": args.method == "masking"},
        "modality_masking": {"enabled": args.method == "masking"},
    }
    set_seed(args.seed)
    prepared = preprocess(mdata, config=config)
    set_seed(args.seed)
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=args.seed)
    history = model.train(num_epoch=args.epochs, batch_size=256, learning_rate=5e-4)
    losses = np.asarray(history["train_losses"], dtype=float)
    if len(losses) != args.epochs or not np.isfinite(losses).all():
        raise RuntimeError("Training did not produce finite loss values for every epoch")

    prediction = model.impute_modality("protein", batch=batch_mask, batch_size=256)
    if prediction.empty or not np.isfinite(prediction.to_numpy()).all():
        raise RuntimeError("Protein imputation returned no rows or non-finite values")
    prediction.to_csv(output / "pred_counts.csv")
    truth, present, keep_features = align_true(
        md.read_h5mu(data_path), "protein", prediction.index.tolist(),
        prediction.columns.tolist(), feature_alignment="names")
    if not present.all():
        raise RuntimeError("Some imputed cells do not have observed protein truth")
    pred_values = prediction.loc[:, np.asarray(keep_features, dtype=bool)].to_numpy(dtype=float)
    result = evaluate_pair(truth, pred_values, name=args.method)
    pd.DataFrame([{k: v for k, v in result.items()
                   if k not in ("feature_corr", "cell_corr")}]).to_csv(
                       output / "imputation_scores.csv", index=False)
    print(f"COMPLETE {args.dataset} {args.method}: {output}", flush=True)


if __name__ == "__main__":
    main()

