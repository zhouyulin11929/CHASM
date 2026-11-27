#!/usr/bin/env python3
"""Run the BMMC modality-masked CHASM model on external cohorts."""
import argparse
from pathlib import Path
import sys

import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("GSE309593", "EMTAB16321"), required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    prepared = preprocess(reference, config={
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True},
        "modality_masking": {"enabled": True},
    })
    model = CHASM(prepared, llm_graph=None, device="cuda:0", seed=1234)
    model.load_model(HERE / "CHASM.pt")
    state = torch.load(HERE / "CHASM_graphs.pt", map_location="cpu", weights_only=True)
    expected = {m: list(model.in_data["hvgs_by_mod"][m]) for m in model.modalities}
    if state["modalities"] != list(model.modalities) or state["features_by_mod"] != expected:
        raise ValueError("Saved BMMC modality-masking graphs do not match model features")
    model.corrs = (state["corr_llm"].to(model.device), state["corr_kg"].to(model.device))

    dataset_dir = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/datasets" / args.dataset
    if args.dataset == "EMTAB16321":
        dataset_dir = dataset_dir.with_name("EMTAB16321_P01D_P01R_legacy")
    if args.dataset == "GSE309593":
        queries = [("GSE309593", dataset_dir / "processed/all/query.h5mu")]
    else:
        queries = [(f"EMTAB16321_{sample}", dataset_dir / f"processed/{sample}/query.h5mu")
                   for sample in ("P01D", "P01R")]
    for result_name, query_path in queries:
        query = md.read_h5mu(query_path)
        if set(query.obs_names) & set(model.obs_names):
            raise ValueError(f"External cells overlap BMMC training reference: {result_name}")
        prediction = model.predict_new(query.mod["rna"], partial_features="mask", n_samples=5, seed=1234)
        target = query.mod["protein"]
        columns = [c for c in target.var_names if c in prediction.columns]
        if not columns:
            raise ValueError(f"No predicted proteins overlap truth: {result_name}")
        pred = prediction.loc[:, columns].to_numpy(dtype=np.float64, copy=True)
        pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
        truth = dense(target[prediction.index, columns].X).astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        out = HERE / result_name
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(truth, index=prediction.index, columns=columns).to_csv(out / "true_relative.csv")
        pd.DataFrame(pred, index=prediction.index, columns=columns).to_csv(out / "pred_relative.csv")
        print(f"{result_name}: {len(prediction)} cells x {len(columns)} proteins", flush=True)


if __name__ == "__main__":
    main()
