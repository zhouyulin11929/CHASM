#!/usr/bin/env python3
"""Predict pediatric BM ADT with the HSPC modality-masked CHASM model."""
from pathlib import Path
import sys
import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets/Zenodo_pediatric_BM/processed/all"
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess


def main():
    torch.set_num_threads(4)
    reference = md.read_h5mu(ROOT / "data/HSPC/data_hvg.h5mu")
    prepared = preprocess(reference, config={
        "preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
        "masking": {"enabled": True}, "modality_masking": {"enabled": True},
    })
    model = CHASM(prepared, llm_graph=None, device="cuda:0", seed=1234)
    model.load_model(HERE / "CHASM.pt")
    state = torch.load(HERE / "CHASM_graphs.pt", map_location="cpu", weights_only=True)
    expected = {m: list(model.in_data["hvgs_by_mod"][m]) for m in model.modalities}
    if state["modalities"] != list(model.modalities) or state["features_by_mod"] != expected:
        raise ValueError("Saved HSPC modality-masking graphs do not match model features")
    model.corrs = (state["corr_llm"].to(model.device), state["corr_kg"].to(model.device))
    query = md.read_h5mu(DATA / "query.h5mu")
    if set(query.obs_names) & set(model.obs_names):
        raise ValueError("External HSPC cells overlap training reference")
    prediction = model.predict_new(query.mod["rna"], partial_features="mask", n_samples=5, seed=1234)
    target = query.mod["protein"]
    columns = [c for c in target.var_names if c in prediction.columns]
    if len(columns) != 134:
        raise ValueError(f"Expected 134 shared protein targets, got {len(columns)}")
    pred = prediction.loc[:, columns].to_numpy(dtype=np.float64)
    pred /= np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
    raw = target[prediction.index, columns].X
    truth = raw.toarray() if sparse.issparse(raw) else np.asarray(raw)
    truth = truth.astype(np.float64)
    truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
    out = HERE / "Zenodo_pediatric_BM"
    out.mkdir(exist_ok=True)
    pd.DataFrame(truth, index=prediction.index, columns=columns).to_csv(out / "true_relative.csv")
    pd.DataFrame(pred, index=prediction.index, columns=columns).to_csv(out / "pred_relative.csv")


if __name__ == "__main__":
    main()
