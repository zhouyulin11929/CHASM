#!/usr/bin/env python3
"""Run a saved BMMC CHASM checkpoint on every prepared sample."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", "/Data/models/hub")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mudata as md
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments/common"))
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed


def dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("CHASM",), default="CHASM")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(4)
    set_seed(1234)
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    config = {"preprocess": {"modal_min": 5000, "ann_max_genes": 5000},
              "masking": {"enabled": True}}
    config["modality_masking"] = {"enabled": True}
    prepared = preprocess(reference, config=config)
    method_dir = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC" / args.method
    model = CHASM(prepared, llm_graph=None, device=args.device, seed=1234)
    model.load_model(method_dir / "CHASM.pt")
    graph_path = method_dir / "CHASM_graphs.pt"
    if graph_path.is_file():
        state = torch.load(graph_path, map_location="cpu", weights_only=True)
        expected = {name: list(model.in_data["hvgs_by_mod"][name]) for name in model.modalities}
        if state["modalities"] != list(model.modalities) or state["features_by_mod"] != expected:
            raise ValueError(f"Saved graph feature order mismatch for {args.method}")
        model.corrs = (state["corr_llm"].to(model.device), state["corr_kg"].to(model.device))
    else:
        model._build_graphs()

    failures = []
    method_root = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC" / args.method
    query_dirs = sorted(p.parent for p in (HERE / "processed").rglob("query.h5mu"))
    for query_dir in query_dirs:
        cohort, sample = query_dir.parent.name, query_dir.name
        output = method_root / cohort / sample
        if ((output / "pred_relative.csv").is_file()
                and (output / "true_relative.csv").is_file()):
            print(f"SKIP {args.method} {cohort}/{sample}: prediction already exists", flush=True)
            continue
        try:
            query = md.read_h5mu(query_dir / "query.h5mu")
            if set(query.obs_names) & set(model.obs_names):
                raise ValueError("External cells overlap BMMC reference")
            pred = model.predict_new(query.mod["rna"], partial_features="mask",
                                     n_samples=args.samples, seed=1234)
            truth_mod = query.mod["protein"]
            columns = [name for name in truth_mod.var_names if name in pred.columns]
            if not columns:
                raise ValueError("No matching protein targets")
            prediction = pred.loc[:, columns].to_numpy(dtype=np.float64, copy=True)
            prediction /= np.maximum(prediction.sum(axis=1, keepdims=True), 1e-12)
            truth = dense(truth_mod[pred.index, columns].X).astype(np.float64)
            truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
            output.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(truth, index=pred.index, columns=columns).to_csv(output / "true_relative.csv")
            pd.DataFrame(prediction, index=pred.index, columns=columns).to_csv(output / "pred_relative.csv")
            print(f"{args.method} {cohort}/{sample}: {len(pred)} cells x {len(columns)} proteins", flush=True)
        except Exception as error:
            failures.append((f"{cohort}/{sample}", repr(error)))
            print(f"ERROR {args.method} {cohort}/{sample}: {error!r}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} samples failed; see the per-method log")


if __name__ == "__main__":
    main()
