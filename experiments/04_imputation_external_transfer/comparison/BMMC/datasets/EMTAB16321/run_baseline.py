#!/usr/bin/env python3
"""Create the BMMC reference-mean baseline for every prepared query."""
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent


def dense(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def main():
    reference = md.read_h5mu(ROOT / "data/BMMC/data_hvg.h5mu")
    ref_protein = reference.mod["protein"]
    ref_counts = dense(ref_protein.X).astype(np.float64)
    ref_counts /= np.maximum(ref_counts.sum(axis=1, keepdims=True), 1.0)
    ref_mean = pd.Series(ref_counts.mean(axis=0), index=ref_protein.var_names)
    method_root = ROOT / "experiments/04_imputation_external_transfer/comparison/BMMC/reference_mean"
    query_dirs = sorted(p.parent for p in (HERE / "processed").rglob("query.h5mu"))
    for query_dir in query_dirs:
        cohort, sample = query_dir.parent.name, query_dir.name
        output = method_root / cohort / sample
        if ((output / "pred_relative.csv").is_file()
                and (output / "true_relative.csv").is_file()):
            print(f"SKIP reference_mean {cohort}/{sample}: prediction already exists", flush=True)
            continue
        query = md.read_h5mu(query_dir / "query.h5mu")
        target = query.mod["protein"]
        features = list(target.var_names)
        prediction = ref_mean.reindex(features).to_numpy(dtype=np.float64, copy=True)
        prediction /= max(prediction.sum(), 1e-12)
        truth = dense(target.X).astype(np.float64)
        truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(truth, index=target.obs_names, columns=features).to_csv(output / "true_relative.csv")
        pd.DataFrame(np.broadcast_to(prediction, truth.shape), index=target.obs_names,
                     columns=features).to_csv(output / "pred_relative.csv")
        print(f"reference_mean {cohort}/{sample}: {len(truth)} cells x {len(features)} proteins", flush=True)


if __name__ == "__main__":
    main()
