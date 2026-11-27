#!/usr/bin/env python3
"""Save the HSPC reference-mean baseline for pediatric bone marrow."""
from pathlib import Path
import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir() and (p / "data").is_dir())
HERE = Path(__file__).resolve().parent
QUERY_DIR = HERE.parent / "datasets/Zenodo_pediatric_BM/processed/all"

reference = md.read_h5mu(ROOT / "data/HSPC/data_hvg.h5mu")
query = md.read_h5mu(QUERY_DIR / "query.h5mu")
target = query.mod["protein"]
protein = reference.mod["protein"]
positions = protein.var_names.get_indexer(target.var_names)
if (positions < 0).any():
    raise ValueError("Query protein feature missing from HSPC training reference")
block = protein.X[:, positions]
block = block.toarray() if sparse.issparse(block) else np.asarray(block)
totals = block.sum(axis=1, keepdims=True)
relative = block / np.maximum(totals, 1.0)
mean = relative[totals[:, 0] > 0].mean(axis=0)
baseline = np.broadcast_to(mean, (query.n_obs, len(mean))).copy()
truth = target.X.toarray() if sparse.issparse(target.X) else np.asarray(target.X)
truth = truth.astype(np.float64)
truth /= np.maximum(truth.sum(axis=1, keepdims=True), 1.0)
out = HERE / "Zenodo_pediatric_BM"
out.mkdir(exist_ok=True)
columns = target.var_names.astype(str).tolist()
index = query.obs_names.astype(str)
pd.DataFrame(truth, index=index, columns=columns).to_csv(out / "true_relative.csv")
pd.DataFrame(baseline, index=index, columns=columns).to_csv(out / "pred_relative.csv")
print(f"HSPC reference-mean baseline: {query.n_obs} cells x {len(columns)} proteins", flush=True)
