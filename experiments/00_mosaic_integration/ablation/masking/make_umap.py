#!/usr/bin/env python3
"""Regenerate UMAP embeddings, plots and integration scores from saved latents."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "common"))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"

import anndata as ad
import mudata as md
import pandas as pd
import scanpy as sc
from integration_metrics import compute_scores

DATASETS = ("BMMC", "HSPC", "PBMC", "PBMC2")
METHODS = ("no_masking", "masking")


def collect_metadata(mdata):
    metadata = pd.DataFrame(index=mdata.obs_names)
    for key in ("batch", "cell_type"):
        values = pd.Series(index=mdata.obs_names, dtype=object)
        for modality in mdata.mod.values():
            if key in modality.obs:
                current = modality.obs[key].astype(str).reindex(mdata.obs_names)
                overlap = values.notna() & current.notna()
                if key == "batch" and (values[overlap] != current[overlap]).any():
                    raise ValueError("Conflicting batch annotations across modalities")
                values = values.combine_first(current)
        if values.isna().any():
            raise ValueError(f"Missing {key} annotations for {int(values.isna().sum())} cells")
        metadata[key] = values.astype(str)
    return metadata


def generate_umap(latent, metadata, method, output):
    obs = metadata.loc[latent.index].copy()
    obs["batch"] = obs["batch"].astype("category")
    obs["cell_type"] = obs["cell_type"].astype("category")
    embedding = ad.AnnData(latent.to_numpy(), obs=obs)
    sc.pp.neighbors(embedding, n_neighbors=30, random_state=0)
    sc.tl.umap(embedding, random_state=0)
    umap = pd.DataFrame(embedding.obsm["X_umap"], index=latent.index,
                        columns=["UMAP1", "UMAP2"])
    umap["batch"] = obs["batch"].astype(str)
    umap["cell_type"] = obs["cell_type"].astype(str)
    umap["method"] = method
    umap.to_csv(output / "umap.csv", index_label="cell")
    scores = compute_scores(umap.reset_index(drop=True), "method", ("UMAP1", "UMAP2"),
                            "batch", "cell_type", order=list(METHODS))
    scores.to_csv(output / "integration_scores.csv", index=True)
    sc.pl.umap(embedding, color=["batch", "cell_type"], show=False, wspace=0.4)
    import matplotlib.pyplot as plt
    plt.savefig(output / "umap.png", dpi=180, bbox_inches="tight")
    plt.close("all")


def main():
    for dataset in DATASETS:
        data = md.read_h5mu(ROOT / "data" / dataset / "data_hvg.h5mu")
        metadata = collect_metadata(data)
        for method in METHODS:
            output = TASK / dataset / method
            latent = pd.read_csv(output / "latent.csv", index_col=0)
            generate_umap(latent, metadata, method, output)
            print(f"Generated UMAP and scores: {dataset}/{method}", flush=True)


if __name__ == "__main__":
    main()
