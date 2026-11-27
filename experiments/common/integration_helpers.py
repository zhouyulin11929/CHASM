"""Shared latent alignment and UMAP helpers for integration experiments."""
from pathlib import Path
import numpy as np
import pandas as pd


def load_metadata(mdata):
    """Merge batch/cell_type annotations onto the MuData observation index."""
    meta = pd.DataFrame(index=mdata.obs_names)
    for col in ("batch", "cell_type"):
        if col in mdata.obs.columns:
            meta[col] = mdata.obs[col].astype(str)
        else:
            found = None
            for modname in mdata.mod.keys():
                if col in mdata.mod[modname].obs.columns:
                    values = mdata.mod[modname].obs[col].astype(str).reindex(mdata.obs_names)
                    found = values if found is None else found.combine_first(values)
            if found is not None:
                meta[col] = found.astype(str)
    return meta


def as_latent_dataframe(z, index):
    """Convert a latent array to a DataFrame with stable z0...zN columns."""
    z = np.asarray(z, dtype=float)
    return pd.DataFrame(z, index=list(index), columns=[f"z{i}" for i in range(z.shape[1])])


def read_csv_latent(path):
    """Read a saved latent CSV and normalize its dimension column names."""
    latent = pd.read_csv(path, index_col=0)
    latent.columns = [f"z{i}" for i in range(latent.shape[1])]
    return latent


def plot_umap(adata, colors, output_path, wspace=0.3):
    """Save a Scanpy UMAP plot using the standard experiment styling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sc.pl.umap(adata, color=colors, show=False, wspace=wspace)
    plt.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close()


def compute_method_umap(latent, meta, method, output_path, n_neighbors=30):
    """Embed one method's latent table, save its batch/type plot, and return its UMAP table."""
    import anndata as ad
    import scanpy as sc
    z = latent.values.astype(float)
    obs = pd.DataFrame(index=latent.index)
    if "batch" in meta:
        batch = meta["batch"].reindex(latent.index).where(lambda x: x.notna(), "unknown")
        obs["batch"] = batch.astype("category")
    else:
        obs["batch"] = "unknown"
    obs["cell_type"] = meta["cell_type"].reindex(latent.index).fillna("unknown").astype("category")
    adata = ad.AnnData(z, obs=obs,
                       var=pd.DataFrame(index=[f"z{i}" for i in range(z.shape[1])]))
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, random_state=0)
    sc.tl.umap(adata, random_state=0)
    plot_umap(adata, ["batch", "cell_type"], output_path, wspace=0.3)
    return pd.DataFrame({"UMAP1": adata.obsm["X_umap"][:, 0],
                         "UMAP2": adata.obsm["X_umap"][:, 1],
                         "batch": obs["batch"].values,
                         "cell_type": obs["cell_type"].values,
                         "method": method}, index=latent.index)
