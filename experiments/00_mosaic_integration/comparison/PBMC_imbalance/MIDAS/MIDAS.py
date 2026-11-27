import mudata as md
import numpy as np
import os

mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('experiments/00_mosaic_integration/comparison/PBMC_imbalance/data/data_hvg.h5mu'))))

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import mudata as mu

from scmidas.model import MIDAS
from scmidas.config import load_config

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr

def to_dense(X):
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X)


def use_layer_matrix(adata, layer="y"):
    if layer is not None and layer in adata.layers:
        X = adata.layers[layer]
    else:
        X = adata.X
    return to_dense(X).astype(np.float32)


def evaluate_matrix(Y_true, Y_pred, name="prediction"):
    rmse = np.sqrt(mean_squared_error(Y_true, Y_pred))
    mae = mean_absolute_error(Y_true, Y_pred)

    feature_corr = []
    for j in range(Y_true.shape[1]):
        if np.std(Y_true[:, j]) > 0 and np.std(Y_pred[:, j]) > 0:
            feature_corr.append(pearsonr(Y_true[:, j], Y_pred[:, j])[0])
        else:
            feature_corr.append(np.nan)

    cell_corr = []
    for i in range(Y_true.shape[0]):
        if np.std(Y_true[i, :]) > 0 and np.std(Y_pred[i, :]) > 0:
            cell_corr.append(pearsonr(Y_true[i, :], Y_pred[i, :])[0])
        else:
            cell_corr.append(np.nan)

    print(name)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("Mean protein Pearson:", np.nanmean(feature_corr))
    print("Mean cell Pearson:", np.nanmean(cell_corr))

    return {
        "rmse": rmse,
        "mae": mae,
        "mean_protein_pearson": np.nanmean(feature_corr),
        "mean_cell_pearson": np.nanmean(cell_corr),
        "protein_corr": feature_corr,
        "cell_corr": cell_corr,
    }

rna0 = mdata.mod["rna"].copy()
atac0 = mdata.mod["atac"].copy()
protein0 = mdata.mod["protein"].copy()

all_cells = atac0.obs_names.append(rna0.obs_names).unique()

print("all cells:", len(all_cells))
print("rna cells:", rna0.n_obs)
print("atac cells:", atac0.n_obs)
print("protein cells:", protein0.n_obs)

def make_full_adata(source_adata, all_cells, layer="y", modality_name="rna"):
    X_src = use_layer_matrix(source_adata, layer=layer)

    X_full = np.zeros((len(all_cells), source_adata.n_vars), dtype=np.float32)

    common = all_cells.intersection(source_adata.obs_names)
    idx_full = pd.Index(all_cells).get_indexer(common)
    idx_src = source_adata.obs_names.get_indexer(common)

    X_full[idx_full, :] = X_src[idx_src, :]

    obs = pd.DataFrame(index=all_cells)
    obs["batch"] = "missing"
    obs["cell_type"] = "missing"
    obs[f"{modality_name}_observed"] = False

    for col in ["batch", "cell_type"]:
        if col in source_adata.obs:
            obs.loc[common, col] = source_adata.obs.loc[common, col].astype(str).values

    obs.loc[common, f"{modality_name}_observed"] = True

    new_adata = ad.AnnData(
        X=X_full,
        obs=obs,
        var=source_adata.var.copy()
    )

    return new_adata

# =========================
# 1. 构造 full adata
# =========================
rna_full = make_full_adata(
    rna0,
    all_cells,
    layer="y",
    modality_name="rna"
)

atac_full = make_full_adata(
    atac0,
    all_cells,
    layer="y",
    modality_name="atac"
)

adt_full = make_full_adata(
    protein0,
    all_cells,
    layer="y",
    modality_name="adt"
)


# =========================
# 3. 写入三个 full adata
# =========================
for adata_full in [rna_full, atac_full, adt_full]:
    adata_full.obs["batch"] = protein0.obs["batch"]
    adata_full.obs["cell_type"] = protein0.obs["cell_type"]

atac_full.var["chrom"] = atac_full.var["chrom"].astype(str)

chrom_order = [
    "chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8", "chr9",
    "chr10", "chr11", "chr12", "chr13", "chr14", "chr15", "chr16",
    "chr17", "chr18", "chr19", "chr20", "chr21", "chr22", "chrX", "chrY"
]

existing_chroms = [c for c in chrom_order if c in atac_full.var["chrom"].unique()]
other_chroms = sorted(set(atac_full.var["chrom"].unique()) - set(existing_chroms))
chroms = existing_chroms + other_chroms

ordered_peaks = []
atac_dims_by_chrom = []

for chrom in chroms:
    peaks = atac_full.var_names[atac_full.var["chrom"] == chrom].tolist()
    if len(peaks) > 0:
        ordered_peaks.extend(peaks)
        atac_dims_by_chrom.append(len(peaks))

atac_full = atac_full[:, ordered_peaks].copy()

print("ATAC blocks:", len(atac_dims_by_chrom))
print("Total ATAC peaks:", sum(atac_dims_by_chrom))
print("ATAC n_vars:", atac_full.n_vars)

mdata_mosaic = mu.MuData({
    "rna": rna_full,
    "atac": atac_full,
    "adt": adt_full
})

mdata_mosaic.update()

print(mdata_mosaic)
print(mdata_mosaic.mod["rna"].shape)
print(mdata_mosaic.mod["atac"].shape)
print(mdata_mosaic.mod["adt"].shape)

rna_full.obs["batch"] = rna_full.obs["batch"].astype(str)
atac_full.obs["batch"] = atac_full.obs["batch"].astype(str)
adt_full.obs["batch"] = adt_full.obs["batch"].astype(str)

train_cells = adt_full.obs_names.copy()
test_cells = pd.Index([])

print("No ADT masking is applied.")
print("train:", len(train_cells))
print("test:", len(test_cells))

mdata_mosaic_masked = mu.MuData({
    "rna": rna_full.copy(),
    "atac": atac_full.copy(),
    "adt": adt_full.copy()
})

mdata_mosaic_masked.update()

print(mdata_mosaic_masked)

dims_x = {
    "rna": [rna_full.n_vars],
    "atac": atac_dims_by_chrom,
    "adt": [adt_full.n_vars],
}

configs = load_config()

configs["num_workers"] = 0
configs["persistent_workers"] = False
configs["pin_memory"] = False

if "prefetch_factor" in configs:
    configs["prefetch_factor"] = None

MIDAS.setup_mudata(
    mdata_mosaic_masked,
    batch_key="batch",
    dims_x=dims_x
)

model = MIDAS(
    mdata_mosaic_masked,
    configs=configs,
    batch_size=128
)

model.train(
    max_epochs=300,
    accelerator="gpu",
    logger=False
)

z = model.get_latent_representation(mdata_mosaic_masked)

import pandas as pd
df = pd.DataFrame(z, index = mdata_mosaic_masked.obs_names)
df.to_csv("MIDAS/MIDAS.csv")
# np.save("../res/MIDAS.npy", z)


