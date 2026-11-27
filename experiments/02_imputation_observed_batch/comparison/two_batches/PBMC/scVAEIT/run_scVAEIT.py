
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "16")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "4")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import mudata as mu
import tensorflow as tf

from scVAEIT import VAEIT

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr

physical_devices = tf.config.list_physical_devices("GPU")
if len(physical_devices) > 0:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Loop through every device to apply the rule globally
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print(e)

print(tf.__version__)
print(physical_devices)

import os
import mudata as md
import numpy as np
mdata = md.read_h5mu(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC/data_hvg.h5mu')))

batch_masks = ['batch_1', 'batch_3']

rna0 = mdata.mod["rna"].copy()
atac0 = mdata.mod["atac"].copy()
protein0 = mdata.mod["protein"].copy()

protein0_bak = protein0.copy()

all_cells = protein0.obs_names

mask = protein0.obs['batch'].isin(batch_masks)
protein0 = protein0[~mask, ].copy()

print(len(all_cells), rna0.shape, atac0.shape, protein0.shape)

def to_dense(X):
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X)


def get_X(adata, layer="y"):
    if layer is not None and layer in adata.layers:
        X = adata.layers[layer]
    else:
        X = adata.X
    return to_dense(X).astype(np.float32)

def make_full_matrix(source_adata, all_cells, layer="y"):
    X_src = get_X(source_adata, layer)

    X_full = np.zeros((len(all_cells), source_adata.n_vars), dtype=np.float32)

    common = all_cells.intersection(source_adata.obs_names)
    idx_full = pd.Index(all_cells).get_indexer(common)
    idx_src = source_adata.obs_names.get_indexer(common)

    X_full[idx_full, :] = X_src[idx_src, :]

    observed = np.zeros(len(all_cells), dtype=bool)
    observed[idx_full] = True

    return X_full, observed


# 1. 先构造三个 full matrix
X_rna, rna_observed = make_full_matrix(rna0, all_cells, layer="y")
X_atac, atac_observed = make_full_matrix(atac0, all_cells, layer="y")
X_protein, protein_observed = make_full_matrix(protein0, all_cells, layer="y")

# 2. 合并成 data_raw
data_raw = np.concatenate(
    [X_rna, X_atac, X_protein],
    axis=1
).astype(np.float32)

# 3. 记录每个 block 的维度
dim_rna = X_rna.shape[1]
dim_atac = X_atac.shape[1]
dim_protein = X_protein.shape[1]

dim_input_arr = np.array([dim_rna, dim_atac, dim_protein])
dim_block = dim_input_arr.copy()

# 4. 记录每个 block 的起止位置
start_rna = 0
end_rna = dim_rna

start_atac = end_rna
end_atac = start_atac + dim_atac

start_protein = end_atac
end_protein = start_protein + dim_protein

print("X_rna:", X_rna.shape)
print("X_atac:", X_atac.shape)
print("X_protein:", X_protein.shape)

print("data_raw:", data_raw.shape)
print("dim_input_arr:", dim_input_arr)
print("RNA block:", start_rna, end_rna)
print("ATAC block:", start_atac, end_atac)
print("Protein block:", start_protein, end_protein)

print("observed:")
print("RNA:", rna_observed.sum())
print("ATAC:", atac_observed.sum())
print("Protein:", protein_observed.sum())


import numpy as np
import pandas as pd
import tensorflow as tf

# 1. 构建原始 mask
# -1 表示缺失
#  0 表示观测到
masks = -np.ones_like(data_raw, dtype=np.float32)

# RNA observed
masks[rna_observed, start_rna:end_rna] = 0.0

# ATAC observed
masks[atac_observed, start_atac:end_atac] = 0.0

# Protein observed
masks[protein_observed, start_protein:end_protein] = 0.0

# 2. 不再额外遮蔽 test protein
data_train = data_raw.copy()
data_train[masks == -1] = 0.0

masks_tf = tf.convert_to_tensor(masks, dtype=tf.float32)

print("data:", data_train.shape)
print("masks:", masks.shape)
print("missing rate:", np.mean(masks == -1))

# 3. batch covariate
# global_obs = pd.concat(
#     [
#         atac0.obs[["batch", "cell_type"]],
#         rna0.obs[["batch", "cell_type"]],
#     ],
#     axis=0
# ).loc[all_cells].copy()

# batch_str = global_obs["batch"].astype(str)

batch_str = protein0_bak.obs['batch']

batch_codes = pd.Categorical(batch_str).codes.astype(np.float32)
batches_cate = batch_codes.reshape(-1, 1).astype(np.float32)
batches_cont = None

print("batches_cate:", batches_cate.shape)

batch_codes = pd.Categorical(batch_str).codes.astype(np.float32)

# scVAEIT 需要二维 covariate
batches_cate = batch_codes.reshape(-1, 1).astype(np.float32)
batches_cont = None

print("batches_cate:", batches_cate.shape)


config = {
    "dim_input_arr": dim_input_arr,

    "dim_block": dim_block,
    "dist_block": ["NB", "NB", "NB"],

    "dim_block_enc": np.array([128, 128, 64]),
    "dim_block_dec": np.array([128, 128, 64]),
    "dim_block_embed": np.array([128, 128, 64]),

    "dimensions": [128, 64],
    "dim_latent": 32,

    "beta_unobs": 0.9,
    "beta_modal": np.array([0.30, 0.30, 0.40]),

    "p_feat": 0.5,
}


model = VAEIT(
    config,
    data_train,
    masks_tf,
    None,
    batches_cate,
    batches_cont
)


import os
import shutil
from datetime import datetime

checkpoint_dir = "scvaeit_checkpoint_" + datetime.now().strftime("%Y%m%d_%H%M%S")

os.makedirs(checkpoint_dir, exist_ok=True)

hist = model.train(
    batch_size=256,
    verbose=True,
    checkpoint_dir=checkpoint_dir,
    delete_existing=False
)


denoised_data = model.get_denoised_data()
batch_all = mdata.mod['protein'].obs['batch'].unique()
mask = mdata.mod['protein'].obs['batch'].isin(batch_masks)

protein_imp = denoised_data[mask, start_protein:end_protein]

idx = mdata.mod['protein'].obs_names[mask]

df = pd.DataFrame(protein_imp, index = idx)
df.columns = ['protein_' + str(x) for x in df.columns]
df.to_csv('scVAEIT/pred_scVAEIT.csv')


