
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# ---- comparisons rep/seed protocol (auto-injected; see README.md) ----
import os as _rp_os
SEED = int(_rp_os.environ["REP_SEED"])
REP_DIR = _rp_os.environ["REP_DIR"]
_rp_os.makedirs(REP_DIR, exist_ok=True)
import random as _rp_random
import numpy as _rp_np
_rp_random.seed(SEED)
_rp_np.random.seed(SEED % 2**32)
try:
    import torch as _rp_torch
    _rp_torch.manual_seed(SEED)
    _rp_torch.cuda.manual_seed_all(SEED)
except Exception:
    pass
try:
    import tensorflow as _rp_tf
    _rp_tf.random.set_seed(SEED)
except Exception:
    pass
for _rp_pl_name in ("lightning.pytorch", "pytorch_lightning"):
    try:
        __import__(_rp_pl_name).seed_everything(SEED)
        break
    except Exception:
        continue
# ---- end comparisons seed/rep protocol ----

#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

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


# In[2]:


import mudata as md
import numpy as np
# 读取 h5mu 文件
#mdata = md.read_h5mu("C:/Users/70416/Desktop/新文章材料/llm/pbmc_llm_all.h5mu")
#mdata = md.read_h5mu("pbmc_all.h5mu")
mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/BMMC/data_hvg.h5mu")))
mdata


# In[3]:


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


# In[4]:


rna0 = mdata.mod["rna"].copy()
atac0 = mdata.mod["atac"].copy()
protein0 = mdata.mod["protein"].copy()

all_cells = mdata.obs_names

print(len(all_cells), rna0.shape, atac0.shape, protein0.shape)


# In[5]:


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


# In[6]:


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


# In[7]:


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

_batch_priority = ['rna', 'protein', 'atac']
def _comparisons_batch_covariate(all_cells):
    _mods = {"protein": protein0, "rna": rna0, "atac": atac0}
    _out = []
    for _c in all_cells:
        _b = "unknown"
        for _m in _batch_priority:
            _a = _mods[_m]
            if "batch" in _a.obs and _c in _a.obs_names:
                _b = str(_a.obs.loc[_c, "batch"])
                break
        _out.append(_b)
    return pd.Series(_out, index=all_cells)
batch_str = _comparisons_batch_covariate(all_cells)

batch_codes = pd.Categorical(batch_str).codes.astype(np.float32)
batches_cate = batch_codes.reshape(-1, 1).astype(np.float32)
batches_cont = None

print("batches_cate:", batches_cate.shape)

batch_codes = pd.Categorical(batch_str).codes.astype(np.float32)

# scVAEIT 需要二维 covariate
batches_cate = batch_codes.reshape(-1, 1).astype(np.float32)
batches_cont = None

print("batches_cate:", batches_cate.shape)


# In[9]:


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


# In[10]:


model = VAEIT(
    config,
    data_train,
    masks_tf,
    None,
    batches_cate,
    batches_cont
)


# In[11]:


import os
import shutil
from datetime import datetime

checkpoint_dir = os.path.join(REP_DIR, "checkpoints", "scvaeit_checkpoint_" + datetime.now().strftime("%Y%m%d_%H%M%S"))

os.makedirs(checkpoint_dir, exist_ok=True)

hist = model.train(
    batch_size=256,
    verbose=True,
    checkpoint_dir=checkpoint_dir,
    delete_existing=False
)


# In[12]:


# 提取细胞 latent representation
z_scvaeit = model.get_latent_z(
    batch_size_inference=512,
    training=True
)

print(z_scvaeit.shape)


# In[13]:
import pandas as pd

df = pd.DataFrame(z_scvaeit, index = all_cells)
df.to_csv(os.path.join(REP_DIR, "scVAEIT.csv"))
# np.save("../res/scVAEIT.npy", z_scvaeit)


# In[14]:


model.batches

