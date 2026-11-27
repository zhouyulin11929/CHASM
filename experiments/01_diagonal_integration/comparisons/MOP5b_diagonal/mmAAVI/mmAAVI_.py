
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])

# comparisons paired training seeds; mandatory launcher inputs
SEED = int(os.environ['REP_SEED'])
REP_DIR = os.environ['REP_DIR']
os.makedirs(REP_DIR, exist_ok=True)
import random
import numpy as np
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass
print('REP_SEED=', SEED, 'REP_DIR=', REP_DIR, flush=True)

import os
import os.path as osp
import logging
from argparse import ArgumentParser

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import anndata as ad
import scanpy as sc
import biothings_client as bc
from mudata import MuData
from scipy import sparse as sp
from tqdm import tqdm
from mmAAVI.genomic import Bed
from mmAAVI.preprocess import log1p_norm, lsi
import torch
from mmAAVI import MMAAVI
from mmAAVI.preprocess import merge_obs_from_all_modalities
use_gpu = True
device = torch.device("cuda:0")
import mudata as md

mdata = md.read_h5mu(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/legacy_data_hvg_norm.h5mu"))

# MOP5b 的 atac 里有少数全零细胞（100 个），其 lsi_pca 行会出现 NaN，
# 会把训练毒化（decoder 输出 NaN）。这里把 NaN/Inf 置 0 清洗掉。
for m in mdata.mod.keys():
    if "lsi_pca" in mdata.mod[m].obsm:
        arr = mdata.mod[m].obsm["lsi_pca"]
        if np.isnan(arr).any() or np.isinf(arr).any():
            arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            mdata.mod[m].obsm["lsi_pca"] = arr
            print(f"[{m}] lsi_pca cleaned")

# 注意：MOP5b 是配对的单细胞数据 —— atac 与 rna 存在 1 万多个共享 barcode 的匹配细胞
# （MuData 已合并为同一行）。mmAAVI 要求同一个细胞在不同模态下的 batch 值一致，
# 因此这里直接使用共享的 "batch" 列（不要按模态加前缀，否则同一细胞的值会冲突）。
# 计算 dim_c：全数据集唯一的 cell_type 数量（mmAAVI 无监督时需要手动给出）
cell_types = set()
for m in mdata.mod.keys():
    adatai = mdata.mod[m]
    if "cell_type" in adatai.obs:
        cell_types.update(adatai.obs["cell_type"].astype(str).unique())
dim_c = max(len(cell_types), 2)
print("num cell types:", dim_c)

model = MMAAVI(
    seed=SEED,
    dim_c=dim_c,
    input_key="lsi_pca",
    net_key="net",
    balance_sample="max",
    num_workers=8,
    batch_key="batch",
    batch_size=256,
    disc_gradient_weight=50,
    drop_self_loop=False,
)
model.fit(mdata)

mdata.write(os.path.join(REP_DIR, 'mmAAVI.h5mu'))
