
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

mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/triple/data_hvg_norm.h5mu")))

# triple 的 batch 已经是模态级别的（b1-atac / b2-rna / b3-methy），无需修改。
# dim_c 取全局唯一的 cell type 数量。
if "cell_type" in mdata.obs:
    dim_c = mdata.obs["cell_type"].nunique()
    print("num cell types:", dim_c)
else:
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
    distributions={"rna": "nb", "atac": "nb", "met": "normal"},
)
model.fit(mdata)

mdata.write(os.path.join(REP_DIR, 'mmAAVI.h5mu'))
