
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
use_gpu = True  # set it to True to use GPU and False to use CPU
device = torch.device("cuda:0")
import mudata as md
mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/PBMC2/data_hvg_norm.h5mu")))

model = MMAAVI(
    seed=SEED,
    # input_key="log1p_norm",   # the key of mudata.mod[xxx].obsm which will be fed into model
    # output_key=None,          # the key of mudata.mod[xxx].obsm which will be reconstracted, None means mudata.mod[xxx].X
    # batch_key="batch",        # the key of mudata.obs[xxx] which will be considered as batch indices
    # # sslabel_key="sslabel",  # the key of mudata.obs[xxx] which will be considered as semi-supervised label, np.NaN or NA will be considered as unlabeled.
    # net_key="net",  # the key of mudata.varp[xxx] which will be considered as guidance graph
    # dim_c=10,
    # num_workers=0,
    dim_c=8,
    input_key="log1p_norm",
    net_key="net",
    balance_sample="max",
    num_workers=4,
    #max_epochs=1,  # 修改训练轮数
)
model.fit(mdata)

mdata.write(os.path.join(REP_DIR, "mmAAVI.h5mu"))


