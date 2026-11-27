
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
use_gpu = True  # set it to True to use GPU and False to use CPU
device = torch.device("cuda:0")
import mudata as md
mdata = md.read_h5mu(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "data/muto2021/data_hvg_norm.h5mu")))
batch_name, label_name = "batch", "cell_type"
model = MMAAVI(
    seed=SEED,
    dim_c=13,
    input_key="lsi_pca",
    net_key="net",
    balance_sample="max",
    num_workers=8,
    batch_key=batch_name,
    batch_size=256,
    disc_gradient_weight=50,
    drop_self_loop=False,
)
model.fit(mdata)

mdata.write(os.path.join(REP_DIR, 'mmAAVI.h5mu'))
# resultall.to_excel("/home/BA22001036/dataset1_partial_louvain.xlsx",index=False)

