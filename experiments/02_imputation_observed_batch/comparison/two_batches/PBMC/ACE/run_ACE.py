
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import numpy as np
import scanpy as sc
import pandas as pd
import seaborn as sns
import scipy.sparse as sps
import scipy.io as sio
import os
import sys
import math
from os.path import join

import os
import mudata as mu

mdata = mu.read(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('data/PBMC/data_hvg.h5mu')))

batch_masks = ['batch_1', 'batch_3']

ad_rna = mdata.mod["rna"]
ad_atac = mdata.mod["atac"]
ad_adt = mdata.mod["protein"]

mask = ad_adt.obs['batch'].isin(batch_masks)
ad_adt = ad_adt[~mask, :].copy()
rna_impute = ad_rna[ad_rna.obs['batch'].isin(batch_masks), :].copy()
atac_impute = ad_atac[ad_atac.obs['batch'].isin(batch_masks), :].copy()

batches_rna = set(ad_rna.obs['batch'].unique())
batches_atac = set(ad_atac.obs['batch'].unique())
batches_adt = set(ad_adt.obs['batch'].unique())
batches_all = sorted(batches_rna | batches_atac | batches_adt)
batches_all

rna_list = []
atac_list = []
adt_list = []

for batch in batches_all:
    if batch in batches_rna:
        rna_list += [ad_rna[ad_rna.obs["batch"] == batch].copy()]
    else:
        rna_list += [None]
    
    if batch in batches_atac:
        atac_list += [ad_atac[ad_atac.obs["batch"] == batch].copy()]
    else:
        atac_list += [None]
    
    if batch in batches_adt:
        adt_list += [ad_adt[ad_adt.obs["batch"] == batch].copy()]
    else:
        adt_list += [None]

modBatch_dict = {
    "rna": rna_list,
    "adt": adt_list,
    "atac": atac_list,
}

useReps_dict = {
    'rna': 'X',
    'adt': 'X',
    'atac': 'X'
}
np.array(list(modBatch_dict.keys()))

from ACE.ace import ACE

T = 0.1
model = ACE(
    modBatch_dict=modBatch_dict,  
    useReps_dict=useReps_dict,  
    batch_key='batch', 
    layers_dims = {'rna': [1024, 512], 'adt':[512, 2048], 'atac':[1024, 512]}, # consistent across all experiments
    dropout_rates = {'rna':[0.2, 0.2], 'adt':[0.2, 0.2],  'atac':[0.2, 0.2]},  # consistent across all experiments
    T=math.log(1./T), T_learnable=False, log_dir='ACE',
    n_latent1=40, n_latent2=256, seed=1234, 
    num_workers=0  # have to set 0 in jupyter notebook, otherwise reporting: https://github.com/jupyter/nbconvert/issues/1066
)

model.stage1_fit(
    batch_size=512,
    epochs=100,
    lr=2e-4, 
    log_step=10, 
)

ad_integ = model.stage1_infer(
    modBatch_dict, useReps_dict, output_key='stage1_emb', 
    specify_mods_perBatch=[['rna', 'adt', 'atac']] * len(batches_all)
)
imputed_data1 = model.impute(modBatch_dict, knn=20, verbose=True)

protein_imp_b1 = imputed_data1['adt'][0]
protein_imp_b3 = imputed_data1['adt'][2]

idx_b1 = rna_impute[rna_impute.obs['batch'] == 'batch_1'].obs_names
idx_b3 = atac_impute[atac_impute.obs['batch'] == 'batch_3'].obs_names

df1 = pd.DataFrame(np.vstack([protein_imp_b1, protein_imp_b3]), index = idx_b1.append(idx_b3))
df1.columns = ['protein_' + str(x) for x in df1.columns]

df1.to_csv('ACE/pred_ACE.csv')


