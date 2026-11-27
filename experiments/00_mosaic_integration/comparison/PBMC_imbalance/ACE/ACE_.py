
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
#!/usr/bin/env python
# coding: utf-8

# In[1]:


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


# In[2]:


import mudata as md

mdata = md.read(os.path.expanduser(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]).joinpath('experiments/00_mosaic_integration/comparison/PBMC_imbalance/data/data_hvg.h5mu'))))

print(mdata)


# In[3]:


ad_rna = mdata["rna"]
ad_atac = mdata["atac"]
ad_adt = mdata["protein"]

batches_rna = set(ad_rna.obs['batch'].unique())
batches_atac = set(ad_atac.obs['batch'].unique())
batches_adt = set(ad_adt.obs['batch'].unique())
batches_all = sorted(batches_rna | batches_atac | batches_adt)
batches_all


# In[4]:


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


# # Stage 1

# In[ ]:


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
    batch_size=256,
    epochs=100,
    lr=2e-4, 
    log_step=10, 
)


# In[ ]:


# stage1 inference
ad_integ = model.stage1_infer(
    modBatch_dict, useReps_dict, output_key='stage1_emb', 
    specify_mods_perBatch=[['rna', 'adt', 'atac']] * len(batches_all)
)
ad_integ.write("ACE/stage1_integ.h5ad")




# In[ ]:


imputed_data1 = model.impute(modBatch_dict, knn=20, verbose=True)

import pickle

with open("ACE/stage1_imp.pkl", "wb") as f:
    pickle.dump(imputed_data1, f)


# # Stage 2

# In[ ]:


model.stage2_fit(
    batch_size=256,
    epochs=10,
    lr=1.75e-4, 
    log_step=5, 
    obvious_be=True
)


# In[ ]:


ad_integ2 = model.stage2_infer(
    modBatch_dict, useReps_dict, output_key1='stage1_emb', output_key2='stage2_emb', 
    knn=2, mod_weights={'rna':1/3, 'adt':1/3, 'atac':1/3}
)

ad_integ2.write("ACE/stage2_integ.h5ad")




# In[ ]:


imputed_data2 = model.impute(modBatch_dict, knn=20, verbose=True)

import pickle

with open("ACE/stage2_imp.pkl", "wb") as f:
    pickle.dump(imputed_data2, f)

