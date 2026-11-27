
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

# -*- coding: utf-8 -*-
"""Prepare Palette diagonal inputs for muto2021.
Outputs (into res/palette_in/):
  rna_hvg.npz/.txt    rna counts at HVG (genes x rna_cells), rna_cells.txt
  ga_co.npz/.txt      atac gene-activity at co_genes (co x atac_cells), atac_cells.txt, co_genes.txt
  atac_lsi.npz        atac LSI embedding (49 dims x atac_cells), dims = SVD[,2:51] per tutorial
  rna_norm_co.npz     rna log-normalized at co_genes (co x rna_cells)
"""
import numpy as np, mudata as md, scipy.sparse as sp
from scipy.sparse import csr_matrix, load_npz, save_npz
from collections import defaultdict
from intervaltree import IntervalTree

m=md.read_h5mu(str(__import__("pathlib").Path(__import__("os").environ["MOSAIC_ROOT"]) / "experiments/01_diagonal_integration/comparisons/MOP5b_diagonal/data_hvg.h5mu"))
out=os.path.join(REP_DIR, 'palette_in')
import os; os.makedirs(out, exist_ok=True)
mods=list(m.mod.keys()); i_atac=mods.index('atac'); i_rna=mods.index('rna')
atac=m.mod['atac']; rna=m.mod['rna']

# ---- gene activity via coordinate overlap (Signac GeneActivity default: upstream=2000, downstream=0)
def to_gr(var):
    chrom=var['chrom'].astype(str).values; st=var['chromStart'].values.astype(float); en=var['chromEnd'].values.astype(float)
    return [(i,c,int(s),int(e)) for i,(c,s,e) in enumerate(zip(chrom,st,en)) if c not in ('','.') and not np.isnan(s) and not np.isnan(e)]
peaks=to_gr(atac.var); genes=to_gr(rna.var)
strand={}
if 'strand' in rna.var.columns:
    st_=rna.var['strand'].astype(str).values
    for i,c in enumerate(rna.var['chrom'].astype(str).values):
        if c!='.': strand[i]=st_[i]
tree=defaultdict(IntervalTree)
for (i,c,s,e) in peaks: tree[c].addi(s,e+1,i)
co=defaultdict(list)
for (gi,c,s,e) in genes:
    lo,hi = (s, e+2000) if strand.get(gi)=='-' else (s-2000, e)
    for ov in tree[c].overlap(lo,hi):
        co[gi].append((ov.data, 1))
gi_list=sorted(co.keys())
gi2idx={g:i for i,g in enumerate(gi_list)}
rows=[];cols=[];vals=[]
for gi, olist in co.items():
    for (p,_) in olist:
        rows.append(gi2idx[gi]); cols.append(p); vals.append(1.0)
W=csr_matrix((vals,(rows,cols)), shape=(len(gi_list), len(peaks)))
# gene activity (co_genes x atac_cells)
gaX = (W @ atac.X.T).tocsr()
# keep only co_genes with activity>0
keep=np.asarray(gaX.sum(1)).ravel()>0
gi_list=np.array(rna.var_names)[np.array(gi_list)]
gaX=gaX[keep]
co_names=list(gi_list[keep])
# normalize gene activity (Seurat NormalizeData = log1p(cpm))
def lognorm(spm, scale=10000):
    r=spm.copy().astype(np.float64)
    rs=np.asarray(r.sum(1)).ravel(); rs[rs<=0]=1
    r=sp.diags(scale/rs)@r
    r.data=np.log1p(r.data); r.eliminate_zeros(); return r.tocsr()
ga_norm=lognorm(gaX)
# rna HVG counts (genes x cells)
rna_hvg = rna.X.T.copy()  # genes x cells
rna_raw = rna_hvg.tocsr().astype(np.float64)
# rna normalized (tutorial: rna_obj NormalizeData then take data[co_gene,])
rna_norm_all = lognorm(rna_raw)
# restrict rna to co_names, align order
rna_order={g:i for i,g in enumerate(rna.var_names)}
idx=np.array([rna_order[g] for g in co_names])
rna_hvg_co = rna_raw[idx]
rna_norm_co = rna_norm_all[idx]

# ATAC LSI (tf-idf + TruncatedSVD) per tutorial (RunTFIDF + RunSVD)
X=atac.X.tocsr().astype(np.float64)
tf = X.multiply(1/(np.asarray(X.sum(1)).ravel()+1e-9)[:,None])
df=np.asarray((X>0).sum(0)).ravel()
idf=np.log((1+X.shape[0])/(1+df))+1.0
tfidf=tf.multiply(idf)
from sklearn.decomposition import TruncatedSVD
svd=TruncatedSVD(n_components=50, random_state=SEED)
lsi=svd.fit_transform(tfidf)
lsi_keep=lsi[:,1:50].T  # dims x atac_cells (49 dims)

np.save(f'{out}/rna_hvg_full.npy', np.asarray(rna_raw.todense()))
np.save(f'{out}/ga_co.npy', np.asarray(ga_norm.todense()))
np.save(f'{out}/rna_hvg_co.npy', np.asarray(rna_hvg_co.todense()))
np.save(f'{out}/rna_norm_co.npy', np.asarray(rna_norm_co.todense()))
np.save(f'{out}/atac_lsi.npy', lsi_keep)
with open(f'{out}/co_genes.txt','w') as f: f.write('\n'.join(co_names))
with open(f'{out}/rna_genes.txt','w') as f: f.write('\n'.join(rna.var_names))
with open(f'{out}/rna_cells.txt','w') as f: f.write('\n'.join(rna.obs_names))
with open(f'{out}/atac_cells.txt','w') as f: f.write('\n'.join(atac.obs_names))
print('co_genes:',len(co_names),'rna_cells:',rna.n_obs,'atac_cells:',atac.n_obs,'lsi',lsi_keep.shape)
