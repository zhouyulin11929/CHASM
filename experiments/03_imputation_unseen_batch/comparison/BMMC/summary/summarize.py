#!/usr/bin/env python
"""Summarize CHASM, scVAEIT, and training-set relative-mean baseline."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import mudata as md
from scipy import sparse

parser=argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["PBMC","BMMC","HSPC"], default=Path(__file__).resolve().parents[1].name)
args=parser.parse_args()
TASK=Path(__file__).resolve().parents[2]/args.dataset
ROOT=Path(__file__).resolve().parents[5]
DATASET=args.dataset
HOLDOUT={"PBMC":"batch_1", "BMMC":"s1d1_cite", "HSPC":"donor_13176_cite"}[DATASET]
chasm=TASK/"CHASM"
scvaeit=TASK/"scVAEIT"
truth=pd.read_csv(chasm/"true_relative.csv",index_col=0)
chasm_pred=pd.read_csv(chasm/"pred_relative.csv",index_col=0)
protein_features=truth.columns
scvaeit_truth=pd.read_csv(scvaeit/"true_relative.csv",index_col=0)
scvaeit_pred=pd.read_csv(scvaeit/"pred_relative.csv",index_col=0)
assert truth.index.equals(chasm_pred.index) and truth.columns.equals(chasm_pred.columns)
assert truth.index.equals(scvaeit_truth.index) and truth.columns.equals(scvaeit_truth.columns) and np.allclose(truth.to_numpy(), scvaeit_truth.to_numpy(), rtol=1e-6, atol=1e-7, equal_nan=True)
assert truth.index.equals(scvaeit_pred.index) and truth.columns.equals(scvaeit_pred.columns)
valid=truth.sum(axis=1)>0
truth=truth.loc[valid]

def metrics(method,pred):
    pred=pred.loc[truth.index,truth.columns].to_numpy(dtype=float)
    true=truth.to_numpy(dtype=float)
    cell=[]
    for x,y in zip(true,pred):
        cell.append(pearsonr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan)
    feature=[]
    for x,y in zip(true.T,pred.T):
        feature.append(pearsonr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan)
    return {"dataset":DATASET,"method":method,"n_cells":len(true),"n_features":true.shape[1],
            "mean_cell_pearson":float(np.nanmean(cell)),"median_cell_pearson":float(np.nanmedian(cell)),
            "mean_feature_pearson":float(np.nanmean(feature)) if np.isfinite(feature).any() else float("nan"),
            "valid_cell_correlations":int(np.isfinite(cell).sum()),
            "valid_feature_correlations":int(np.isfinite(feature).sum()),
            "relative_rmse":float(np.sqrt(np.mean((true-pred)**2))),
            "relative_mae":float(np.mean(np.abs(true-pred))),"epochs":300,
            "holdout":HOLDOUT}

rows=[metrics("CHASM",chasm_pred),metrics("scVAEIT",scvaeit_pred)]
data=md.read_h5mu(ROOT/"data"/DATASET/"data_hvg.h5mu")
protein=data.mod["protein"]
ids=protein.obs_names[protein.obs["batch"].astype(str).to_numpy()!=HOLDOUT]
block=protein[ids,protein_features].X
block=block.toarray() if sparse.issparse(block) else np.asarray(block)
relative=block/np.maximum(block.sum(axis=1,keepdims=True),1)
relative=relative[block.sum(axis=1)>0]
mean_prediction=np.broadcast_to(relative.mean(axis=0),(len(truth),len(protein_features)))
baseline=pd.DataFrame(mean_prediction,index=truth.index,columns=protein_features)
rows.append(metrics("reference_mean",baseline))
out=TASK/"summary"/"comparison_summary.csv"
pd.DataFrame(rows).to_csv(out,index=False)
ref_metrics=[]
for cell,value in zip(truth.index, [pearsonr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
                                    for a,b in zip(truth.to_numpy(),mean_prediction)]):
    ref_metrics.append({"cell":cell,"pearson":value})
pd.DataFrame(ref_metrics).to_csv(TASK/"summary"/"reference_mean_cell_pearson.csv",index=False)
print(out)
