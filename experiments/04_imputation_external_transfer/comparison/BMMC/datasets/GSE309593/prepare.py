#!/usr/bin/env python3
"""Prepare GSE309593 paired RNA/ADT data for BMMC transfer."""
import re
from pathlib import Path
import anndata as ad, h5py, mudata as md, numpy as np, pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[6]; HERE=Path(__file__).resolve().parent; RAW=HERE/"raw"
def norm(x): return re.sub(r"[^A-Za-z0-9]","",re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])","",str(x),flags=re.I)).upper()
def read10x(path):
 with h5py.File(path) as h:
  g=h["matrix"]; fg=g["features"]
  cells=[x.decode() for x in g["barcodes"][:]]
  names=[x.decode() for x in fg["name"][:]]; types=[x.decode() for x in fg["feature_type"][:]]
  mat=sparse.csc_matrix((g["data"][:],g["indices"][:],g["indptr"][:]),shape=tuple(g["shape"][:])).T.tocsr()
  ag=h["ADT"]; px=sparse.csc_matrix((ag["data"][:],ag["indices"][:],ag["indptr"][:]),shape=tuple(ag["shape"][:])).T.tocsr()
  pf=pd.Index([x.decode() for x in ag["features/id"][:]])
 keep=np.asarray(types)=="Gene Expression"
 return mat[:,keep].tocsr(),pd.Index(cells),pd.Index(np.asarray(names)[keep]),px,pf
def maprna(ext,ref):
 e={}
 for i,x in enumerate(ext): e.setdefault(norm(x),[]).append(i)
 rc=pd.Series([norm(x) for x in ref]).value_counts()
 return [(j,e[norm(x)][0]) for j,x in enumerate(ref) if len(e.get(norm(x),[]))==1 and rc[norm(x)]==1]
def mapprotein(ext,ref,adata):
 aliases={}
 for feature,val in zip(ref,adata.var["alias"].astype(str)):
  for x in [feature.removeprefix("protein:"),*val.split(",")]: aliases.setdefault(norm(x),[]).append(feature)
 out=[]
 for i,x in enumerate(ext):
  ts=set(aliases.get(norm(x),[]))
  if len(ts)==1: out.append((i,next(iter(ts))))
 counts=pd.Series([x[1] for x in out]).value_counts()
 return [(i,t) for i,t in out if counts[t]==1]
def main():
 sample="GSM9269865"; ref=md.read_h5mu(ROOT/"data/BMMC/data_hvg.h5mu")
 rx,cells,genes,px,pf=read10x(RAW/f"{sample}_RNA.h5")
 rp=maprna(genes,ref.mod["rna"].var_names); pp=mapprotein(pf,ref.mod["protein"].var_names,ref.mod["protein"])
 ri,ei=zip(*rp); pi,pfout=zip(*pp); rfeatures=[ref.mod["rna"].var_names[i] for i in ri]
 rcounts=rx[:,ei].tocsr(); pcounts=px[:,pi].tocsr()
 q=md.MuData({"rna":ad.AnnData(rcounts,obs=pd.DataFrame(index=cells),var=pd.DataFrame(index=pd.Index(rfeatures))),"protein":ad.AnnData(pcounts,obs=pd.DataFrame(index=cells),var=pd.DataFrame(index=pd.Index(pfout)))})
 out=HERE/"processed/all"; out.mkdir(parents=True,exist_ok=True); q.write_h5mu(out/"query.h5mu",compression="gzip")
 np.savez_compressed(out/"query_rna.npz",cells=np.asarray(cells,dtype=str),reference_features=np.asarray(rfeatures,dtype=str),counts=rcounts.toarray().astype(np.float32))
 np.savez_compressed(out/"query_protein.npz",cells=np.asarray(cells,dtype=str),reference_features=np.asarray(pfout,dtype=str),counts=pcounts.toarray().astype(np.float32))
 print(f"{sample}: paired cells={len(cells)}, shared RNA={len(rp)}, shared ADT={len(pp)}",flush=True)
if __name__=="__main__": main()
