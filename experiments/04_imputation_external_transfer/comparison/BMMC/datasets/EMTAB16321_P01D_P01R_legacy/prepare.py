#!/usr/bin/env python3
"""Prepare paired AML diagnosis/relapse queries from E-MTAB-16321."""
import json,re
from pathlib import Path
import anndata as ad,h5py,mudata as md,numpy as np,pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[6]; HERE=Path(__file__).resolve().parent; RAW=HERE/"raw"
SAMPLES=("P01D","P01R")
def norm(x): return re.sub(r"[^A-Za-z0-9]","",re.sub(r"^(protein:|rna:|HU[._]|HUMAN[._]|ADT[._])","",str(x),flags=re.I)).upper()
def read10x(path):
 with h5py.File(path) as h:
  g=h["matrix"]; fg=g["features"]
  cells=[x.decode() if isinstance(x,bytes) else str(x) for x in g["barcodes"][:]]
  names=[x.decode() if isinstance(x,bytes) else str(x) for x in fg["name"][:]]
  types=[x.decode() if isinstance(x,bytes) else str(x) for x in fg["feature_type"][:]]
  mat=sparse.csc_matrix((g["data"][:],g["indices"][:],g["indptr"][:]),shape=tuple(g["shape"][:])).T.tocsr()
 rna=np.asarray(types)=="Gene Expression"; prot=np.asarray(types)=="Antibody Capture"
 return mat[:,rna].tocsr(),pd.Index(cells),pd.Index(np.asarray(names)[rna]),mat[:,prot].tocsr(),pd.Index(np.asarray(names)[prot])
def map_rna(ext,ref):
 positions={}
 for i,f in enumerate(ext): positions.setdefault(norm(f),[]).append(i)
 counts=pd.Series([norm(f) for f in ref]).value_counts()
 return [(j,positions[norm(f)][0]) for j,f in enumerate(ref) if counts[norm(f)]==1 and len(positions.get(norm(f),[]))==1]
def map_protein(ext,ref,refdata):
 aliases={}
 for feature,value in zip(ref,refdata.var["alias"].astype(str)):
  for name in [feature.removeprefix("protein:"),*value.split(",")]: aliases.setdefault(norm(name),[]).append(feature)
 mapped=[]
 for i,name in enumerate(ext):
  targets=set(aliases.get(norm(name),[]))
  if len(targets)==1: mapped.append((i,next(iter(targets))))
 counts=pd.Series([x[1] for x in mapped]).value_counts()
 return [(i,target) for i,target in mapped if counts[target]==1]
def main():
 ref=md.read_h5mu(ROOT/"data/BMMC/data_hvg.h5mu")
 sdrf=pd.read_csv(RAW/"E-MTAB-16321.sdrf.txt",sep="\t",dtype=str).fillna("")
 for sample in SAMPLES:
  path=RAW/f"{sample}_filtered_feature_bc_matrix.h5"
  rx,cells,genes,px,pfeatures=read10x(path)
  rp=map_rna(genes,ref.mod["rna"].var_names); pp=map_protein(pfeatures,ref.mod["protein"].var_names,ref.mod["protein"])
  if not rp or not pp: raise ValueError(f"No mapped RNA or ADT features in {sample}")
  ri,ei=zip(*rp); pi,pout=zip(*pp)
  rfeatures=[ref.mod["rna"].var_names[i] for i in ri]
  rc=rx[:,ei].tocsr(); pc=px[:,pi].tocsr(); cells=pd.Index([sample+":"+x for x in cells])
  q=md.MuData({"rna":ad.AnnData(rc,obs=pd.DataFrame(index=cells),var=pd.DataFrame(index=pd.Index(rfeatures))),"protein":ad.AnnData(pc,obs=pd.DataFrame(index=cells),var=pd.DataFrame(index=pd.Index(pout)))})
  out=HERE/"processed"/sample; out.mkdir(parents=True,exist_ok=True)
  q.write_h5mu(out/"query.h5mu",compression="gzip")
  np.savez_compressed(out/"query_rna.npz",cells=np.asarray(cells,dtype=str),reference_features=np.asarray(rfeatures,dtype=str),counts=rc.toarray().astype(np.float32))
  np.savez_compressed(out/"query_protein.npz",cells=np.asarray(cells,dtype=str),reference_features=np.asarray(pout,dtype=str),counts=pc.toarray().astype(np.float32))
  meta=sdrf[sdrf["Derived Array Data File"]==f"{sample}_raw_feature_bc_matrix.h5"].iloc[0]
  details={"sample":sample,"individual":meta.get("Characteristics[individual]",""),"patient_id":meta.get("Characteristics[uhn patient id]",""),"disease":meta.get("Characteristics[disease]",""),"disease_staging":meta.get("Factor Value[disease staging]",""),"filtered_matrix":path.name,"cells":len(cells),"shared_rna_features":len(rp),"shared_protein_features":len(pp)}
  (out/"metadata.json").write_text(json.dumps(details,indent=2))
  print(sample,"cells",len(cells),"shared RNA",len(rp),"shared proteins",len(pp),flush=True)
if __name__=="__main__": main()
