#!/usr/bin/env python3
import gzip,json
from pathlib import Path
import h5py,mudata as md,pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[5]; EXP=ROOT/"experiments/04_imputation_external_transfer"; RAW=HERE/"raw"; PROC=HERE/"processed/all"
with h5py.File(RAW/"GSM9269865_RNA.h5") as h:
 g=h["matrix"]; report={"accession":"GSE309593","sample":"GSM9269865","title":"BMC02420-002 MM Pre-Treatment","rna_file_bytes":(RAW/"GSM9269865_RNA.h5").stat().st_size,"rna_cells":len(g["barcodes"]),"rna_features":len(g["features/name"])}
with gzip.open(RAW/"GSM9269865_ADT.csv.gz","rt") as f: report["adt_features"]=len(f.readline().rstrip().split(","))-1
q=md.read_h5mu(PROC/"query.h5mu")
report["prepared_query"]={m:{"cells":a.n_obs,"features":a.n_vars,"unique_cells":a.obs_names.is_unique,"unique_features":a.var_names.is_unique} for m,a in q.mod.items()}
report["paired_prepared_cells"]=q.mod["rna"].obs_names.equals(q.mod["protein"].obs_names)
report["methods"]={}
for method in ("CHASM", "scVAEIT"):
 paths=[EXP/"comparison/BMMC"/method/"GSE309593"/x for x in ("true_relative.csv","pred_relative.csv")]
 result={"exists":all(p.exists() for p in paths),"bytes":[p.stat().st_size if p.exists() else None for p in paths]}
 if result["exists"]:
  y=pd.read_csv(paths[0],index_col=0); p=pd.read_csv(paths[1],index_col=0)
  result.update(same_shape=y.shape==p.shape and y.index.equals(p.index) and y.columns.equals(p.columns),cells=len(y),proteins=y.shape[1],finite=bool(y.notna().all().all() and p.notna().all().all()))
 report["methods"][method]=result
for name in ("summary.csv","summary.png","summary.txt"):
 p=HERE/"processed"/name; report.setdefault("summary",{})[name]={"exists":p.exists(),"bytes":p.stat().st_size if p.exists() else None}
(PROC/"validation.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
