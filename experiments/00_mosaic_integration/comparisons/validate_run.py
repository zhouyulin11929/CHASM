import argparse, json
from pathlib import Path
import numpy as np
import datasets as D
from latents import load_latent, load_mdata, load_metadata
p=argparse.ArgumentParser()
p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--rep',type=int,required=True)
a=p.parse_args()
z=load_latent(a.dataset,a.method,a.rep)
meta=load_metadata(load_mdata(a.dataset))
assert z.index.is_unique and len(z)>0 and z.shape[1]>0
assert np.isfinite(z.to_numpy()).all()
assert not len(z.index.difference(meta.index)), 'Unknown cell IDs'
result=dict(status='PASS',dataset=a.dataset,method=a.method,rep=a.rep,seed=D.seed_for(a.rep),
            source_cells=len(z),metadata_cells=len(meta),missing_cells=len(meta.index.difference(z.index)),
            dimensions=z.shape[1],duplicate_policy='all cell IDs must be unique')
print(result,flush=True)
(D.method_out_dir(a.dataset,a.method,a.rep)/'validation.json').write_text(json.dumps(result,indent=2))
