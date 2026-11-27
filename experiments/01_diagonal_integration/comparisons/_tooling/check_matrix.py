import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import datasets as D
rows=[]
for d in D.MATRIX:
    for r in D.REPS:
        for m in D.methods(d, r):
            p=D.method_out_dir(d,m,r)
            ec=(p/'exit_code').read_text().strip() if (p/'exit_code').exists() else None
            status='PASS' if D.run_complete(d,m,r) else ('FAILED' if ec is not None else ('STARTED' if (p/'training.log').exists() else 'PENDING'))
            rows.append(dict(dataset=d,method=m,rep=r,seed=D.seed_for(r),status=status,exit_code=ec))
counts={s:sum(r['status']==s for r in rows) for s in ['PASS','FAILED','STARTED','PENDING']}
print(json.dumps(dict(expected=len(rows),counts=counts,failures=[r for r in rows if r['status']=='FAILED']),indent=2))
