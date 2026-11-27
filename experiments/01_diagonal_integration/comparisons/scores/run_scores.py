#!/usr/bin/env python3
"""Prepare and score repeated native embeddings with classic scIB 1.1.7."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
COMPARISONS = HERE.parent
ROOT = COMPARISONS.parents[2]
sys.path.insert(0, str(COMPARISONS))
sys.path.insert(0, str(ROOT / 'experiments/common'))
BIO = ['NMI_cluster/label', 'ARI_cluster/label', 'ASW_label',
       'isolated_label_F1', 'isolated_label_silhouette', 'cLISI']
BATCH = ['ASW_label/batch', 'graph_conn', 'kBET', 'iLISI']
NA = {
    'PCR_batch': 'No valid pre-integration common representation across all modality combinations.',
    'cell_cycle_conservation': 'No RNA/cell-cycle covariates available for all modality-specific cells.',
    'hvg_overlap': 'Methods share latent outputs, not corrected gene-space expression.',
    'trajectory': 'No independent common pseudotime/root annotation.',
}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    tmp.replace(path)


def prepare(dataset):
    import numpy as np
    import pandas as pd
    import score_config as ds
    from latents import load_mdata
    from score_io import load_latent
    from integration_helpers import load_metadata
    out = HERE / 'inputs' / dataset
    out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(load_mdata(dataset))
    meta.index = meta.index.astype(str)
    assert meta.index.is_unique
    assert set(['batch', 'cell_type']).issubset(meta.columns)
    for col in ['batch', 'cell_type']:
        assert not meta[col].isna().any()
        assert not meta[col].astype(str).isin(['nan', 'None', 'unknown', '']).any()
    original_ids = meta.index
    ids = original_ids
    coverage = []
    ready = []
    for method, rep in ds.runs(dataset):
        source = ds.method_out_dir(dataset, method, rep) / ds.METHOD_OUTFILES[method]
        rec = dict(dataset=dataset, method=method, rep=rep, training_seed=ds.seed_for(rep), source=str(source))
        ec = source.parent / 'exit_code'
        rec['exit_code'] = ec.read_text().strip() if ec.exists() else None
        rec['source_kind'] = 'comparisons_single_rep1' if method == 'SCOT' else 'paired_seed_training'
        rec['independent_repetitions'] = 1
        rec['training_seed'] = ds.seed_for(rep)
        if not ds.run_complete(dataset, method, rep):
            rec.update(status='unavailable', reason='Training output missing or run has nonzero exit code.')
            coverage.append(rec)
            continue
        z = load_latent(dataset, method, rep)
        z.index = z.index.astype(str)
        assert z.index.is_unique, (dataset, method, rep, 'duplicate IDs')
        assert not len(z.index.difference(original_ids)), (dataset, method, rep, 'unknown IDs')
        x = z.to_numpy(dtype=np.float64)
        assert x.ndim == 2 and x.shape[1] > 0 and np.isfinite(x).all()
        ids = ids.intersection(z.index, sort=False)
        # Temporary arrays are realigned after the common cell set is fixed.
        np.save(out / f'{method}_rep{rep}.npy', x)
        pd.Series(z.index).to_csv(out / f'{method}_rep{rep}_ids.csv', index=False, header=False)
        st = source.stat()
        rec.update(status='ready', n_source_cells=len(z), dimensions=x.shape[1],
                   source_size=st.st_size, source_mtime_ns=st.st_mtime_ns)
        coverage.append(rec)
        ready.append((method, rep))
    assert len(ids), 'No common cells'
    meta.loc[ids, ['batch', 'cell_type']].to_csv(out / 'obs.csv')
    pd.Series(original_ids.difference(ids), name='cell_id').to_csv(out / 'excluded_cells.csv', index=False)
    for method, rep in ready:
        p = out / f'{method}_rep{rep}.npy'
        source_ids = pd.Index(pd.read_csv(out / f'{method}_rep{rep}_ids.csv', header=None, dtype=str)[0])
        x = np.load(p)
        np.save(p, x[source_ids.get_indexer(ids)])
    for rec in coverage:
        if rec['status'] == 'ready':
            p = out / f"{rec['method']}_rep{rec['rep']}.npy"
            rec['n_evaluation_cells'] = len(ids)
            rec['input_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    dump(out / 'coverage.json', coverage)
    dump(out / 'cell_scope.json', dict(dataset=dataset, label_policy='original unmerged',
         original_cells=len(original_ids), common_cells=len(ids), excluded_cells=len(original_ids)-len(ids),
         policy='Intersection of all available methods across all five reps, preserving metadata order.',
         obs_sha256=hashlib.sha256((out / 'obs.csv').read_bytes()).hexdigest()))
    print('PREPARED', dataset, len(ids), 'cells;', len(ready), 'runs', flush=True)


def evaluate(dataset, method, rep):
    import numpy as np
    import pandas as pd
    import anndata as ad
    import scanpy as sc
    import scib
    from scipy import sparse
    import rpy2.robjects as ro
    import score_config as ds
    out = HERE / 'results' / dataset / f'rep{rep}' / method
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / 'metrics.json'
        inp = HERE / 'inputs' / dataset
        cov = next(r for r in json.loads((inp/'coverage.json').read_text()) if r['method']==method and r['rep']==rep)
        if path.exists():
            cached = json.loads(path.read_text())
            assert cached['input_sha256'] == cov['input_sha256'], 'Input changed; archive prior results first'
            if cached.get('status') == 'complete':
                return
        x = np.load(inp / f'{method}_rep{rep}.npy')
        obs = pd.read_csv(inp / 'obs.csv', index_col=0, dtype=str)
        for col in ['batch', 'cell_type']:
            obs[col] = obs[col].astype('category')
        assert len(obs) == len(x) and np.isfinite(x).all()
        np.random.seed(0)
        ro.r('set.seed(0)')
        a = ad.AnnData(X=sparse.csr_matrix((len(x), 0)), obs=obs)
        a.obsm['X_emb'] = x
        result = dict(dataset=dataset, method=method, rep=rep, training_seed=ds.seed_for(rep),
                      evaluation_seed=0, n_cells=len(x), n_dimensions=x.shape[1], scib_version=scib.__version__,
                      label_policy='original unmerged', input_sha256=cov['input_sha256'],
                      kbet_input_type='embed', kbet_base_neighbors=50, metrics={}, errors={},
                      not_applicable=NA, status='running')
        if path.exists():
            previous = json.loads(path.read_text())
            assert previous['input_sha256'] == result['input_sha256'], 'Input changed; archive prior results first'
            result['metrics'] = previous['metrics']
        dump(path, result)

        def measure(name, fn):
            if name in result['metrics']:
                return
            start = time.time()
            try:
                val = float(fn())
                result['metrics'][name] = dict(value=val, seconds=time.time()-start,
                                              status='ok' if np.isfinite(val) else 'undefined')
                print(dataset, rep, method, name, val, time.time()-start, flush=True)
            except Exception as e:
                result['errors'][name] = dict(error=repr(e), traceback=traceback.format_exc())
                print('ERROR', dataset, rep, method, name, repr(e), flush=True)
            dump(path, result)

        sc.pp.neighbors(a, n_neighbors=15, use_rep='X_emb', random_state=0)
        try:
            res, _, allres = scib.metrics.cluster_optimal_resolution(
                a, label_key='cell_type', cluster_key='cluster', use_rep='X_emb',
                force=True, verbose=False, return_all=True, random_state=0)
            allres.to_csv(out/'cluster_resolution.csv', index=False)
            result['optimal_resolution'] = res
            measure('NMI_cluster/label', lambda: scib.metrics.nmi(a, cluster_key='cluster', label_key='cell_type'))
            measure('ARI_cluster/label', lambda: scib.metrics.ari(a, cluster_key='cluster', label_key='cell_type'))
        except Exception as e:
            result['errors']['clustering'] = dict(error=repr(e), traceback=traceback.format_exc())
        measure('ASW_label', lambda: scib.metrics.silhouette(a, label_key='cell_type', embed='X_emb'))
        measure('ASW_label/batch', lambda: scib.metrics.silhouette_batch(a, batch_key='batch', label_key='cell_type', embed='X_emb', return_all=False, verbose=False))
        measure('isolated_label_F1', lambda: scib.metrics.isolated_labels_f1(a, label_key='cell_type', batch_key='batch', embed='X_emb', cluster_key='cluster', verbose=False))
        measure('isolated_label_silhouette', lambda: scib.metrics.isolated_labels_asw(a, label_key='cell_type', batch_key='batch', embed='X_emb', verbose=False))
        measure('graph_conn', lambda: scib.metrics.graph_connectivity(a, label_key='cell_type'))
        # LISI precedes kBET so the original 15-neighbor graph cannot be replaced by kBET.
        measure('iLISI', lambda: scib.metrics.ilisi_graph(a, batch_key='batch', type_='knn', subsample=100, scale=True, n_cores=4, verbose=False))
        measure('cLISI', lambda: scib.metrics.clisi_graph(a, label_key='cell_type', type_='knn', subsample=100, scale=True, n_cores=4, verbose=False))
        measure('kBET', lambda: scib.metrics.kBET(a, batch_key='batch', label_key='cell_type', type_='embed', embed='X_emb', scaled=True, verbose=False))
        result['status'] = 'complete' if len(result['metrics']) == 10 and not result['errors'] else 'complete_with_errors'
        dump(path, result)


def summarize():
    import numpy as np
    import pandas as pd
    aggregate = HERE/'aggregate'
    aggregate.mkdir(parents=True, exist_ok=True)
    rows, detail, coverage = [], [], []
    for p in sorted((HERE/'inputs').glob('*/coverage.json')):
        coverage.extend(json.loads(p.read_text()))
    for c in coverage:
        path = HERE/'results'/c['dataset']/f"rep{c['rep']}"/c['method']/'metrics.json'
        row = {k:c[k] for k in ['dataset', 'rep', 'method', 'training_seed']}
        row.update(status=c['status'], reason=c.get('reason', ''))
        if path.exists():
            r = json.loads(path.read_text())
            row.update({k:r[k] for k in ['status', 'n_cells', 'n_dimensions']})
            for metric in BIO+BATCH:
                d = r['metrics'].get(metric, {})
                row[metric] = d.get('value', np.nan)
                detail.append(dict(**{k:row[k] for k in ['dataset','rep','method']}, metric=metric,
                                   status=d.get('status','error' if metric in r['errors'] else 'pending'),
                                   value=d.get('value',np.nan), error=r['errors'].get(metric)))
        for metric, reason in NA.items():
            row[metric] = np.nan
            detail.append(dict(**{k:row[k] for k in ['dataset','rep','method']}, metric=metric,
                               status='not_applicable', reason=reason))
        rows.append(row)
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(aggregate/'metrics_raw.csv', index=False)
    pd.DataFrame(coverage).to_csv(aggregate/'input_manifest.csv', index=False)
    pd.DataFrame(detail).to_csv(aggregate/'metric_status.csv', index=False)
    output, scopes = [], []
    for dataset, sub in t.groupby('dataset'):
        usable = sub[sub.status.ne('unavailable')]
        # One fixed applicable metric set for every method and every rep of a dataset.
        complete = len(usable)>0 and usable.status.eq('complete').all()
        bio = [m for m in BIO if m in usable and usable[m].notna().all()]
        batch = [m for m in BATCH if m in usable and usable[m].notna().all()]
        scopes.append(dict(dataset=dataset, all_available_complete=bool(complete), bio=bio, batch=batch))
        if not complete or len(batch)!=4 or not bio:
            continue
        s = usable.copy()
        s['bio_conservation'] = s[bio].mean(axis=1)
        s['batch_correction'] = s[batch].mean(axis=1)
        s['overall'] = .6*s.bio_conservation + .4*s.batch_correction
        s['rank'] = s.groupby('rep').overall.rank(ascending=False, method='min')
        s['n_methods'] = s.groupby('rep').method.transform('count')
        s.loc[s.method.eq('SCOT'), ['rank','n_methods']] = np.nan
        output.append(s)
    dump(aggregate/'aggregate_scope.json', scopes)
    if output:
        s = pd.concat(output).sort_values(['dataset','rep','rank'])
        s.to_csv(aggregate/'scores_per_rep.csv', index=False)
        score_cols = BIO+BATCH+['bio_conservation','batch_correction','overall','rank']
        agg = s.groupby(['dataset','method'])[score_cols].agg(['count','mean','std'])
        agg.columns = ['_'.join(c) for c in agg.columns]
        agg.reset_index().to_csv(aggregate/'scores_mean_std.csv', index=False)
        s[['dataset','rep','method','training_seed','overall','rank','n_methods']].to_csv(aggregate/'ranks_per_rep.csv', index=False)
        paired = []
        for dataset, group in s.groupby('dataset'):
            base = group[group.method=='CHASM'].set_index('rep')
            for method, g in group[(group.method!='CHASM') & (group.method!='SCOT')].groupby('method'):
                other = g.set_index('rep')
                common = base.index.intersection(other.index)
                for metric in ['bio_conservation','batch_correction','overall']:
                    diff = base.loc[common,metric]-other.loc[common,metric]
                    paired.append(dict(dataset=dataset,method=method,metric=metric,n_pairs=len(diff),
                                       chasm_minus_method_mean=diff.mean(),difference_std=diff.std(),
                                       chasm_wins=int((diff>0).sum()),ties=int((diff==0).sum())))
        pd.DataFrame(paired).to_csv(aggregate/'paired_vs_CHASM.csv', index=False)
    unexpected = [r for r in rows if r['status'] not in ['complete','unavailable']]
    errors = [r for r in rows if r['status']=='complete_with_errors']
    import score_config as ds
    expected = ds.expected_runs()
    validation = dict(expected_runs=expected, inventoried_runs=len(rows),
                      available_runs=sum(c['status']=='ready' for c in coverage),
                      completed_runs=sum(r['status']=='complete' for r in rows),
                      unavailable_runs=[r for r in rows if r['status']=='unavailable'],
                      error_runs=len(errors), pending_runs=len(unexpected),
                      status='PASS_WITH_MISSING_TRAINING_RUNS' if len(rows)==expected and not unexpected else 'INCOMPLETE')
    if len(rows)==expected and not unexpected and not validation['unavailable_runs']:
        validation['status']='PASS'
    for r in rows:
        if r['status']=='complete':
            for m in BIO+BATCH:
                v=r[m]
                assert not np.isfinite(v) or (-1-1e-6 if m=='ARI_cluster/label' else -1e-6)<=v<=1+1e-6
    dump(aggregate/'validation.json', validation)
    print('SUMMARY', {k:v for k,v in validation.items() if k!='unavailable_runs'}, flush=True)


def run(workers):
    import score_config as ds
    for name in ['inputs','results','logs']:
        (HERE/name).mkdir(exist_ok=True)
    aggregate = HERE/'aggregate'
    aggregate.mkdir(exist_ok=True)
    versions = {p:importlib.metadata.version(p) for p in ['scib','scanpy','numpy','pandas','anndata','mudata','rpy2','anndata2ri','scipy','scikit-learn']}
    dump(aggregate/'environment.json', dict(python=sys.executable, versions=versions,
         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    tasks=[]
    for dataset in ds.DATA_PATHS:
        if not (HERE/'inputs'/dataset/'coverage.json').exists():
            prepare(dataset)
        for c in json.loads((HERE/'inputs'/dataset/'coverage.json').read_text()):
            if c['status']=='ready':
                tasks.append((dataset,c['method'],c['rep']))
    def work(task):
        dataset,method,rep=task
        with (HERE/'logs'/f'{dataset}_rep{rep}_{method}.log').open('a') as log:
            p=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'evaluate',
                              '--dataset',dataset,'--method',method,'--rep',str(rep)],
                             cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        return dict(dataset=dataset,method=method,rep=rep,returncode=p.returncode)
    state=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(work,t) for t in tasks]
        for f in concurrent.futures.as_completed(futures):
            r=f.result();state.append(r)
            dump(HERE/'run_status.json',state)
            print('FINISHED',r,flush=True)
            summarize()
    summarize()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['prepare','evaluate','run','summarize'])
    ap.add_argument('--dataset');ap.add_argument('--method');ap.add_argument('--rep',type=int)
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    if args.task=='prepare':prepare(args.dataset)
    elif args.task=='evaluate':evaluate(args.dataset,args.method,args.rep)
    elif args.task=='summarize':summarize()
    else:
        envdir=Path(sys.executable).resolve().parents[1]
        os.environ.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',
                          NUMBA_NUM_THREADS='8',R_HOME=str(envdir/'lib/R'),
                          R_LIBS_USER=str(envdir/'lib/R/library'))
        os.environ['PATH']=str(envdir/'bin')+os.pathsep+os.environ.get('PATH','')
        with (HERE/'dispatch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args.workers)
