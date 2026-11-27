"""Compute common-eight scores directly from scIB outputs (no extra scaling)."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
AGGREGATE = ROOT / 'aggregate'
EXCLUDED_METHODS = set()
BIO_WEIGHT = 0.6
OUT = AGGREGATE / 'common8_bio60_batch40'
BIO = ['NMI_cluster/label', 'ARI_cluster/label', 'ASW_label', 'cLISI']
BATCH = ['ASW_label/batch', 'graph_conn', 'kBET', 'iLISI']

def write(name, rows, fields):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (AGGREGATE / 'metrics_raw.csv').open() as f:
        raw = list(csv.DictReader(f))
    rows = []
    groups = defaultdict(list)
    for r in raw:
        if r['method'] in EXCLUDED_METHODS:
            continue
        result = {k: r[k] for k in ['dataset', 'method', 'rep', 'training_seed', 'status', 'reason']}
        result.update(bio_score='', batch_score='', overall_score='')
        if r['status'] == 'complete':
            values = {k: float(r[k]) for k in BIO + BATCH}
            if not all((math.isfinite(v) for v in values.values())):
                raise ValueError(result)
            result['bio_score'] = statistics.mean((values[k] for k in BIO))
            result['batch_score'] = statistics.mean((values[k] for k in BATCH))
            result['overall_score'] = BIO_WEIGHT * result['bio_score'] + (1 - BIO_WEIGHT) * result['batch_score']
            groups[r['dataset'], r['method']].append(result)
        rows.append(result)
    fields = ['dataset', 'method', 'rep', 'training_seed', 'status', 'reason', 'bio_score', 'batch_score', 'overall_score']
    write('scores_per_rep.csv', rows, fields)
    summary = []
    for (ds, method), rs in groups.items():
        result = dict(dataset=ds, method=method, n_reps=len(rs))
        for key in ['bio_score', 'batch_score', 'overall_score']:
            vals = [r[key] for r in rs]
            result[key + '_mean'] = statistics.mean(vals)
            result[key + '_std'] = statistics.stdev(vals) if len(vals) > 1 else ''
        summary.append(result)
    summary.sort(key=lambda r: (r['dataset'], -r['overall_score_mean']))
    ranks = defaultdict(int)
    for r in summary:
        ranks[r['dataset']] += 1
        r['rank'] = ranks[r['dataset']]
    write('scores_mean_std.csv', summary, ['dataset', 'method', 'rank', 'n_reps', 'bio_score_mean', 'bio_score_std', 'batch_score_mean', 'batch_score_std', 'overall_score_mean', 'overall_score_std'])
    (OUT / 'definition.json').write_text(json.dumps(dict(bio=BIO, batch=BATCH, excluded_methods=sorted(EXCLUDED_METHODS), bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, normalization='none; use existing scIB metric values', missing='excluded; never filled with zero', std='sample standard deviation, ddof=1', complete_runs=sum((len(rs) for rs in groups.values()))), indent=2) + '\n')
    assert sum((len(rs) for rs in groups.values())) == sum((r['status'] == 'complete' and r['method'] not in EXCLUDED_METHODS for r in raw))
    if BIO_WEIGHT == 0.6:
        import shutil
        for name in ['scores_per_rep.csv', 'scores_mean_std.csv']:
            shutil.copy2(OUT / name, AGGREGATE / name)
        ready = [r for r in rows if r['status'] == 'complete']
        rank_rows = []
        paired = []
        datasets = sorted({r['dataset'] for r in ready})
        for ds in datasets:
            for rep in sorted({r['rep'] for r in ready if r['dataset'] == ds}):
                rr = [r for r in ready if r['dataset'] == ds and r['rep'] == rep]
                for r in sorted(rr, key=lambda r: -r['overall_score']):
                    rank_rows.append(dict(dataset=ds, rep=rep, method=r['method'], training_seed=r['training_seed'], overall_score=r['overall_score'], rank=1 + sum((x['overall_score'] > r['overall_score'] for x in rr)), n_methods=len(rr)))
            base = {r['rep']: r for r in ready if r['dataset'] == ds and r['method'] == 'CHASM'}
            for method in sorted({r['method'] for r in ready if r['dataset'] == ds} - {'CHASM'}):
                other = {r['rep']: r for r in ready if r['dataset'] == ds and r['method'] == method}
                common = sorted(base.keys() & other.keys())
                for metric in ['bio_score', 'batch_score', 'overall_score']:
                    diff = [base[r][metric] - other[r][metric] for r in common]
                    paired.append(dict(dataset=ds, method=method, metric=metric, n_pairs=len(diff), chasm_minus_method_mean=statistics.mean(diff), difference_std=statistics.stdev(diff) if len(diff) > 1 else '', chasm_wins=sum((x > 0 for x in diff)), ties=sum((x == 0 for x in diff))))
        for name, rr in [('ranks_per_rep.csv', rank_rows), ('paired_vs_CHASM.csv', paired)]:
            with (AGGREGATE / name).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
        scope = [dict(dataset=ds, bio=BIO, batch=BATCH, bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, excluded_methods=sorted(EXCLUDED_METHODS), all_available_complete=True) for ds in datasets]
        (AGGREGATE / 'aggregate_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
        report = dict(excluded_methods=sorted(EXCLUDED_METHODS), expected_runs=len(rows), completed_runs=len(ready), unavailable_runs=len(rows) - len(ready), raw_scoring_runs=len(raw), bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, status='PASS_WITH_MISSING_TRAINING_RUNS')
        (AGGREGATE / 'aggregation_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    for r in summary:
        print('{dataset:5} {rank} {method:9} n={n_reps} bio={bio_score_mean:.4f} batch={batch_score_mean:.4f} overall={overall_score_mean:.4f} +/- {overall_score_std:.4f}'.format(**r))
if __name__ == '__main__':
    main()
