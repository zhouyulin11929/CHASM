"""Compute common-eight diagonal integration scores from scIB outputs."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
AGGREGATE = ROOT / 'aggregate'
OUT = AGGREGATE / 'common8_bio60_batch40'
UNRANKED_METHODS = {'SCOT'}
BIO_WEIGHT = 0.6
BIO = ['NMI_cluster/label', 'ARI_cluster/label', 'ASW_label', 'cLISI']
BATCH = ['ASW_label/batch', 'graph_conn', 'kBET', 'iLISI']
DATASET_ORDER = ['MOP5b_diagonal', 'muto2021', 'triple']

def write(name, rows, fields):
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (AGGREGATE / 'metrics_raw.csv').open() as handle:
        raw = list(csv.DictReader(handle))
    rows = []
    groups = defaultdict(list)
    for raw_row in raw:
        result = {key: raw_row[key] for key in ['dataset', 'method', 'rep', 'training_seed', 'status', 'reason']}
        result.update(bio_score='', batch_score='', overall_score='')
        if raw_row['status'] == 'complete':
            values = {metric: float(raw_row[metric]) for metric in BIO + BATCH}
            if not all((math.isfinite(value) for value in values.values())):
                raise ValueError(result)
            result['bio_score'] = statistics.mean((values[metric] for metric in BIO))
            result['batch_score'] = statistics.mean((values[metric] for metric in BATCH))
            result['overall_score'] = BIO_WEIGHT * result['bio_score'] + (1 - BIO_WEIGHT) * result['batch_score']
            groups[raw_row['dataset'], raw_row['method']].append(result)
        rows.append(result)
    fields = ['dataset', 'method', 'rep', 'training_seed', 'status', 'reason', 'bio_score', 'batch_score', 'overall_score']
    write('scores_per_rep.csv', rows, fields)
    summary = []
    for (dataset, method), results in groups.items():
        result = dict(dataset=dataset, method=method, n_reps=len(results))
        for key in ['bio_score', 'batch_score', 'overall_score']:
            values = [item[key] for item in results]
            result[key + '_mean'] = statistics.mean(values)
            result[key + '_std'] = statistics.stdev(values) if len(values) > 1 else ''
        summary.append(result)
    dataset_position = {name: index for index, name in enumerate(DATASET_ORDER)}
    summary.sort(key=lambda row: (dataset_position[row['dataset']], row['method'] in UNRANKED_METHODS, -row['overall_score_mean']))
    ranks = defaultdict(int)
    for row in summary:
        if row['method'] in UNRANKED_METHODS:
            row['rank'] = ''
        else:
            ranks[row['dataset']] += 1
            row['rank'] = ranks[row['dataset']]
    write('scores_mean_std.csv', summary, ['dataset', 'method', 'rank', 'n_reps', 'bio_score_mean', 'bio_score_std', 'batch_score_mean', 'batch_score_std', 'overall_score_mean', 'overall_score_std'])
    complete_runs = sum((len(results) for results in groups.values()))
    definition = dict(bio=BIO, batch=BATCH, excluded_methods=[], unranked_methods=sorted(UNRANKED_METHODS), scot_policy='SCOT is included as one deterministic result per dataset, is not duplicated, and does not participate in repeat rankings.', bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, normalization='none; use existing scIB metric values', missing='excluded; never filled with zero', std='sample standard deviation, ddof=1', complete_runs=complete_runs)
    (OUT / 'definition.json').write_text(json.dumps(definition, indent=2) + '\n')
    assert complete_runs == sum((row['status'] == 'complete' for row in raw))
    for name in ['scores_per_rep.csv', 'scores_mean_std.csv']:
        (AGGREGATE / name).write_bytes((OUT / name).read_bytes())
    ready = [row for row in rows if row['status'] == 'complete']
    rank_rows = []
    paired = []
    for dataset in DATASET_ORDER:
        valid_dataset = [row for row in ready if row['dataset'] == dataset]
        if not valid_dataset:
            continue
        ranked_dataset = [row for row in valid_dataset if row['method'] not in UNRANKED_METHODS]
        for rep in sorted({row['rep'] for row in ranked_dataset}):
            repeated = [row for row in ranked_dataset if row['rep'] == rep]
            for row in sorted(repeated, key=lambda item: -item['overall_score']):
                rank_rows.append(dict(dataset=dataset, rep=rep, method=row['method'], training_seed=row['training_seed'], overall_score=row['overall_score'], rank=1 + sum((other['overall_score'] > row['overall_score'] for other in repeated)), n_methods=len(repeated)))
        baseline = {row['rep']: row for row in ranked_dataset if row['method'] == 'CHASM'}
        methods = sorted({row['method'] for row in ranked_dataset} - {'CHASM'} - UNRANKED_METHODS)
        for method in methods:
            other = {row['rep']: row for row in valid_dataset if row['method'] == method}
            common = sorted(baseline.keys() & other.keys())
            for metric in ['bio_score', 'batch_score', 'overall_score']:
                differences = [baseline[rep][metric] - other[rep][metric] for rep in common]
                paired.append(dict(dataset=dataset, method=method, metric=metric, n_pairs=len(differences), chasm_minus_method_mean=statistics.mean(differences), difference_std=statistics.stdev(differences) if len(differences) > 1 else '', chasm_wins=sum((difference > 0 for difference in differences)), ties=sum((difference == 0 for difference in differences))))
    write('ranks_per_rep.csv', rank_rows, ['dataset', 'rep', 'method', 'training_seed', 'overall_score', 'rank', 'n_methods'])
    (AGGREGATE / 'ranks_per_rep.csv').write_bytes((OUT / 'ranks_per_rep.csv').read_bytes())
    with (AGGREGATE / 'paired_vs_CHASM.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    scope = [dict(dataset=dataset, bio=BIO, batch=BATCH, bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, excluded_methods=[], unranked_methods=sorted(UNRANKED_METHODS), all_available_complete=True) for dataset in DATASET_ORDER]
    (AGGREGATE / 'aggregate_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
    unavailable_runs = len(rows) - len(ready)
    report = dict(excluded_methods=[], unranked_methods=sorted(UNRANKED_METHODS), expected_runs=len(rows), completed_runs=len(ready), unavailable_runs=unavailable_runs, raw_scoring_runs=len(raw), bio_weight=BIO_WEIGHT, batch_weight=1 - BIO_WEIGHT, status='PASS' if unavailable_runs == 0 else 'PASS_WITH_MISSING_RUNS')
    (AGGREGATE / 'aggregation_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    for row in summary:
        spread = f' +/- {row['overall_score_std']:.4f}' if row['overall_score_std'] != '' else ''
        print(f'{row['dataset']:16} {str(row['rank']):>2} {row['method']:9} n={row['n_reps']} bio={row['bio_score_mean']:.4f} batch={row['batch_score_mean']:.4f} overall={row['overall_score_mean']:.4f}{spread}')
if __name__ == '__main__':
    main()
