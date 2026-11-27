"""Discover and summarize method/dataset prediction pairs for external transfer."""
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from scipy import sparse

EXP = Path(__file__).resolve().parent.parent
ROOT = EXP.parents[1]

METHODS = ('CHASM', 'scVAEIT', 'reference_mean')


def correlations(x, y, axis):
    xc = x - x.mean(axis=axis, keepdims=True)
    yc = y - y.mean(axis=axis, keepdims=True)
    numerator = np.sum(xc * yc, axis=axis)
    denominator = np.sqrt(np.sum(xc**2, axis=axis) * np.sum(yc**2, axis=axis))
    values = np.full(numerator.shape, np.nan, dtype=np.float64)
    nonconstant = (np.ptp(x, axis=axis) > 1e-12) & (np.ptp(y, axis=axis) > 1e-12)
    np.divide(numerator, denominator, out=values,
              where=(denominator > 1e-12) & nonconstant)
    return values[np.isfinite(values)]


def score_arrays(x, y):
    keep = x.sum(axis=1) > 0
    x, y = x[keep], y[keep]
    return {'n_cells': len(x), 'n_proteins': x.shape[1],
            'cell': correlations(x, y, 1), 'feature': correlations(x, y, 0),
            'rmse': float(np.sqrt(np.mean((x-y)**2))),
            'mae': float(np.mean(np.abs(x-y)))}


def mean_or_nan(values):
    return float(np.mean(values)) if len(values) else float('nan')


def median_or_nan(values):
    return float(np.median(values)) if len(values) else float('nan')


def reference_mean(tissue, features, n_cells):
    reference = md.read_h5mu(ROOT / 'data' / tissue / 'data_hvg.h5mu')
    protein = reference.mod['protein']
    positions = protein.var_names.get_indexer(features)
    if (positions < 0).any():
        raise ValueError(f'Missing reference protein features: {np.asarray(features)[positions < 0][:5]}')
    block = protein.X[:, positions]
    block = block.toarray() if sparse.issparse(block) else np.asarray(block)
    totals = block.sum(axis=1, keepdims=True)
    relative = block / np.maximum(totals, 1.0)
    relative = relative[totals[:, 0] > 0]
    if not len(relative):
        raise ValueError(f'No nonzero protein cells in {tissue} reference')
    return np.broadcast_to(relative.mean(axis=0), (n_cells, len(features))).copy()


def summarize(task):
    names = sorted({'/'.join(p.parent.relative_to(task / method).parts)
                    for method in METHODS
                    for p in (task / method).rglob('pred_relative.csv')})
    rows = []
    missing = []
    for name in names:
        truth = None
        predictions = {}
        for method in METHODS:
            folder = task / method / Path(name)
            paths = [folder / 'true_relative.csv', folder / 'pred_relative.csv']
            if not all(p.is_file() for p in paths):
                if any(p.is_file() for p in paths):
                    raise ValueError(f'Incomplete prediction pair: {folder}')
                if method != 'reference_mean':
                    missing.append(f'{name}/{method}')
                continue
            target, prediction = [pd.read_csv(p, index_col=0) for p in paths]
            if (not target.index.is_unique or not target.columns.is_unique
                    or not target.index.equals(prediction.index)
                    or not target.columns.equals(prediction.columns)):
                raise ValueError(f'Misaligned or duplicate axes: {folder}')
            if not np.isfinite(target.to_numpy()).all() or not np.isfinite(prediction.to_numpy()).all():
                raise ValueError(f'Nonfinite values: {folder}')
            if truth is not None:
                if (not truth.index.equals(target.index) or not truth.columns.equals(target.columns)
                        or not np.allclose(truth.to_numpy(), target.to_numpy(), rtol=1e-6, atol=1e-8)):
                    raise ValueError(f'Methods use different query truth: {folder}')
            else:
                truth = target
            predictions[method] = prediction.to_numpy(dtype=float)
        if truth is None:
            continue
        x = truth.to_numpy(dtype=float)
        if 'reference_mean' not in predictions:
            predictions['reference_mean'] = reference_mean(task.name, truth.columns.astype(str).tolist(), len(truth))
        for method, y in predictions.items():
            result = score_arrays(x, y)
            rows.append(dict(dataset=name, method=method, n_cells=result['n_cells'],
                             n_features=result['n_proteins'],
                             mean_cell_pearson=mean_or_nan(result['cell']),
                             median_cell_pearson=median_or_nan(result['cell']),
                             mean_feature_pearson=mean_or_nan(result['feature']),
                             valid_cell_correlations=len(result['cell']),
                             valid_feature_correlations=len(result['feature']),
                             relative_rmse=result['rmse'], relative_mae=result['mae']))
    if not rows:
        raise ValueError(f'No completed predictions in {task}')
    out = task / 'summary'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'comparison_summary.csv', index=False)
    lines = [f'# {task.name} 外部数据对比', '',
             '基于已保存的预测；不重新训练。仅评估真值蛋白总量大于零的细胞，常量向量的相关性不计入均值。',
             'reference_mean 为训练参考在共享面板上的平均相对丰度；若没有已保存的预测，则在汇总时计算。', '',
             '| 数据集 | 方法 | 细胞 | 蛋白 | Cell Pearson | Protein Pearson | RMSE | MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['n_cells']} | {row['n_features']} | {row['mean_cell_pearson']:.4f} | {row['mean_feature_pearson']:.4f} | {row['relative_rmse']:.5f} | {row['relative_mae']:.5f} |")
    if missing:
        lines.extend(['', '尚无预测（未纳入）：' + ', '.join(missing)])
    (out / 'comparison_report.md').write_text('\n'.join(lines) + '\n')
    print(f'{task.name}: {len(rows)} rows -> {out / "comparison_summary.csv"}', flush=True)
