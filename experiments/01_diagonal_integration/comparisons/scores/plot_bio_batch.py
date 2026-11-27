"""Plot diagonal method means: biological conservation versus batch correction."""
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT = Path(__file__).resolve().parent
AGGREGATE = ROOT / 'aggregate' / 'common8_bio60_batch40'
DATASET_ORDER = ['MOP5b_diagonal', 'muto2021', 'triple']
COLORS = {'CHASM': '#D62728', 'GLUE': '#009E73', 'mmAAVI': '#0072B2', 'Palette': '#CC79A7', 'scMoMaT': '#9467E8', 'SCOT': '#E69F00'}
OFFSETS = {'MOP5b_diagonal': {'mmAAVI': (8, 10), 'CHASM': (-10, -14), 'scMoMaT': (-10, -9), 'Palette': (8, 8), 'GLUE': (8, -8), 'SCOT': (8, 8)}, 'muto2021': {'Palette': (-10, 8), 'CHASM': (-10, 10), 'GLUE': (-10, -10), 'mmAAVI': (8, 8), 'scMoMaT': (8, -8), 'SCOT': (8, 12)}, 'triple': {'CHASM': (-10, 10), 'GLUE': (8, 8), 'mmAAVI': (-8, 8), 'scMoMaT': (8, -10)}}

def axis_limits(selected, mean_key, sem_key):
    low = min((row[mean_key] - row[sem_key] for row in selected))
    high = max((row[mean_key] + row[sem_key] for row in selected))
    span = max(high - low, 0.03)
    return (max(0, low - 0.35 * span), min(1, high + 0.35 * span))

def main(top_n=None):
    figure_name = 'figures' if top_n is None else f'figures_top{top_n}'
    output = AGGREGATE / figure_name
    output.mkdir(parents=True, exist_ok=True)
    with (AGGREGATE / 'scores_mean_std.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    if top_n is not None:
        rows = [row for row in rows if row['method'] == 'SCOT' or (row['rank'] != '' and int(row['rank']) <= top_n)]
    source = []
    for row in rows:
        repeats = int(row['n_reps'])
        source.append(dict(dataset=row['dataset'], method=row['method'], rank=int(row['rank']) if row['rank'] != '' else '', n=repeats, bio_mean=float(row['bio_score_mean']), batch_mean=float(row['batch_score_mean']), overall_mean=float(row['overall_score_mean']), bio_sem=float(row['bio_score_std']) / math.sqrt(repeats) if row['bio_score_std'] != '' else 0, batch_sem=float(row['batch_score_std']) / math.sqrt(repeats) if row['batch_score_std'] != '' else 0))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})

    def panel(ax, dataset):
        selected = [row for row in source if row['dataset'] == dataset]
        for row in selected:
            method = row['method']
            color = COLORS[method]
            single_result = method == 'SCOT'
            ax.errorbar(row['bio_mean'], row['batch_mean'], xerr=row['bio_sem'], yerr=row['batch_sem'], fmt='D' if single_result else 'o', color=color, ecolor=color, markersize=7 if method == 'CHASM' else 6, markerfacecolor='white' if single_result else color, capsize=2, elinewidth=0.9, markeredgecolor='white', markeredgewidth=0.4, zorder=4)
            dx, dy = OFFSETS[dataset][method]
            ax.annotate(method + (' (n=1)' if single_result else ''), (row['bio_mean'], row['batch_mean']), xytext=(dx, dy), textcoords='offset points', ha='left' if dx > 0 else 'right', va='center', color=color, fontsize=10, fontweight='bold' if method == 'CHASM' else 'normal', zorder=5)
        ax.set(xlim=axis_limits(selected, 'bio_mean', 'bio_sem'), ylim=axis_limits(selected, 'batch_mean', 'batch_sem'), xlabel='Biological conservation', ylabel='Batch correction')
        ax.set_title(dataset, loc='left', fontweight='bold', fontsize=14, pad=12)
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(direction='out', length=3)
        ax.set_box_aspect(1)
        note = 'n = 5 repeats per method'
        if 'SCOT' in {row['method'] for row in selected}:
            note += '; SCOT: n = 1, unranked'
        if top_n is not None:
            note = f'Top {top_n} by overall score; n = 5'
            if 'SCOT' in {row['method'] for row in selected}:
                note += '; SCOT: n = 1, unranked'
        ax.text(0, 1.01, note, transform=ax.transAxes, fontsize=8, color='#666666')

    def save(fig, name):
        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(output / f'{name}.{extension}', dpi=220, bbox_inches='tight', facecolor='white')
    for dataset in DATASET_ORDER:
        fig, ax = plt.subplots(figsize=(6.6, 6.5))
        panel(ax, dataset)
        fig.text(0.5, 0.015, 'Points: mean across repeats; error bars: SEM', ha='center', fontsize=9, color='#555555')
        fig.subplots_adjust(bottom=0.13, top=0.9, left=0.14, right=0.95)
        save(fig, dataset + '_bio_batch')
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.5))
    for ax, dataset in zip(axes.flat, DATASET_ORDER):
        panel(ax, dataset)
    fig.subplots_adjust(hspace=0.38, wspace=0.27, bottom=0.09, top=0.94, left=0.09, right=0.97)
    scope = f'Top {top_n} per dataset + SCOT' if top_n is not None else 'All methods'
    fig.text(0.5, 0.025, f'{scope} | Each axis: mean of 4 metrics | Error bars: SEM across 5 training repeats', ha='center', fontsize=11, color='#555555')
    save(fig, 'all_datasets_bio_batch')
    plt.close(fig)
    with (output / 'plot_source.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source[0]))
        writer.writeheader()
        writer.writerows(source)
    title = 'all ranked methods' if top_n is None else f'the top {top_n} methods'
    (output / 'README.md').write_text(f'# Biological conservation versus batch correction\n\nStyle: Palette Fig. 2b. X: mean(NMI, ARI, ASW label, cLISI). Y: mean(ASW batch, graph connectivity, kBET, iLISI). Each point is a method mean across five training repeats; error bars are sample SD / sqrt(n). These repeats measure training variability, not independent biological replicates. The figure includes {title}. SCOT is shown as a hollow diamond using its one deterministic result per dataset and is not duplicated or ranked. Each panel uses its own axis limits. Scores use 0.6 biological + 0.4 batch weighting for ranking, while the plotted coordinates do not depend on that weighting. PNG, PDF and SVG are provided.\n')
    print(output)
if __name__ == '__main__':
    main()
