"""Palette Fig. 2b style: method means and SEM across available training repeats."""
import csv, json, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'aggregate' / 'common8_bio60_batch40' / 'figures_top5'
OUT.mkdir(parents=True, exist_ok=True)
with (ROOT / 'aggregate' / 'common8_bio60_batch40' / 'scores_mean_std.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if int(r['rank']) <= 5]
assert len(rows) == 20
COLORS = {'CHASM': '#D62728', 'mmAAVI': '#0072B2', 'MIDAS': '#54213F', 'Palette': '#CC79A7', 'StabMap': '#6E7D32', 'ACE': '#56B4E9', 'scMoMaT': '#9467E8', 'scVAEIT': '#E69F00'}
OFFSETS = {'BMMC': {'CHASM': (8, 12), 'mmAAVI': (-8, -15), 'MIDAS': (8, 8), 'Palette': (-8, -14), 'ACE': (-9, 8), 'scMoMaT': (8, 8), 'StabMap': (8, -9), 'scVAEIT': (-8, -13)}, 'HSPC': {'CHASM': (-8, 12), 'mmAAVI': (-8, -12), 'MIDAS': (-8, 5), 'StabMap': (-8, -12), 'ACE': (-8, 8), 'scMoMaT': (8, 7), 'scVAEIT': (8, 7)}, 'PBMC': {'CHASM': (-8, 12), 'mmAAVI': (-8, 10), 'MIDAS': (8, -14), 'Palette': (-8, 8), 'scMoMaT': (8, 8), 'StabMap': (8, 8), 'ACE': (-8, 8), 'scVAEIT': (8, -12)}, 'PBMC2': {'CHASM': (8, 8), 'mmAAVI': (8, 8), 'MIDAS': (8, -13), 'Palette': (8, 8), 'StabMap': (8, 8), 'ACE': (-8, 10), 'scVAEIT': (8, -13), 'scMoMaT': (-8, 9)}}
OFFSETS['BMMC'].update({'mmAAVI': (-12, 22), 'ACE': (-12, -3), 'Palette': (8, -13)})
OFFSETS['PBMC2']['scMoMaT'] = (8, 12)
OFFSETS['HSPC']['CHASM'] = (10, 12)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
source = []
for r in rows:
    n = int(r['n_reps'])
    source.append(dict(dataset=r['dataset'], method=r['method'], n=n, bio_mean=float(r['bio_score_mean']), batch_mean=float(r['batch_score_mean']), bio_sem=float(r['bio_score_std']) / math.sqrt(n), batch_sem=float(r['batch_score_std']) / math.sqrt(n)))

def panel(ax, ds):
    for r in source:
        if r['dataset'] != ds:
            continue
        m = r['method']
        x = r['bio_mean']
        y = r['batch_mean']
        color = COLORS[m]
        ax.errorbar(x, y, xerr=r['bio_sem'], yerr=r['batch_sem'], fmt='o', color=color, ecolor=color, markersize=7 if m == 'CHASM' else 6, capsize=2, elinewidth=0.9, markeredgecolor='white', markeredgewidth=0.4, zorder=4)
        dx, dy = OFFSETS[ds][m]
        ax.annotate(m, (x, y), xytext=(dx, dy), textcoords='offset points', ha='left' if dx > 0 else 'right', va='center', color=color, fontsize=10, fontweight='bold' if m == 'CHASM' else 'normal', zorder=5)
    selected = [r for r in source if r['dataset'] == ds]

    def limits(mean, sem):
        low = min((r[mean] - r[sem] for r in selected))
        high = max((r[mean] + r[sem] for r in selected))
        span = max(high - low, 0.03)
        return (max(0, low - 0.3 * span), min(1, high + 0.3 * span))
    ax.set(xlim=limits('bio_mean', 'bio_sem'), ylim=limits('batch_mean', 'batch_sem'), xlabel='Biological conservation', ylabel='Batch correction')
    ax.set_title(ds, loc='left', fontweight='bold', fontsize=14, pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(direction='out', length=3)
    ax.set_box_aspect(1)
    note = 'Top 5 by overall score (bio:batch = 0.6:0.4); n = 5'
    ax.text(0, 1.01, note, transform=ax.transAxes, fontsize=8, color='#666666')

def save(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / (name + '.' + ext), dpi=220, bbox_inches='tight', facecolor='white')
for ds in ['BMMC', 'HSPC', 'PBMC', 'PBMC2']:
    fig, ax = plt.subplots(figsize=(6.6, 6.5))
    panel(ax, ds)
    fig.text(0.5, 0.015, 'Points: mean across repeats; error bars: SEM', ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(bottom=0.13, top=0.9, left=0.14, right=0.95)
    save(fig, ds + '_bio_batch')
    plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(13.2, 12.5))
for ax, ds in zip(axes.flat, ['BMMC', 'HSPC', 'PBMC', 'PBMC2']):
    panel(ax, ds)
fig.subplots_adjust(hspace=0.38, wspace=0.27, bottom=0.09, top=0.94, left=0.09, right=0.97)
fig.text(0.5, 0.025, 'Top 5 per dataset (0.6:0.4) | Each axis: mean of 4 metrics | Error bars: SEM across 5 training repeats', ha='center', fontsize=11, color='#555555')
save(fig, 'all_datasets_bio_batch')
plt.close(fig)
with (OUT / 'plot_source.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(source[0]))
    w.writeheader()
    w.writerows(source)
(OUT / 'README.md').write_text('# Biological conservation versus batch correction\n\nStyle: Palette Fig. 2b. X: mean(NMI, ARI, ASW label, cLISI). Y: mean(ASW batch, graph connectivity, kBET, iLISI). Each dot is a method mean across available training repeats; error bars are sample SD / sqrt(n). These repeats measure training variability, not independent biological replicates. Each panel uses independent axis limits based on its points and SEM, with padding. Only the top five methods per dataset by mean overall score (0.6 biological + 0.4 batch) are included. Each included method has five repeats. Coordinates do not depend on the bio:batch weighting. PNG, PDF and SVG provided.\n')
print(OUT)
