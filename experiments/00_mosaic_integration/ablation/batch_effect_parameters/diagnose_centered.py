"""Diagnose existing PBMC affine batch contrasts; no model fitting. Run on gpu."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

HERE=Path(__file__).resolve().parent
BASE=HERE/'PBMC'
PRIOR=BASE/'comparison'
OUT=PRIOR/'centered_diagnostics';OUT.mkdir(exist_ok=True)
VARIANTS=['graph-smoothed','unconstrained']
PARAMS=['a','b']
N_PERM=2000
meta=json.loads((BASE/VARIANTS[0]/'run_metadata.json').read_text())
tables={(v,q):pd.concat([pd.read_csv(BASE/v/'parameters'/f'{q}_{m}.csv',index_col=0) for m in ['rna','protein']],axis=1) for v in VARIANTS for q in PARAMS}
features=meta['features_by_modality']['rna']+meta['features_by_modality']['protein']
for table in tables.values():assert set(features)==set(table.columns)
avail=pd.read_csv(BASE/VARIANTS[0]/'batch_modality_observed.csv')
assert all(avail[(avail.batch==b)&avail.modality.isin(['rna','protein'])].observed_in_training.all() for b in ['batch_1','batch_2'])
nodes=pd.read_csv(PRIOR/'network_nodes.csv')
edges=pd.read_csv(PRIOR/'network_edges.csv')
index={f:i for i,f in enumerate(nodes.feature)}
largest_u=np.array([index[f] for f in edges.source]);largest_v=np.array([index[f] for f in edges.target])
full_names=pd.read_csv(BASE/VARIANTS[0]/'feature_order.csv').feature
ii=pd.Index(full_names).get_indexer(features)
A=sparse.load_npz(BASE/VARIANTS[0]/'guidance_graph.npz').tocsr()[ii][:,ii]
A.setdiag(0);A.eliminate_zeros()
connected=np.flatnonzero(np.asarray((abs(A)+abs(A.T)).sum(axis=1)).ravel()>0)
all_names=pd.Index(features)[connected]
Au=sparse.triu(A[connected][:,connected],k=1).tocoo()
scopes={'largest_component':(pd.Index(nodes.feature),largest_u,largest_v),
        'all_connected_RNA_protein':(all_names,Au.row,Au.col)}
summary=[];null_records=[];value_records=[]
plot_values={}
for scope,(names,u,v) in scopes.items():
    modality=np.array([f.split(':')[0] for f in names])
    # Use identical within-modality node permutations for both models and parameters.
    rng=np.random.default_rng(1234)
    permutations=[]
    for repeat in range(N_PERM):
        perm=np.arange(len(names))
        for m in ['rna','protein']:
            ix=np.flatnonzero(modality==m);perm[ix]=rng.permutation(ix)
        permutations.append(perm)
    for q in PARAMS:
        for variant in VARIANTS:
            table=tables[variant,q]
            contrast=table.loc['batch_1',names].to_numpy()-table.loc['batch_2',names].to_numpy()
            centered=contrast/2
            standardized=contrast.copy()
            for m in ['rna','protein']:
                ix=modality==m
                assert contrast[ix].std()>0
                standardized[ix]=(contrast[ix]-contrast[ix].mean())/contrast[ix].std(ddof=0)
            observed=np.mean((standardized[u]-standardized[v])**2)
            null=np.array([np.mean((standardized[perm][u]-standardized[perm][v])**2) for perm in permutations])
            rawrough=np.mean((contrast[u]-contrast[v])**2)
            summary.append({'scope':scope,'variant':variant,'parameter':q,'n_nodes':len(names),'n_edges':len(u),
                'contrast_sd':float(contrast.std()),'raw_edge_msd':rawrough,
                'standardized_edge_msd':observed,'permuted_edge_msd_mean':float(null.mean()),
                'permuted_edge_msd_q025':float(np.quantile(null,.025)),'permuted_edge_msd_q975':float(np.quantile(null,.975)),
                'roughness_ratio':observed/null.mean(),
                'edge_spearman':float(spearmanr(standardized[u],standardized[v]).statistic)})
            for repeat,value in enumerate(null):null_records.append({'scope':scope,'variant':variant,'parameter':q,'repeat':repeat,'permuted_standardized_edge_msd':value})
            for feature,c,z in zip(names,contrast,standardized):
                value_records.append({'scope':scope,'variant':variant,'parameter':q,'feature':feature,
                    'batch_1_minus_batch_2':float(c),'batch_1_centered_over_batches_1_2':float(c/2),
                    'batch_2_centered_over_batches_1_2':float(-c/2),'within_modality_standardized_contrast':float(z)})
            if scope=='largest_component':
                plot_values[variant,q,'centered']=centered
                plot_values[variant,q,'standardized']=standardized

summary=pd.DataFrame(summary)
summary.to_csv(OUT/'roughness_summary.csv',index=False)
pd.DataFrame(null_records).to_csv(OUT/'within_modality_permutation_values.csv',index=False)
pd.DataFrame(value_records).to_csv(OUT/'centered_parameter_values.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
xy=nodes[['x','y']].to_numpy()
segments=np.array([[xy[u],xy[v]] for u,v in zip(largest_u,largest_v)])
for kind in ['centered','standardized']:
    fig,axes=plt.subplots(2,2,figsize=(9,7.1))
    fig.subplots_adjust(left=.12,right=.98,top=.88,bottom=.21,wspace=.10,hspace=.08)
    for col,q in enumerate(PARAMS):
        limit=max(np.abs(plot_values[v,q,kind]).max() for v in VARIANTS)
        norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
        for row,variant in enumerate(VARIANTS):
            ax=axes[row,col]
            ax.add_collection(LineCollection(segments,colors='#a7afb5',linewidths=.6,alpha=.7))
            for mod,marker in [('RNA','^'),('Protein','s')]:
                ix=nodes.modality.eq(mod).to_numpy()
                artist=ax.scatter(xy[ix,0],xy[ix,1],c=plot_values[variant,q,kind][ix],cmap='coolwarm',norm=norm,s=14,marker=marker,edgecolors='white',linewidths=.2,zorder=3)
            ax.set_aspect('equal');ax.axis('off')
            if row==0:ax.set_title('Affine scale $a$' if q=='a' else 'Affine intercept $b$',fontsize=11,pad=10)
            if col==0:ax.text(-.05,.5,'Graph-structured' if row==0 else 'Unconstrained',rotation=90,transform=ax.transAxes,ha='right',va='center',fontsize=10)
        cax=fig.add_axes([.18 if col==0 else .61,.14,.28,.018])
        cb=fig.colorbar(artist,cax=cax,orientation='horizontal');cb.ax.tick_params(labelsize=8)
        cb.set_label('Batch 1 minus mean of batches 1–2' if kind=='centered' else 'Standardized batch 1–2 contrast (within modality)',fontsize=8)
    fig.suptitle('PBMC: centered batch effects' if kind=='centered' else 'PBMC: relative pattern of batch contrasts',fontsize=12,y=.97)
    handles=[Line2D([],[],marker=marker,color='none',markerfacecolor='#687780',markersize=5,label=mod) for mod,marker in [('RNA','^'),('Protein','s')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,frameon=False)
    fig.text(.5,.018,'Same 204-node guidance network and layout; shared color scale within each column.',ha='center',fontsize=8,color='#45545e')
    for ext in ['pdf','png']:fig.savefig(OUT/f'{kind}_network_comparison.{ext}',dpi=240)
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(7.8,3.6),sharey=True)
colors=['#2878B5','#E07A2D']
for ax,scope in zip(axes,scopes):
    sub=summary[summary.scope==scope]
    for j,v in enumerate(VARIANTS):
        vals=sub[sub.variant==v].set_index('parameter').loc[PARAMS,'roughness_ratio'].to_numpy()
        ax.bar(np.arange(2)+(j-.5)*.30,vals,width=.28,color=colors[j],label='Graph-structured' if j==0 else 'Unconstrained')
        for x,value in zip(np.arange(2)+(j-.5)*.30,vals):ax.text(x,value+.025,f'{value:.3f}',ha='center',va='bottom',fontsize=9)
    ax.axhline(1,color='#68747d',ls='--',lw=1)
    ax.set_xticks([0,1],['Scale $a$','Intercept $b$']);ax.set_ylim(0,max(1.22,sub.roughness_ratio.max()+.15))
    ax.set_title('Largest component (204 features)' if scope=='largest_component' else f'All connected features ({sub.n_nodes.iloc[0]})',fontsize=10)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Edge roughness / shuffled-node mean')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
fig.subplots_adjust(left=.10,right=.98,top=.85,bottom=.22,wspace=.20)
for ext in ['pdf','png']:fig.savefig(OUT/f'roughness_comparison.{ext}',dpi=240)
plt.close(fig)

meta_out={'contrast':'batch_1 minus batch_2, both RNA and protein observed in both batches',
    'centering':'Use common observed batch set {1,2} for all displayed features; centered batch_1 = contrast/2 and centered batch_2 = -contrast/2',
    'standardization':'Within each modality, model, parameter and graph scope, subtract mean contrast and divide by population standard deviation',
    'roughness':'Mean squared difference of standardized contrasts across guidance-graph edges; divide by mean from within-modality node-label permutations',
    'permutations':N_PERM,'seed':1234,'same_permutation_indices_across_models_and_parameters':True,
    'interpretation':'Descriptive topology diagnostics from one training seed, not training-replicate uncertainty or evidence of better biological preservation. Edge Spearman is included as a sensitivity check; metrics can disagree.',
    'sources':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for v in VARIANTS for p in (BASE/v/'parameters').glob('[ab]_*.csv')}}
(OUT/'provenance.json').write_text(json.dumps(meta_out,indent=2)+'\n')
print(summary[['scope','variant','parameter','n_nodes','n_edges','contrast_sd','roughness_ratio','edge_spearman']].to_string(index=False))
