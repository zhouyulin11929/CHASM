"""Compare saved effective a/b on one fixed guidance network; execute on gpu."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy import sparse
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
BASE=HERE/'PBMC'
OUT=BASE/'comparison';OUT.mkdir(exist_ok=True)
VARIANTS=['graph-smoothed','unconstrained']
assert all((BASE/v/'complete.json').exists() for v in VARIANTS)
meta=[json.loads((BASE/v/'run_metadata.json').read_text()) for v in VARIANTS]
assert meta[0]['features_by_modality']==meta[1]['features_by_modality']
assert meta[0]['cell_order_sha256']==meta[1]['cell_order_sha256']
assert meta[0]['batch_order']==meta[1]['batch_order']
configs=[m['config'] for m in meta]
for config in configs:config['network'].pop('random_effect')
assert configs[0]==configs[1]
full_features=pd.read_csv(BASE/VARIANTS[0]/'feature_order.csv').feature.tolist()
assert full_features==pd.read_csv(BASE/VARIANTS[1]/'feature_order.csv').feature.tolist()
fullA=sparse.load_npz(BASE/VARIANTS[0]/'guidance_graph.npz').tocsr()
assert (fullA!=sparse.load_npz(BASE/VARIANTS[1]/'guidance_graph.npz')).nnz==0
features=meta[0]['features_by_modality']['rna']+meta[0]['features_by_modality']['protein']
idx=pd.Index(full_features).get_indexer(features);assert (idx>=0).all()
A=fullA[idx][:,idx].copy();A.setdiag(0);A.eliminate_zeros()
G=nx.from_scipy_sparse_array(A)
nodes=sorted(max(nx.connected_components(G),key=len));G=G.subgraph(nodes).copy()
pos=nx.spring_layout(G,seed=1234,iterations=600,weight=None)
node_names=pd.Index(features)[nodes]
pd.DataFrame({'feature':node_names,'modality':['RNA' if x.startswith('rna:') else 'Protein' for x in node_names],
              'x':[pos[i][0] for i in nodes],'y':[pos[i][1] for i in nodes]}).to_csv(OUT/'network_nodes.csv',index=False)
pd.DataFrame([{'source':features[u],'target':features[v],'weight':float(d['weight'])} for u,v,d in G.edges(data=True)]).to_csv(OUT/'network_edges.csv',index=False)
tables={(v,q):pd.concat([pd.read_csv(BASE/v/'parameters'/f'{q}_{m}.csv',index_col=0) for m in ['rna','protein']],axis=1) for v in VARIANTS for q in ['a','b']}
availability=pd.read_csv(BASE/VARIANTS[0]/'batch_modality_observed.csv')
batches=[b for b in meta[0]['batch_order'] if availability[(availability.batch==b)&availability.modality.isin(['rna','protein'])].observed_in_training.all()]
assert batches
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
records=[]
for batch in batches:
    values={(v,q):tables[v,q].loc[batch,node_names].to_numpy(float) for v in VARIANTS for q in ['a','b']}
    norms={}
    for q in ['a','b']:
        both=np.concatenate([values[v,q] for v in VARIANTS])
        assert np.isfinite(both).all()
        norms[q]=Normalize(float(both.min()),float(both.max())) if q=='a' else TwoSlopeNorm(vmin=-float(np.abs(both).max()),vcenter=0,vmax=float(np.abs(both).max()))
    fig,axes=plt.subplots(2,2,figsize=(9,7.1))
    fig.subplots_adjust(left=.12,right=.98,top=.88,bottom=.21,wspace=.10,hspace=.08)
    for row,v in enumerate(VARIANTS):
        for col,q in enumerate(['a','b']):
            ax=axes[row,col]
            nx.draw_networkx_edges(G,pos,ax=ax,edge_color='#a7afb5',width=.6,alpha=.7)
            for mod,marker,prefix in [('RNA','^','rna:'),('Protein','s','protein:')]:
                selected=[i for i in nodes if features[i].startswith(prefix)]
                xy=np.array([pos[i] for i in selected])
                c=tables[v,q].loc[batch,[features[i] for i in selected]].to_numpy()
                artist=ax.scatter(xy[:,0],xy[:,1],c=c,cmap='viridis' if q=='a' else 'coolwarm',norm=norms[q],s=14,marker=marker,edgecolors='white',linewidths=.2,zorder=3)
            ax.set_aspect('equal');ax.axis('off')
            if row==0:ax.set_title('Affine scale $a$' if q=='a' else 'Affine intercept $b$',fontsize=11,pad=10)
            if col==0:ax.text(-.05,.5,'Graph-structured' if row==0 else 'Unconstrained',rotation=90,transform=ax.transAxes,ha='right',va='center',fontsize=10)
            if row==1:
                cax=fig.add_axes([.18 if col==0 else .61,.14,.28,.018])
                cb=fig.colorbar(artist,cax=cax,orientation='horizontal');cb.ax.tick_params(labelsize=8)
                cb.set_label('Shared scale across both models',fontsize=8)
            for feature,value in zip(node_names,values[v,q]):
                records.append({'batch':batch,'variant':v,'parameter':q,'feature':feature,'value':value})
    fig.suptitle(f'PBMC {batch.replace("_"," ")}: effective batch affine parameters',fontsize=12,y=.97)
    handles=[Line2D([],[],marker=marker,color='none',markerfacecolor='#687780',markersize=5,label=mod) for mod,marker in [('RNA','^'),('Protein','s')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,frameon=False)
    fig.text(.5,.018,f'Same guidance network ({len(nodes)} features), node layout and within-column color scale.',ha='center',fontsize=8,color='#45545e')
    for ext in ['pdf','png']:fig.savefig(OUT/f'{batch}_affine_comparison.{ext}',dpi=240)
    plt.close(fig)
pd.DataFrame(records).to_csv(OUT/'plotted_values.csv',index=False)
sources=[p for v in VARIANTS for p in (BASE/v/'parameters').glob('*.csv')]
(OUT/'provenance.json').write_text(json.dumps({'sources':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'nodes':len(nodes),'edges':G.number_of_edges(),'batches_shown':batches,'selection':'Largest RNA-protein guidance-graph component; independent of parameter values','layout':'spring_layout seed=1234, iterations=600, weight=None','comparison':'Effective a/b; same graph and positions; one shared scale per parameter across models; only batches with both RNA and protein observed','checks':'Same selected features, cells, graph and config except random_effect; all exported values finite','scope':'One seed, full PBMC, no feature or modality masking; descriptive parameter visualization, not evidence by itself of reduced overcorrection'},indent=2)+'\n')
print('PLOTS COMPLETE',batches,'nodes',len(nodes),'edges',G.number_of_edges(),flush=True)
