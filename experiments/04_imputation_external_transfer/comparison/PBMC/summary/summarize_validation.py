"""Paired checks, reports and figures for three PBMC scenarios."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TASK=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument("--run",default="full_300epochs_20260923")
args=ap.parse_args()
out=TASK/"reports"/args.run;out.mkdir(parents=True,exist_ok=True)
integration=[];imputation=[];paths={}
for scenario in ["mosaic","train_adt","new_adt"]:
    paths[scenario]={}
    for method in ["original","masking"]:
        p=TASK/"runs"/scenario/method/"PBMC"/args.run;paths[scenario][method]=p
        m=json.loads((p/"manifest.json").read_text())
        assert m["status"]=="complete" and m["epochs"]==300 and not m["smoke"]
        if scenario=="mosaic":
            integration.append(pd.read_csv(p/"integration_scores.csv"))
        else:
            t=pd.read_csv(p/"imputation_scores.csv");t["scenario"]=scenario;imputation.append(t)
    a,b=paths[scenario].values()
    assert json.loads((a/"features.json").read_text())==json.loads((b/"features.json").read_text())
    assert pd.read_csv(a/"train_cells.csv").equals(pd.read_csv(b/"train_cells.csv"))
    if scenario=="train_adt":
        assert pd.read_csv(a/"true_counts.csv").equals(pd.read_csv(b/"true_counts.csv"))
    if scenario=="new_adt":
        assert pd.read_csv(a/"query_cells.csv").equals(pd.read_csv(b/"query_cells.csv"))
        assert pd.read_csv(a/"keep_1/true_relative.csv").equals(pd.read_csv(b/"keep_1/true_relative.csv"))
integ=pd.concat(integration,ignore_index=True);imp=pd.concat(imputation,ignore_index=True)
integ.to_csv(out/"integration_summary.csv",index=False)
imp.to_csv(out/"imputation_summary.csv",index=False)
lines=["# PBMC unified feature masking validation","",
       "Three scenarios, 300 epochs each, seed 1234. Original and masking models retrained.",
       "Masking changes both input corruption and normalization scope; differences are not attributable to masking alone.",
       "Integration follows existing project scores on 2D UMAP (including proxy metrics), not a new standard scIB benchmark.",
       "Train ADT removes batch_1 protein only; new ADT excludes all batch_1 cells from training.",
       "Single seed; partial RNA panels have one fixed nested draw at each coverage. No diagonal integration.","",
       "## Mosaic integration","",
       "| Method | Batch correction | Biological conservation | Overall |","|---|---:|---:|---:|"]
for _,r in integ.iterrows():
    lines.append(f"| {r['method']} | {r['Batch correction']:.4f} | {r['Biological conservation']:.4f} | {r['Overall score']:.4f} |")
lines += ["","## ADT imputation","","| Scenario | Method | Space | RNA retained | Cell Pearson | Protein Pearson | RMSE | MAE |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
for _,r in imp.iterrows():
    rmse=r["rmse"] if r["space"]=="counts" else r["relative_rmse"]
    mae=r["mae"] if r["space"]=="counts" else r["relative_mae"]
    lines.append(f"| {r['scenario']} | {r['method']} | {r['space']} | {r['keep_fraction']:.0%} | {r['mean_cell_pearson']:.4f} | {r['mean_feature_pearson']:.4f} | {rmse:.6f} | {mae:.6f} |")
lines += ["","Figures: summary.png, cell_pearson.png, rna_coverage.png.",
          "Full models, predictions and manifests: ../../runs/<scenario>/<method>/PBMC/"+args.run+"/"]
(out/"report.md").write_text("\n".join(lines)+"\n")
colors=["#6E879B","#D97D3C"]
fig,axes=plt.subplots(1,3,figsize=(13,4.3))
integ.set_index("method")[["Batch correction","Biological conservation","Overall score"]].T.plot.bar(ax=axes[0],color=colors,rot=20)
axes[0].set_title("Mosaic integration");axes[0].set_ylim(0,1)
for ax,scenario,space in [(axes[1],"train_adt","counts"),(axes[2],"new_adt","relative")]:
    t=imp[(imp.scenario==scenario)&(imp.space==space)&(imp.keep_fraction==1)].set_index("method")
    t[["mean_cell_pearson","mean_feature_pearson"]].rename(columns={"mean_cell_pearson":"Cell Pearson","mean_feature_pearson":"Protein Pearson"}).T.plot.bar(ax=ax,color=colors,rot=20)
    ax.set_title(scenario+" / "+space);ax.set_ylim(-1,1)
fig.tight_layout();fig.savefig(out/"summary.png",dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8,4.5))
for ax,scenario in zip(axes,["train_adt","new_adt"]):
    vals=[]
    for method in ["original","masking"]:
        p=paths[scenario][method]
        f=p/"count_cell_pearson.csv" if scenario=="train_adt" else p/"keep_1"/(method+"_cell_pearson.csv")
        vals.append(pd.read_csv(f).pearson.dropna())
    ax.boxplot(vals,tick_labels=["original","masking"],showfliers=True,showmeans=True)
    ax.set_ylim(-1,1);ax.set_title(scenario+" (full RNA)");ax.set_ylabel("Cell Pearson")
fig.tight_layout();fig.savefig(out/"cell_pearson.png",dpi=180);plt.close(fig)
t=imp[(imp.scenario=="new_adt")&(imp.method=="masking")].sort_values("keep_fraction")
fig,ax=plt.subplots(figsize=(6,4))
for metric,label in [("mean_cell_pearson","Cell Pearson"),("mean_feature_pearson","Protein Pearson")]:
    ax.plot(t.keep_fraction*100,t[metric],marker="o",label=label)
ax.set_xlabel("Retained RNA features (%)");ax.set_ylabel("Pearson");ax.legend()
fig.tight_layout();fig.savefig(out/"rna_coverage.png",dpi=180);plt.close(fig)
print(out/"report.md")
