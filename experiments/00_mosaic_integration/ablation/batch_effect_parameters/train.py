"""PBMC-only comparison of effective batch affine parameters; execute on gpu."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[3]/'CHASM/variants/batch_effect_parameters'))
import numpy as np
if not hasattr(np, 'NaN'):
    np.NaN = np.nan
import pandas as pd
import torch
import mudata as md
from scipy import sparse
from CHASM import CHASM, preprocess
from CHASM.utils import set_seed


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['graph-smoothed','unconstrained'],required=True)
    args=parser.parse_args()
    out=HERE/'PBMC'/args.variant
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        raise RuntimeError('Completed run already exists; refusing to overwrite')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    seed=1234
    set_seed(seed)
    config={'preprocess':{'modal_min':2000,'ann_max_genes':2000},
            'network':{'random_effect':args.variant,'cell_heterogeneity':True},
            'masking':{'enabled':False},'modality_masking':{'enabled':False}}
    start=time.time()
    data=ROOT/'data/PBMC/data_hvg.h5mu'
    print('Source package:',HERE.parents[3]/'CHASM/variants/batch_effect_parameters/CHASM',flush=True)
    print('Input:',data,'variant:',args.variant,'physical GPU:',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
    mdata=md.read_h5mu(data)
    prep=preprocess(mdata,config=config)
    model=CHASM(prep,device='cuda:0',seed=seed,llm_graph=None)
    batches=model.in_data['batch'].astype('category').cat.categories.tolist()
    features={m:list(model.in_data['hvgs_by_mod'][m]) for m in model.modalities}
    feature_order=list(model.in_data['feature_names'])
    assert len(set(feature_order))==len(feature_order)
    pd.Series(feature_order,name='feature').to_csv(out/'feature_order.csv',index=False)
    sparse.save_npz(out/'guidance_graph.npz',sparse.csr_matrix(model.kg_matrix))
    availability=[]
    for m in model.modalities:
        for batch,present in zip(batches,model.batch_mod_has_data[m].cpu().numpy()):
            availability.append({'modality':m,'batch':batch,'observed_in_training':bool(present)})
    pd.DataFrame(availability).to_csv(out/'batch_modality_observed.csv',index=False)
    metadata={'variant':args.variant,'seed':seed,'epochs':300,'batch_size':256,'learning_rate':5e-4,
              'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'cuda_name':torch.cuda.get_device_name(0),
              'python':platform.python_version(),'torch':torch.__version__,'n_cells':len(model.obs_names),
              'input':str(data),'input_size':data.stat().st_size,'input_mtime_ns':data.stat().st_mtime_ns,
              'batch_order':batches,'features_by_modality':features,'config':model.config.to_dict(),
              'cell_order_sha256':hashlib.sha256('\n'.join(map(str,model.obs_names)).encode()).hexdigest()}
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
    history=model.train(num_epoch=300,batch_size=256,learning_rate=5e-4)
    assert np.isfinite(history['train_losses']).all()
    model.save_model(out/'checkpoint.pt')
    pd.DataFrame(history).rename_axis('epoch_zero_based').to_csv(out/'training_history.csv')
    param=out/'parameters';param.mkdir(exist_ok=True)
    if args.variant=='graph-smoothed':
        exported=model.get_batch_feature_bias()
        for kind,modalities in exported.items():
            for modality,frame in modalities.items():
                assert np.isfinite(frame.to_numpy()).all()
                frame.to_csv(param/f'{kind}_{modality}.csv')
    else:
        for kind,attribute in [('a','alpha'),('b','beta')]:
            for modality in model.modalities:
                values=getattr(model.model,attribute)[modality].detach().cpu().numpy()
                assert values.shape==(len(batches),len(features[modality])) and np.isfinite(values).all()
                pd.DataFrame(values,index=batches,columns=features[modality]).to_csv(param/f'{kind}_{modality}.csv')
    with torch.no_grad():
        emb=model.model.GCN(model.model.node_feat(),model.corrs[0].to(model.device))
        emb=torch.nn.functional.normalize(emb,p=2,dim=1).cpu().numpy()
    pd.DataFrame(emb,index=feature_order).to_csv(out/'learned_feature_embeddings.csv')
    elapsed=time.time()-start
    (out/'complete.json').write_text(json.dumps({'status':'complete','elapsed_seconds':elapsed,'epochs':300,'parameter_files':[p.name for p in sorted(param.glob('*.csv'))]},indent=2))
    print('COMPLETE:',args.variant,'elapsed_seconds:',elapsed,flush=True)


if __name__=='__main__':
    main()
