"""R1-05 reproducible validation-selected MNIST experiment.

No new scientific results are claimed until the actual MNIST run + verifier pass.
Modes: preflight (no dataset download), smoke (synthetic only), run (real MNIST),
       verify (separate verification module), plot (separate plotting module).
"""
from __future__ import annotations
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import torch

from r105_core import (ALPHA_GRID, RAW_C_GRID, CONFIGS, CONFIG_BY_NAME, MODELS,
    RELEASE, SOURCE_SHA256, bitplanes, design_document, draw_splits,
    extract_features, frozen_embed, group_for, json_digest, load_mnist,
    sha_file, sort_select, synthetic_digit_data)


def csv_write(path: Path, rows: list[dict], fields: list[str] | None=None):
    if not rows: raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def _clean_json(v):
    if isinstance(v,dict):return {str(k):_clean_json(t) for k,t in v.items()}
    if isinstance(v,(tuple,list)):return [_clean_json(x) for x in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(np.floating,float)):
        z=float(v)
        return z if np.isfinite(z) else None
    return v

def json_write(path: Path, obj: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(_clean_json(obj),indent=2,sort_keys=True,allow_nan=False),encoding='utf-8')


def fit_linear(xtr: np.ndarray,ytr:np.ndarray,param:float,readout:str):
    if readout=="ridge":
        model=RidgeClassifier(alpha=float(param))
    elif readout=="logreg":
        model=LogisticRegression(C=float(param),max_iter=400,solver='lbfgs')
    else: raise ValueError(readout)
    model.fit(xtr,ytr)
    return model


def select_linear(xtr,xval,ytr,yval,readout,meta):
    sc=StandardScaler()
    xt=sc.fit_transform(xtr).astype(np.float32)
    xv=sc.transform(xval).astype(np.float32)
    results=[]
    candidates=ALPHA_GRID if readout=='ridge' else RAW_C_GRID
    for alpha in candidates:
        clf=fit_linear(xt,ytr,alpha,readout)
        pred=clf.predict(xv)
        row={**meta,'readout':readout,'readout_param':float(alpha),
            'val_accuracy':float(accuracy_score(yval,pred))}
        results.append(row)
    return results


def predict_linear(xtr,xte,ytr,param,readout):
    sc=StandardScaler()
    xt=sc.fit_transform(xtr).astype(np.float32)
    xe=sc.transform(xte).astype(np.float32)
    model=fit_linear(xt,ytr,param,readout)
    return model.predict(xe).astype(np.int64)


def select_rawlogreg(xtr,xval,ytr,yval):
    return select_linear(xtr,xval,ytr,yval,'logreg',
        {'group':'RAW_LOGREG','model':'raw_logreg','config':'RAW','nested':'',
         'activity_fraction':float('nan'), 'feature_dim':784})


def select_mlp(xtr,xval,ytr,yval,seed):
    from sklearn.neural_network import MLPClassifier
    sc=StandardScaler()
    xt=sc.fit_transform(xtr).astype(np.float32)
    xv=sc.transform(xval).astype(np.float32)
    rows=[]
    for alpha in (0.0001,0.001):
        model=MLPClassifier(hidden_layer_sizes=(1024,512,128),alpha=alpha,
             random_state=seed,max_iter=300,early_stopping=False,
             learning_rate_init=0.001,n_iter_no_change=15)
        model.fit(xt,ytr)
        rows.append({'group':'RAW_MLP','model':'raw_mlp','config':'RAW','nested':'',
           'activity_fraction':float('nan'),'feature_dim':784,'readout':'mlp',
           'readout_param':alpha,'val_accuracy':float(accuracy_score(yval,model.predict(xv)))})
    return rows


def predict_mlp(xtr,xte,ytr,alpha,seed):
    from sklearn.neural_network import MLPClassifier
    sc=StandardScaler()
    xt=sc.fit_transform(xtr).astype(np.float32)
    xe=sc.transform(xte).astype(np.float32)
    model=MLPClassifier(hidden_layer_sizes=(1024,512,128),alpha=float(alpha),
          random_state=seed,max_iter=300,early_stopping=False,
          learning_rate_init=0.001,n_iter_no_change=15)
    model.fit(xt,ytr)
    return model.predict(xe).astype(np.int64)


def build_lenet():
    from torch import nn
    return nn.Sequential(nn.Conv2d(1,32,kernel_size=3),nn.ReLU(),nn.MaxPool2d(2),
       nn.Conv2d(32,64,kernel_size=3),nn.ReLU(),nn.MaxPool2d(2),
       nn.Flatten(),nn.Linear(64*5*5,64),nn.ReLU(),nn.Linear(64,10))


def cnn_train_for_validation(xtr,ytr,xval,yval,seed,device,lr,epochs=12):
    """Train on training only, choose epoch by validation, return frozen state dict.
    No hidden test-set access. Simple LeNet inspired by original baseline.
    """
    from torch import nn
    torch.manual_seed(seed)
    model=build_lenet().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    lossfn=nn.CrossEntropyLoss()
    train_img=torch.from_numpy(xtr.reshape(-1,1,28,28).astype(np.float32)/255.0)
    train_lab=torch.from_numpy(ytr.astype(np.int64))
    val_img=torch.from_numpy(xval.reshape(-1,1,28,28).astype(np.float32)/255.0)
    val_lab=torch.from_numpy(yval.astype(np.int64))
    best=(-1.0,None,None)
    gen=torch.Generator().manual_seed(seed+17)
    for epoch in range(epochs):
        perm=torch.randperm(len(train_lab),generator=gen)
        model.train()
        for ix in perm.split(64):
            bx=train_img[ix].to(device);by=train_lab[ix].to(device)
            opt.zero_grad(set_to_none=True)
            loss=lossfn(model(bx),by)
            loss.backward();opt.step()
        model.eval();pred=[]
        with torch.inference_mode():
            for batch in val_img.split(128):
                pred.append(model(batch.to(device)).argmax(1).cpu().numpy())
        acc=float(np.mean(np.concatenate(pred)==val_lab.numpy()))
        if acc>best[0]:
            best=(acc,epoch+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    del model;gc.collect()
    return best


def cnn_predict(xte,state,device):
    model=build_lenet().to(device);model.load_state_dict(state);model.eval()
    xx=torch.from_numpy(xte.reshape(-1,1,28,28).astype(np.float32)/255.0)
    out=[]
    with torch.inference_mode():
        for batch in xx.split(128):out.append(model(batch.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out).astype(np.int64)


def sources_check(base:Path):
    p=base/'original_source'/'mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py'
    if not p.exists() or sha_file(p)!=SOURCE_SHA256:
        raise RuntimeError('Original MNIST source absent/altered; refuse a publication run')
    for q in ('r105_core.py','r105_run.py','r105_verify.py','r105_plot.py'):
        if not (base/q).exists():raise RuntimeError(f'Package file absent: {q}')
    return {p.name:sha_file(p),'r105_core.py':sha_file(base/'r105_core.py'),
        'r105_run.py':sha_file(base/'r105_run.py'),
        'r105_verify.py':sha_file(base/'r105_verify.py'),
        'r105_plot.py':sha_file(base/'r105_plot.py')}


def get_selected_test_plan(selected:list[dict],validation:list[dict]) -> list[dict]:
    """Predeclare exactly which held-out outputs will be evaluated.

    All best models selected on validation, plus matched controls at the validation-selected
    AI_NON_NESTED config/regularisation. De-duplicate model+config+parameter entries.
    """
    plan=[]
    for row in selected:
        plan.append({**row,'purpose':'validation_selected'})
    ai=next((r for r in selected if r['group']=='AI_NON_NESTED'),None)
    if ai is not None:
        for model in ('leak','linear','random_ca'):
            options=[r for r in validation if r['model']==model and
                  r['config']==ai['config'] and
                  float(r['readout_param'])==float(ai['readout_param'])]
            if len(options)!=1:raise RuntimeError('Matching control validation cell missing')
            plan.append({**options[0],'group':model.upper()+'_MATCHED',
                'purpose':'prespecified_matched_control'})
    nested=next((r for r in selected if r['group']=='AI_NESTED'),None)
    if nested is not None:
        options=[r for r in validation if r['model']=='leak' and
                 r['config']==nested['config'] and
                 float(r['readout_param'])==float(nested['readout_param'])]
        if len(options)!=1:raise RuntimeError('Matching nested leak control absent')
        plan.append({**options[0], 'group':'LEAK_NESTED_MATCHED',
                    'purpose':'prespecified_nested_equivalence_control'})
    unique=[];seen=set()
    for row in plan:
        k=(row['group'],row['model'],row['config'],float(row['readout_param']))
        if k not in seen:seen.add(k);unique.append(row)
    return unique


def run_one(run_no:int, x:np.ndarray, y:np.ndarray, pool_n:int,
            doc:dict,out:Path,device:str,batch_size:int):
    start_time=time.time()
    run_seed=doc['base_seed']+1009*run_no
    splits=draw_splits(y,pool_n,doc['train_n'],doc['val_n'],doc['test_n'],run_seed)
    run_dir=out/'runs'/f'run_{run_no:03d}'
    if (run_dir/'TEST_COMPLETE.json').exists():
        print(f'[skip] run {run_no}: existing complete test; verify separately',flush=True)
        return
    if run_dir.exists():
        raise RuntimeError(f'Incomplete run dir {run_dir}. Inspect it; do not overwrite previous evidence.')
    run_dir.mkdir(parents=True)
    np.savez_compressed(run_dir/'split_indices.npz',**splits)
    meta={'run':run_no,'run_seed':run_seed,'train_n':len(splits['train']),
          'val_n':len(splits['val']),'test_n':len(splits['test']),
          'split_sha256':sha_file(run_dir/'split_indices.npz')}
    json_write(run_dir/'SPLIT_LOCK.json',meta)

    # Evaluation data arrays exist in memory, but selection routines only receive train/val.
    # Test embedding is constructed only AFTER selection is locked on disk.
    xtr=x[splits['train']];ytr=y[splits['train']]
    xval=x[splits['val']];yval=y[splits['val']]
    emb_tr=frozen_embed(xtr,doc['ld'],doc['rep'],run_seed+101)
    emb_val=frozen_embed(xval,doc['ld'],doc['rep'],run_seed+103)
    input_digests={'train_x0_sha256':__import__('hashlib').sha256(emb_tr.tobytes()).hexdigest(),
                   'val_x0_sha256':__import__('hashlib').sha256(emb_val.tobytes()).hexdigest()}
    validation=[]
    configurations=CONFIGS
    # The only rule for identity: repeat its same fixed observations for any input.
    for config in configurations:
        for model in MODELS:
            if model=='identity' and config.name!='N1':continue
            random_seed=run_seed*10000+config.Ra*100+config.Ri
            tr,active=extract_features(emb_tr,config,model,doc['iterations'],doc['pool'],
                         batch_size,device,random_seed)
            va,_=extract_features(emb_val,config,model,doc['iterations'],doc['pool'],
                         batch_size,device,random_seed,return_activity=False)
            import hashlib
            train_hash=hashlib.sha256(np.ascontiguousarray(tr).tobytes()).hexdigest()
            val_hash=hashlib.sha256(np.ascontiguousarray(va).tobytes()).hexdigest()
            group=group_for(model,config)
            rows=select_linear(tr,va,ytr,yval,doc['readout'],
               {'run':run_no,'group':group,'model':model,'config':config.name,
                'nested':str(config.nested),'activity_fraction':active,
                'feature_dim':int(tr.shape[1]),'train_features_sha256':train_hash,
                'val_features_sha256':val_hash,'Ra':config.Ra,'Ri':config.Ri,
                'Wa':config.Wa,'Wi':config.Wi,'lambda':config.lb})
            validation.extend(rows)
            if model=='ai':
                print(f'run {run_no}/{doc["runs"]} {config.name}: '
                      f'AI active_fraction={active:.6f}; val-best={max(t["val_accuracy"] for t in rows):.3f}',flush=True)
            del tr,va
            gc.collect()
    raw_tr=xtr.reshape(-1,784).astype(np.float32)/255.0
    raw_val=xval.reshape(-1,784).astype(np.float32)/255.0
    raw_scores=select_rawlogreg(raw_tr,raw_val,ytr,yval)
    for row in raw_scores:row['run']=run_no
    validation.extend(raw_scores)
    if doc['include_mlp']:
        validation.extend({**r,'run':run_no} for r in select_mlp(raw_tr,raw_val,ytr,yval,run_seed))
    cnn_states={}
    if doc['include_cnn']:
        for lr in (0.001,0.0003):
            acc,epoch,state=cnn_train_for_validation(xtr,ytr,xval,yval,run_seed,device,lr)
            key=str(lr)
            cnn_states[key]=(epoch,state)
            validation.append({'run':run_no,'group':'RAW_CNN','model':'raw_cnn','config':'RAW',
                'nested':'','activity_fraction':float('nan'),'feature_dim':784,
                'readout':'cnn','readout_param':float(lr),'val_accuracy':acc,
                'selected_epoch':int(epoch)})

    # Persist validation grid and selection before generating any test representation.
    csv_write(run_dir/'validation_grid.csv',validation)
    chosen=sort_select(validation)
    expected=set(doc['selection_groups'])
    if set(chosen)!=expected:
        raise RuntimeError(f'Invalid selection groups: expected {expected}, got {set(chosen)}')
    selected=[{'run':run_no,**chosen[g]} for g in doc['selection_groups']]
    json_write(run_dir/'SELECTION_LOCK.json',{
        'run':run_no,'selection_policy':doc['selection'],'design_sha256':json_digest(doc),
        'validation_sha256':sha_file(run_dir/'validation_grid.csv'),
        'chosen':selected,'input_digests':input_digests})
    plan=get_selected_test_plan(selected,validation)
    json_write(run_dir/'TEST_PLAN_LOCK.json',{'plan':plan,
           'selection_lock_sha256':sha_file(run_dir/'SELECTION_LOCK.json'),
           'rule':'validation selected plus three prespecified matched controls; test labels not used in selection'})

    # From this point onward, selection is frozen; no re-ranking based on test scores.
    xte=x[splits['test']]; yte=y[splits['test']]
    emb_te=frozen_embed(xte,doc['ld'],doc['rep'],run_seed+107)
    raw_te=xte.reshape(-1,784).astype(np.float32)/255.0
    scored=[]
    predictions={'test_y_true':yte.astype(np.int64),'test_original_indices':splits['test']}
    for k,row in enumerate(plan):
        model=row['model'];cfg_name=row['config'];param=float(row['readout_param'])
        if model.startswith('raw_'):
            if model=='raw_logreg':
                pr=predict_linear(raw_tr,raw_te,ytr,param,'logreg')
            elif model=='raw_mlp':
                pr=predict_mlp(raw_tr,raw_te,ytr,param,run_seed)
            elif model=='raw_cnn':
                pr=cnn_predict(xte,cnn_states[str(param)][1],device)
            else:raise ValueError(model)
        else:
            conf=CONFIG_BY_NAME[cfg_name]
            rseed=run_seed*10000+conf.Ra*100+conf.Ri
            tr,_=extract_features(emb_tr,conf,model,doc['iterations'],doc['pool'],
                     batch_size,device,rseed,return_activity=False)
            te,_=extract_features(emb_te,conf,model,doc['iterations'],doc['pool'],
                     batch_size,device,rseed,return_activity=False)
            pr=predict_linear(tr,te,ytr,param,doc['readout'])
            del tr,te
        key=f'pred_{k:03d}'
        predictions[key]=pr
        scored.append({'run':run_no,'test_key':key,'group':row['group'],
             'model':model,'config':cfg_name,'readout_param':param,
             'val_accuracy':float(row['val_accuracy']),
             'test_accuracy':float(accuracy_score(yte,pr)),
             'purpose':row['purpose'],'test_n':len(yte),
             'activity_fraction':row.get('activity_fraction',float('nan')),
             'feature_dim':row.get('feature_dim',784)})
    csv_write(run_dir/'test_scores.csv',scored)
    np.savez_compressed(run_dir/'test_predictions.npz',**predictions)
    json_write(run_dir/'TEST_COMPLETE.json',{
      'status':'COMPLETE','run':run_no,'design_sha256':json_digest(doc),
      'selection_lock_sha256':sha_file(run_dir/'SELECTION_LOCK.json'),
      'test_plan_sha256':sha_file(run_dir/'TEST_PLAN_LOCK.json'),
      'test_scores_sha256':sha_file(run_dir/'test_scores.csv'),
      'predictions_sha256':sha_file(run_dir/'test_predictions.npz'),
      'elapsed_sec':time.time()-start_time,
      'warning':'Test set was never used for parameter selection; synthetic smoke runs are not scientific evidence.'
    })
    print(f'run {run_no}/{doc["runs"]}: VALIDATION-SELECTED TEST DONE ({time.time()-start_time:.1f}s)',flush=True)


def main():
    p=argparse.ArgumentParser(description='MNIST R1-05 readout/control experiment')
    p.add_argument('mode',choices=['preflight','smoke','run','verify','plot'])
    p.add_argument('--out',default='RESULTS_MNIST_R1_05')
    p.add_argument('--device',default='cuda')
    p.add_argument('--mnist-npz',default=None)
    p.add_argument('--train-n',type=int,default=1000)
    p.add_argument('--val-n',type=int,default=300)
    p.add_argument('--test-n',type=int,default=500)
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--iterations',type=int,default=5)
    p.add_argument('--ld',type=int,default=28)
    p.add_argument('--rep',type=int,default=1)
    p.add_argument('--pool',type=int,default=2)
    p.add_argument('--readout',choices=['ridge','logreg'],default='ridge')
    p.add_argument('--base-seed',type=int,default=31007)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--include-mlp',action='store_true')
    p.add_argument('--include-cnn',action='store_true')
    p.add_argument('--force-cpu',action='store_true')
    p.add_argument('--resume-incomplete',action='store_true',
                   help='Archive any incomplete seeded run before repeating that seed without changing the frozen design')
    args=p.parse_args()
    here=Path(__file__).resolve().parent
    src_hashes=sources_check(here)
    if args.mode=='verify':
        from r105_verify import verify
        verify(Path(args.out));return
    if args.mode=='plot':
        from r105_plot import create_plots
        create_plots(Path(args.out));return
    if args.mode=='preflight':
        doc=design_document(train_n=args.train_n,val_n=args.val_n,test_n=args.test_n,
             runs=args.runs,iterations=args.iterations,ld=args.ld,rep=args.rep,pool=args.pool,
             readout=args.readout,base_seed=args.base_seed,source_mode='mnist',
             include_mlp=args.include_mlp,include_cnn=args.include_cnn)
        print(json.dumps({'status':'PREFLIGHT_PASS','source_sha256':SOURCE_SHA256,
            'script_sha256':src_hashes,'design_sha256':json_digest(doc),
            'cuda_available':bool(torch.cuda.is_available()),
            'parameter_configurations':len(CONFIGS),
            'feature_dim':8*args.iterations*(args.ld//args.pool)**2,
            'warn':'Leak-only nested combinations must not be called active dynamics.'},indent=2))
        return
    smoke=args.mode=='smoke'
    if smoke:
        args.train_n,args.val_n,args.test_n=50,20,30
        args.runs,args.iterations=1,2
        args.include_mlp,args.include_cnn=False,False
        args.device='cpu'
    mode='synthetic_SMOKE_ONLY' if smoke else 'mnist'
    doc=design_document(train_n=args.train_n,val_n=args.val_n,test_n=args.test_n,
             runs=args.runs,iterations=args.iterations,ld=args.ld,rep=args.rep,pool=args.pool,
             readout=args.readout,base_seed=args.base_seed,source_mode=mode,
             include_mlp=args.include_mlp,include_cnn=args.include_cnn)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=out/'DESIGN_LOCK.json'
    if lock.exists():
        previous=json.loads(lock.read_text(encoding='utf-8'))
        if previous.get('design_sha256')!=json_digest(doc):
            raise RuntimeError('Existing run has a different frozen design; use a new --out directory')
        if previous.get('source_hashes')!=src_hashes:
            raise RuntimeError('Source code changed after freeze; use a new --out directory')
    else:
        json_write(lock,{'design_sha256':json_digest(doc),'protocol':doc,
            'source_hashes':src_hashes,'source_release':RELEASE})
    dev='cpu' if args.force_cpu or smoke else args.device
    if dev.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA unavailable: falling back to CPU (same numerical protocol).',flush=True)
        dev='cpu'
    torch.set_num_threads(1)
    if dev.startswith('cuda'):
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    if smoke:
        images,labels,train_pool_n=synthetic_digit_data()
        origin='SMOKE: generated geometric patches, NOT MNIST'
    else:
        print('Loading official MNIST (OpenML cached when available)...',flush=True)
        images,labels,train_pool_n,origin=load_mnist(args.mnist_npz)
    import hashlib
    source_meta={'source':origin,'n_images':int(len(images)),
        'n_train_pool':train_pool_n,
        'images_sha256':hashlib.sha256(images.tobytes()).hexdigest(),
        'labels_sha256':hashlib.sha256(labels.tobytes()).hexdigest(),
        'data_type': 'SYNTHETIC_SMOKE_NOT_PUBLICATION' if smoke else 'OFFICIAL_MNIST'}
    dataset_file=out/'DATASET_LOCK.json'
    if dataset_file.exists():
        old=json.loads(dataset_file.read_text(encoding='utf-8'))
        if old['images_sha256']!=source_meta['images_sha256'] or old['labels_sha256']!=source_meta['labels_sha256']:
            raise RuntimeError('Dataset bytes changed between runs; refuse resume')
    else: json_write(dataset_file,source_meta)
    print(f'Protocol {RELEASE}: {doc["runs"]} runs, {len(CONFIGS)} configurations, device={dev}',flush=True)
    for run in range(1,doc['runs']+1):
        run_dir=out/'runs'/f'run_{run:03d}'
        if run_dir.exists() and not (run_dir/'TEST_COMPLETE.json').exists() and args.resume_incomplete:
            from datetime import datetime,timezone
            suffix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            archived=run_dir.with_name(run_dir.name+'_INTERRUPTED_'+suffix)
            if archived.exists():raise RuntimeError('Interrupted-run archive name exists; rerun later')
            run_dir.rename(archived)
            print(f'[recovery] preserved partial run: {archived}',flush=True)
        run_one(run,images,labels,train_pool_n,doc,out,dev,args.batch_size)
    from r105_verify import verify
    verify(out)
    from r105_plot import create_plots
    create_plots(out)
    print(f'ALL COMPLETE. Outputs: {out}',flush=True)

if __name__=='__main__':main()
