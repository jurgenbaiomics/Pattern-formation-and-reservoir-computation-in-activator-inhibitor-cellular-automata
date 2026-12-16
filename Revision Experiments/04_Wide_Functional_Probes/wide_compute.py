"""Source-faithful five-probe computation, staged and checkpointed per config/seed.
Stage A NEVER creates MNIST official test predictions.
"""
from __future__ import annotations
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from r105_core import (Configuration,draw_splits,stratified_choose,frozen_embed,
                        extract_features,load_mnist,synthetic_digit_data)
from fresh_xmem import Protocol,Config,standard_folds
from five_probe_xbit import (token_schedule,injection_site_prefix,response_features,
                              readout_shared,readout_by_position)
from wide_design import lock_read,seed_id,digest,save_json,file_sha,CONDITIONS


def atomic_npz(path,arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(p)


def cfg_key(c):return c['id']


def read_data(doc,root):
    if doc['mode']=='SYNTHETIC_QA_ONLY':
        x,y,pool=synthetic_digit_data()
        return x,y,pool,'synthetic_digit_data() QA ONLY'
    x,y,pool,origin=load_mnist(doc['mnist']['data_npz'])
    if pool!=60000 or len(x)!=70000:raise RuntimeError('Official ordered MNIST is required')
    return x,y,pool,origin


def make_splits(doc,stage,seed,labels,pool):
    spec=doc['mnist']; rng=np.random.default_rng(seed)
    if stage=='screen':
        train=stratified_choose(labels,np.arange(pool),spec['screen_train'],rng)
        rem=np.setdiff1d(np.arange(pool),train,assume_unique=True)
        val=stratified_choose(labels,rem,spec['screen_val'],rng)
        return {'train':train,'val':val}
    return draw_splits(labels,pool,spec['final_train'],spec['final_val'],spec['final_test'],seed)


def embedded_data(doc,images,indices,seed):
    return {part:frozen_embed(images[ind],ld=doc['mnist']['ld'],rep=doc['mnist']['rep'],
              seed=seed+{'train':103,'val':107,'test':109}[part]) for part,ind in indices.items()}


def compute_mnist(doc,c,stage,seed,lambdas,emb,labels,splits,device):
    import torch
    torch.set_num_threads(1)
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Choose --device cpu in a fresh output directory.')
    if device=='cuda':
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    ys={k:labels[v] for k,v in splits.items()}
    arr={'train_indices':splits['train'],'val_indices':splits['val'],
         'val_y_true':ys['val'],'config_id':np.asarray(c['id'])}
    if stage!='screen':
        arr['test_indices']=splits['test'];arr['test_y_true']=ys['test']
    rows=[]
    for lam in lambdas:
        conf=Configuration(name=c['id'],Ra=c['Ra'],Ri=c['Ri'],Wa=c['Wa'],Wi=c['Wi'],lb=float(lam))
        tr,activity=extract_features(emb['train'],conf,'ai',doc['mnist']['iterations'],doc['mnist']['pool'],
              batch_size=32,device=device,random_seed=seed,return_activity=True)
        va,_=extract_features(emb['val'],conf,'ai',doc['mnist']['iterations'],doc['mnist']['pool'],
              batch_size=32,device=device,random_seed=seed,return_activity=False)
        # IMPORTANT: screen does not even compute a held-out feature array.
        scaler=StandardScaler()
        xt=scaler.fit_transform(tr).astype(np.float32)
        xv=scaler.transform(va).astype(np.float32)
        model=RidgeClassifier(alpha=doc['mnist']['alpha'])
        model.fit(xt,ys['train'])
        pval=model.predict(xv).astype(np.int64)
        key=int(round(100*lam))
        arr[f'val_pred_{key:03d}']=pval
        row={'lambda':float(lam),'mnist_val':float(np.mean(pval==ys['val'])),
             'activity':float(activity),'feature_dim':int(tr.shape[1])}
        if stage!='screen':
            te,_=extract_features(emb['test'],conf,'ai',doc['mnist']['iterations'],doc['mnist']['pool'],
                  batch_size=32,device=device,random_seed=seed,return_activity=False)
            pte=model.predict(scaler.transform(te).astype(np.float32)).astype(np.int64)
            arr[f'test_pred_{key:03d}']=pte
            row['mnist_test']=float(np.mean(pte==ys['test']))
        rows.append(row)
    return arr,rows


def compute_xbit(doc,c,stage,seed,lambdas):
    spec=doc['xbit']
    p=Protocol(side=spec['side'],input_bit_count=5,reservoir_updates_per_token=2,
               pooled_block=spec['pool'],alpha_ridge=spec['alpha'],fold_seed=90311,cv_folds=4)
    folds=standard_folds(p)
    arr={'folds':folds,'config_id':np.asarray(c['id'])}
    rows=[]
    for label,d,fraction in CONDITIONS:
        tags=label.replace('/','_')
        tokens,bits=token_schedule(d)
        sites=injection_site_prefix(p.side,fraction,seed_id(stage,seed),spec['mask_seed'])
        arr[f'sites_{tags}']=sites
        arr[f'bits_{tags}']=bits
        for lam in lambdas:
            conf=Config(c['id'],'step',lam,'WIDE',c['Ra'],c['Ri'],c['Wa'],c['Wi'])
            delayed,immediate,cue=response_features(conf,p,sites,tokens)
            shared=readout_shared(delayed,bits,folds,p.alpha_ridge)
            bypos=readout_by_position(delayed,bits,folds,p.alpha_ridge)
            immediate_pred=readout_shared(immediate,bits,folds,p.alpha_ridge)
            key=f'{tags}_{round(lam*100):03d}'
            arr[f'delayed_{key}']=delayed;arr[f'immediate_{key}']=immediate
            arr[f'pred_shared_{key}']=shared;arr[f'pred_position_{key}']=bypos
            arr[f'pred_immediate_{key}']=immediate_pred
            row={'condition':label,'lambda':float(lam),
                 'memory':float(np.mean(shared==bits)),
                 'position':float(np.mean(bypos==bits)),
                 'immediate':float(np.mean(immediate_pred==bits)),
                 'exact_word':float(np.mean(np.all(shared==bits,axis=1))),
                 'cue_states_p7':int(len(np.unique(np.round(cue,7),axis=0)))}
            for j in range(5):row[f'bit_{j+1}']=float(np.mean(bypos[:,j]==bits[:,j]))
            rows.append(row)
    return arr,rows


def stage_unit_path(stage_root,c,seed,kind):
    return stage_root/'units'/c['id']/f'{kind}_seed_{seed}.npz'

def stage_rows_path(stage_root,c,seed):
    return stage_root/'units'/c['id']/f'SCORES_seed_{seed}.json'


def create_stage_lock(stage_root,doc,stage,configs):
    content={'stage':stage,'config_ids':[c['id'] for c in configs],
             'lambdas':doc['stage_lambdas'][stage],'seeds':doc['seeds'][stage],
             'mode':doc['mode'],'design_sha256':digest(doc),
             'mnist_test_evaluated':stage!='screen'}
    path=stage_root/'STAGE_LOCK.json'
    if path.exists():
        existing=json.loads(path.read_text(encoding='utf-8'))
        if content!=existing:raise RuntimeError('Stage locked content differs; refuse resume')
    else:save_json(path,content)


def run_stage(root,out,stage,configs,resume=False):
    doc=lock_read(out,root)
    if stage not in ('screen','tune','confirm'):raise ValueError(stage)
    stage_root=out/'stages'/stage
    if stage_root.exists() and not resume:raise RuntimeError('Stage exists; use --resume for a verified continuation')
    stage_root.mkdir(parents=True,exist_ok=True)
    create_stage_lock(stage_root,doc,stage,configs)
    if (stage_root/'COMPLETE.json').exists():
        if resume:
            print(f'Stage {stage} already complete; no recomputation',flush=True)
            return
        raise RuntimeError(f'Stage {stage} already complete')
    images,labels,pool,origin=read_data(doc,root)
    datasetsig={'source':origin,'images_sha256':hashlib.sha256(images.tobytes()).hexdigest(),
         'labels_sha256':hashlib.sha256(labels.tobytes()).hexdigest(),'train_pool':pool,
         'test_accessed_in_screen':False,'mode':doc['mode']}
    if doc['mode']=='OFFICIAL_MNIST' and pool!=60000:raise RuntimeError('MNIST official order required')
    dslock=stage_root/'DATASET_LOCK.json'
    if dslock.exists():
        if json.loads(dslock.read_text(encoding='utf-8'))!=datasetsig:
            raise RuntimeError('Dataset hash mismatch on resume')
    else:save_json(dslock,datasetsig)
    lambdas=doc['stage_lambdas'][stage]
    n=len(configs)*len(doc['seeds'][stage]);done=0;start=time.monotonic()
    for seed in doc['seeds'][stage]:
        splits=make_splits(doc,stage,seed,labels,pool)
        emb=embedded_data(doc,images,splits,seed)
        for c in configs:
            xp=stage_unit_path(stage_root,c,seed,'XBIT')
            mp=stage_unit_path(stage_root,c,seed,'MNIST')
            sp=stage_rows_path(stage_root,c,seed)
            if xp.exists() and mp.exists() and sp.exists():
                done+=1;print(f'{stage}: {done}/{n} retained {c["id"]} seed={seed}',flush=True);continue
            if any(z.exists() for z in (xp,mp,sp)):
                raise RuntimeError(f'Partial unit {c["id"]}/{seed}: inspect; no silent overwrite')
            xa,xrows=compute_xbit(doc,c,stage,seed,lambdas)
            ma,mrows=compute_mnist(doc,c,stage,seed,lambdas,emb,labels,splits,doc['device'])
            # Unit data are written first. Metadata/score receipt is LAST and serves as commit marker.
            atomic_npz(xp,xa);atomic_npz(mp,ma)
            for z in xrows:z.update({'config_id':c['id'],'run_seed':seed,'stage':stage,
                'geometry_class':c['geometry_class'],'ratio':c['ratio'],'Ra':c['Ra'],'Ri':c['Ri']})
            for z in mrows:z.update({'config_id':c['id'],'run_seed':seed,'stage':stage,
                'geometry_class':c['geometry_class'],'ratio':c['ratio'],'Ra':c['Ra'],'Ri':c['Ri']})
            save_json(sp,{'config_id':c['id'],'seed':seed,'xbit':xrows,'mnist':mrows,
                         'xbit_sha256':file_sha(xp),'mnist_sha256':file_sha(mp)})
            done+=1;print(f'{stage}: {done}/{n} COMMITTED {c["id"]} seed={seed} ({time.monotonic()-start:.1f}s)',flush=True)
    rowsx=[];rowsm=[]
    for seed in doc['seeds'][stage]:
        for c in configs:
            p=stage_rows_path(stage_root,c,seed)
            info=json.loads(p.read_text(encoding='utf-8'))
            rowsx.extend(info['xbit']);rowsm.extend(info['mnist'])
    pd.DataFrame(rowsx).sort_values(['config_id','run_seed','condition','lambda']).to_csv(stage_root/'XBIT_PER_RUN.csv',index=False)
    pd.DataFrame(rowsm).sort_values(['config_id','run_seed','lambda']).to_csv(stage_root/'MNIST_PER_RUN.csv',index=False)
    save_json(stage_root/'COMPLETE.json',{'status':'UNIT_GRID_COMPLETE_NOT_YET_VERIFIED',
           'stage':stage,'run_config_units':n,'config_count':len(configs),'seeds':doc['seeds'][stage],
           'xbit_rows':len(rowsx),'mnist_rows':len(rowsm),'did_evaluate_test':stage!='screen',
           'design_sha256':digest(doc)})
    print(f'{stage}: UNITS COMPLETE; execute wide_probe.py verify --stage {stage}',flush=True)
