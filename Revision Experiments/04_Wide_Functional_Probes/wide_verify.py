"""Independent saved-prediction replay and cross-stage provenance checks.
Does not re-run CA trajectories; source and complete-code checks are separate.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from wide_design import lock_read,digest,save_json,file_sha,CONDITIONS
def stage_unit_path(stage_root,c,seed,kind):
    return stage_root/'units'/c['id']/f'{kind}_seed_{seed}.npz'

def stage_rows_path(stage_root,c,seed):
    return stage_root/'units'/c['id']/f'SCORES_seed_{seed}.json'
from five_probe_xbit import (readout_shared,readout_by_position,token_schedule,injection_site_prefix)
from fresh_xmem import Protocol,standard_folds
from wide_design import seed_id


def close(a,b,name,tol=1e-10):
    if not (np.isfinite(float(a)) and abs(float(a)-float(b))<tol):
        raise RuntimeError(f'Numerical mismatch {name}: {a} vs {b}')


def verify(out,root,stage,configs):
    doc=lock_read(out,root)
    p=out/'stages'/stage
    lock=json.loads((p/'STAGE_LOCK.json').read_text(encoding='utf-8'))
    if (lock['config_ids']!=[c['id'] for c in configs] or
        lock['lambdas']!=doc['stage_lambdas'][stage] or
        lock['seeds']!=doc['seeds'][stage] or
        lock['mnist_test_evaluated']!=(stage!='screen')):
        raise RuntimeError('Stage design lock inconsistent')
    if not (p/'COMPLETE.json').is_file():raise RuntimeError('Stage not complete')
    cdoc=json.loads((p/'COMPLETE.json').read_text(encoding='utf-8'))
    if cdoc['run_config_units']!=len(configs)*len(doc['seeds'][stage]):
        raise RuntimeError('Stage unit count mismatched')
    m=pd.read_csv(p/'MNIST_PER_RUN.csv')
    x=pd.read_csv(p/'XBIT_PER_RUN.csv')
    lamlist=doc['stage_lambdas'][stage]
    expected_m={(c['id'],seed,lam) for c in configs for seed in doc['seeds'][stage] for lam in lamlist}
    expected_x={(c['id'],seed,condition[0],lam) for c in configs for seed in doc['seeds'][stage]
                for condition in CONDITIONS for lam in lamlist}
    real_m={(r.config_id,int(r.run_seed),round(float(r['lambda']),2)) for _,r in m.iterrows()}
    real_x={(r.config_id,int(r.run_seed),r.condition,round(float(r['lambda']),2)) for _,r in x.iterrows()}
    if len(m)!=len(expected_m) or real_m!=expected_m:raise RuntimeError('MNIST score row duplication/omission')
    if len(x)!=len(expected_x) or real_x!=expected_x:raise RuntimeError('X-bit score row duplication/omission')
    if stage=='screen' and ('mnist_test' in m.columns or 'test_accuracy' in m.columns):
        raise RuntimeError('Stage A must not contain official MNIST test metrics')
    p_protocol=Protocol(side=24,input_bit_count=5,reservoir_updates_per_token=2,
                        pooled_block=3,alpha_ridge=10,fold_seed=90311,cv_folds=4)
    expected_folds=standard_folds(p_protocol)
    checked_readouts=0;checked_mnist=0;reference_splits={};sites_reference={}
    for seed in doc['seeds'][stage]:
        for c in configs:
            xp=stage_unit_path(p,c,seed,'XBIT');mp=stage_unit_path(p,c,seed,'MNIST')
            sp=stage_rows_path(p,c,seed)
            info=json.loads(sp.read_text(encoding='utf-8'))
            if (info['config_id']!=c['id'] or info['seed']!=seed or
                info['xbit_sha256']!=file_sha(xp) or info['mnist_sha256']!=file_sha(mp)):
                raise RuntimeError('Unit digest/identity failure')
            with np.load(xp,allow_pickle=False) as z:
                folds=z['folds'];assert np.array_equal(folds,expected_folds)
                for label,d,fraction in CONDITIONS:
                    tag=label.replace('/','_')
                    bits=z[f'bits_{tag}'];sites=z[f'sites_{tag}']
                    _,reconstructed=token_schedule(d)
                    if not np.array_equal(bits,reconstructed):raise RuntimeError('Bit source changed')
                    expected_sites=injection_site_prefix(24,fraction,seed_id(stage,seed),15113)
                    if not np.array_equal(sites,expected_sites):raise RuntimeError('Input site mapping mismatch')
                    sitekey=(seed,label)
                    if sitekey in sites_reference and not np.array_equal(sites_reference[sitekey],sites):
                        raise RuntimeError('Input sites differ across configurations')
                    sites_reference[sitekey]=sites.copy()
                    if not np.array_equal(sites[:len(sites_reference[(seed,'20/30' if fraction==.3 else '20/60')])],
                                          sites_reference[(seed,'20/30' if fraction==.3 else '20/60')]):
                        raise RuntimeError('Input site prefix failure')
                    for lam in lamlist:
                        lk=f'{tag}_{int(round(lam*100)):03d}'
                        delayed=z[f'delayed_{lk}'];immediate=z[f'immediate_{lk}']
                        shared=readout_shared(delayed,bits,folds,10.0)
                        position=readout_by_position(delayed,bits,folds,10.0)
                        pim=readout_shared(immediate,bits,folds,10.0)
                        if not np.array_equal(z[f'pred_shared_{lk}'],shared) or not np.array_equal(z[f'pred_position_{lk}'],position) or not np.array_equal(z[f'pred_immediate_{lk}'],pim):
                            raise RuntimeError('Xbit saved predictions not reproducible from features')
                        r=x[(x.config_id==c['id'])&(x.run_seed==seed)&(x.condition==label)&(np.isclose(x['lambda'],lam))].iloc[0]
                        for field,pred in [('memory',shared),('position',position),('immediate',pim)]:
                            close(r[field],np.mean(pred==bits),field)
                        close(r['exact_word'],np.mean(np.all(shared==bits,axis=1)),'exact word')
                        for j in range(5):close(r[f'bit_{j+1}'],np.mean(position[:,j]==bits[:,j]),'bit')
                        checked_readouts+=3
            with np.load(mp,allow_pickle=False) as z:
                if str(z['config_id'])!=c['id']:raise RuntimeError('MNIST unit identity mismatch')
                tr=z['train_indices'];va=z['val_indices'];yv=z['val_y_true']
                if len(set(tr)&set(va)) or len(tr)!=doc['mnist']['screen_train' if stage=='screen' else 'final_train']:
                    raise RuntimeError('MNIST train/val sizes or overlap inconsistent')
                if len(va)!=doc['mnist']['screen_val' if stage=='screen' else 'final_val']:
                    raise RuntimeError('MNIST val size inconsistent')
                if doc['mode']=='OFFICIAL_MNIST' and max(tr.max(),va.max())>=60000:
                    raise RuntimeError('Official train pool violation')
                if stage=='screen':
                    if any('test' in key.lower() for key in z.files):
                        raise RuntimeError('Screen stage leaked official test representations/labels')
                    ttuple=(tr,va)
                else:
                    te=z['test_indices'];yt=z['test_y_true']
                    if len(te)!=doc['mnist']['final_test'] or len(set(tr)&set(te)) or len(set(va)&set(te)):
                        raise RuntimeError('MNIST test size/partition violation')
                    if doc['mode']=='OFFICIAL_MNIST' and min(te)<60000:
                        raise RuntimeError('MNIST test partition not official')
                    ttuple=(tr,va,te)
                if seed in reference_splits:
                    if not all(np.array_equal(a,b) for a,b in zip(reference_splits[seed],ttuple)):
                        raise RuntimeError('MNIST splits vary across configurations')
                else:reference_splits[seed]=tuple(a.copy() for a in ttuple)
                for lam in lamlist:
                    k=int(round(lam*100));pv=z[f'val_pred_{k:03d}']
                    r=m[(m.config_id==c['id'])&(m.run_seed==seed)&(np.isclose(m['lambda'],lam))].iloc[0]
                    close(r.mnist_val,np.mean(pv==yv),'MNIST validation')
                    if stage!='screen':
                        pt=z[f'test_pred_{k:03d}']
                        close(r.mnist_test,np.mean(pt==yt),'MNIST test')
                    checked_mnist+=1
    receipt={'status':'PASS','stage':stage,'publication_eligible':doc['mode']=='OFFICIAL_MNIST' and stage!='screen',
      'validation_only':stage=='screen', 'configurations':len(configs),'runs':len(doc['seeds'][stage]),
      'lambda_levels':len(lamlist),'xbit_readouts_replayed':checked_readouts,
      'mnist_accuracy_rows_replayed':checked_mnist,'test_selected':False,
      'design_sha256':digest(doc),'data_file_hashes':{'mnist':file_sha(p/'MNIST_PER_RUN.csv'),
                                                    'xbit':file_sha(p/'XBIT_PER_RUN.csv')},
      'limitations':doc['interpretation_limits']}
    save_json(p/'VERIFY_PASS.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='limitations'},indent=2),flush=True)
    return receipt
