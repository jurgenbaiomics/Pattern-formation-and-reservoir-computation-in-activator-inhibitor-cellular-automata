"""Four source-informed X-bit challenge variants on the unchanged AI update rule.

New, corrected information injection experiment. This is NOT a reconstruction of the
old compiled C++ outputs and does not use the legacy weighted score Wd.
"""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
import numpy as np
import warnings
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from fresh_xmem import (Protocol,Config,all_sequences,standard_folds,update,inject_overwrite,
                         SIGNS,DISTRACTOR,CUE)
from five_probe_design import check_lock,LAMBDAS,XBIT_CONDITIONS,write_json,digest


def token_schedule(distractors:int):
    """30/70 tokens, matching archival task contents, not original continuous-state reset."""
    if distractors not in (19,59):raise ValueError('Only original 20/60 horizon task files accepted')
    bits=all_sequences()
    length=5+distractors+1+5
    tok=np.zeros((length,32,4),dtype=np.int8)
    for t in range(5):tok[t]=np.array([SIGNS[int(b)] for b in bits[:,t]],dtype=np.int8)
    tok[5:5+distractors]=np.asarray(DISTRACTOR,dtype=np.int8)
    tok[5+distractors]=np.asarray(CUE,dtype=np.int8)
    tok[-5:]=np.asarray(DISTRACTOR,dtype=np.int8)
    return tok,bits


def check_historical_tokens(root:Path,distractors:int):
    """Check each recreated task episode against archived input-file tokens and labels.

    Original files can permute episode order, so compare entire episode multisets.
    """
    filename=root/'historical_inputs'/f'5_bit_{distractors+1}_dist_32'
    if not filename.is_file():raise RuntimeError(f'Missing reference X-bit tokens: {filename}')
    raw=filename.read_text(encoding='utf-8').strip().split('\n\n')
    original=[]
    for episode in raw:
        lines=[q.split() for q in episode.splitlines() if q.strip()]
        if len(lines)!=5+distractors+1+5:raise RuntimeError('Historical episode length mismatch')
        tok=np.asarray([[int(z) for z in line[0]] for line in lines],dtype=np.int8)
        bit=np.asarray([1 if line[1]=='100' else 0 for line in lines[-5:]],dtype=np.int8)
        if any(l[1] not in ('001','010','100') for l in lines):raise RuntimeError('Unexpected target encoding')
        original.append((''.join(str(i) for i in tok.ravel()),tuple(bit.tolist())))
    generated,bits=token_schedule(distractors)
    expected=[(''.join(str(i) for i in generated[:,k,:].ravel()),tuple(bits[k].tolist())) for k in range(32)]
    if sorted(expected)!=sorted(original):raise RuntimeError('Original task tokens/labels differ from recreated schedule')
    return True


def injection_site_prefix(side, fraction, seed, input_mask_seed):
    n=side*side
    m=4*(int(fraction*n/4)+1)  # precise historical m formula; fraction nominal
    if m>n:raise ValueError('Requested mask exceeds lattice')
    rng=np.random.default_rng(int(input_mask_seed)+int(seed))
    return rng.permutation(n)[:m].astype(np.int32)


def response_features(cfg:Config,p:Protocol,sites:np.ndarray,tokens:np.ndarray):
    n=tokens.shape[1];length=tokens.shape[0];N=p.side;pooled=N//p.pooled_block
    if sites.ndim!=1:raise ValueError('Need one fixed projection per run')
    x=np.zeros((n,N,N),dtype=np.float64)
    immediate=np.empty((n,5,pooled*pooled),dtype=np.float32)
    delayed=np.empty_like(immediate)
    cue=np.empty((n,pooled*pooled),dtype=np.float32)
    site_batch=np.broadcast_to(sites,(n,len(sites)))
    for t in range(length):
        inject_overwrite(x,tokens[t],site_batch)
        for _ in range(p.reservoir_updates_per_token):x=update(x,cfg)
        if t<5 or t==length-6 or t>=length-5:
            b=p.pooled_block
            feature=x.reshape(n,pooled,b,pooled,b).mean(axis=(2,4)).reshape(n,-1)
            if t<5:immediate[:,t]=feature
            if t==length-6:cue[:]=feature
            if t>=length-5:delayed[:,t-(length-5)]=feature
    if not (np.isfinite(immediate).all() and np.isfinite(delayed).all() and np.isfinite(cue).all()):
        raise RuntimeError('Nonfinite X-bit readout features: CA must not be silently clipped')
    return delayed,immediate,cue


def _is_scaler_overflow(error):
    """Only recover *numerical* scaler errors, never shape/model errors."""
    return isinstance(error,(ValueError,FloatingPointError,OverflowError)) and any(
        key in str(error).lower() for key in
        ('input x contains', 'too large for dtype', 'non-finite', 'nonfinite', 'overflow', 'underflow')
    )


def _stable_readout_for_numerical_overflow(train_x, train_y, test_x, alpha):
    """Float64 readout rescue for float32 subnormal-feature scaling failures.

    The CA states and saved float32 feature arrays are untouched. All means and
    scales are FIT ON TRAINING ONLY. Columns whose fitted scale is below the
    minimum *normal* float32 magnitude cannot be reliably standardised in
    float32; leave such near-zero columns in raw units, avoiding amplification
    of subnormal quantization to order-one synthetic signals.
    """
    xx=np.asarray(train_x,dtype=np.float64)
    xt=np.asarray(test_x,dtype=np.float64)
    if not (np.isfinite(xx).all() and np.isfinite(xt).all()):
        raise RuntimeError('Non-finite raw readout features; no numerical recovery allowed')
    sc=StandardScaler().fit(xx)
    nonnormal=sc.scale_<np.finfo(np.float32).tiny
    if np.any(nonnormal):
        sc.scale_[nonnormal]=1.0
    xtr=sc.transform(xx)
    xte=sc.transform(xt)
    if not (np.isfinite(xtr).all() and np.isfinite(xte).all()):
        raise RuntimeError('Non-finite data after float64 readout rescue')
    model=Ridge(alpha=float(alpha))
    model.fit(xtr,train_y)
    yhat=model.predict(xte)
    if not np.isfinite(yhat).all():
        raise RuntimeError('Non-finite predictions after float64 readout rescue')
    return (yhat>=.5).astype(np.int8)


def readout_shared(features,bits,folds,alpha):
    """One readout for all five response slots, same as earlier corrected XMEM bridge."""
    if features.shape!=(32,5,64) or bits.shape!=(32,5):raise ValueError('Bad X-bit dimensions')
    pred=np.empty_like(bits)
    for f in range(4):
        tr=folds!=f;te=folds==f
        if tr.sum()!=24 or te.sum()!=8:raise RuntimeError('Unbalanced folds')
        X=features[tr].reshape(-1,64)
        Y=bits[tr].reshape(-1)
        scaler=StandardScaler()
        model=Ridge(alpha=float(alpha))
        Xtest=features[te].reshape(-1,64)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=RuntimeWarning,
                    message=r'(overflow|divide by zero|invalid value) encountered in divide')
                model.fit(scaler.fit_transform(X),Y)
                yhat=(model.predict(scaler.transform(Xtest))>=.5).astype(np.int8)
        except (ValueError,FloatingPointError,OverflowError) as error:
            if not _is_scaler_overflow(error):raise
            yhat=_stable_readout_for_numerical_overflow(X,Y,Xtest,alpha)
        pred[te]=yhat.reshape(-1,5)
    return pred


def readout_by_position(features,bits,folds,alpha):
    """Supplementary diagnostic: separate supervised readouts for each known output slot.

    No labels from a held-out episode enter fitting. Cannot be compared directly with
    the historical single-output readout: it has five sets of readout coefficients.
    """
    if features.shape!=(32,5,64):raise ValueError('Bad X-bit dimensions')
    pred=np.empty_like(bits)
    for f in range(4):
        tr=folds!=f;te=folds==f
        for j in range(5):
            scaler=StandardScaler();model=Ridge(alpha=float(alpha))
            Xtrain=features[tr,j,:];Xtest=features[te,j,:]
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',category=RuntimeWarning,
                        message=r'(overflow|divide by zero|invalid value) encountered in divide')
                    model.fit(scaler.fit_transform(Xtrain),bits[tr,j])
                    yhat=(model.predict(scaler.transform(Xtest))>=.5).astype(np.int8)
            except (ValueError,FloatingPointError,OverflowError) as error:
                if not _is_scaler_overflow(error):raise
                yhat=_stable_readout_for_numerical_overflow(Xtrain,bits[tr,j],Xtest,alpha)
            pred[te,j]=yhat
    return pred


def run(out:Path,root:Path):
    doc=check_lock(out,root)
    dest=out/'XBIT'
    if dest.exists():raise RuntimeError('XBIT output exists; refusing overwrite')
    dest.mkdir()
    spec=doc['xbit'];g=doc['geometry']
    p=Protocol(side=spec['side'],input_bit_count=5,reservoir_updates_per_token=2,
               pooled_block=spec['pooled_block'],alpha_ridge=spec['alpha_ridge'],
               fold_seed=spec['fold_seed'],cv_folds=4)
    folds=standard_folds(p)
    for _,d,_ in XBIT_CONDITIONS:check_historical_tokens(root,d)
    rows=[]
    for run_no in range(1,doc['runs']+1):
        seed=doc['memory_base_seed']+997*run_no
        for label,d,fraction in XBIT_CONDITIONS:
            tokens,bits=token_schedule(d)
            sites=injection_site_prefix(p.side,fraction,seed,spec['input_mask_seed'])
            arrays={'bits':bits,'folds':folds,'input_sites':sites}
            condition_dir=dest/label.replace('/','_')
            condition_dir.mkdir(exist_ok=True)
            for lam in LAMBDAS:
                cfg=Config(f'FIXED_{lam:.2f}','step',lam,'FIXED',g['Ra'],g['Ri'],g['Wa'],g['Wi'])
                delayed,immediate,cue=response_features(cfg,p,sites,tokens)
                shared=readout_shared(delayed,bits,folds,p.alpha_ridge)
                position=readout_by_position(delayed,bits,folds,p.alpha_ridge)
                pim=readout_shared(immediate,bits,folds,p.alpha_ridge)
                # Float precision threshold for descriptive state uniqueness, not a capacity bound.
                cue_distinct=np.unique(np.round(cue,decimals=7),axis=0).shape[0]
                code=int(round(lam*100))
                for key,value in [('delayed',delayed),('immediate',immediate),('cue',cue),
                                  ('pred_shared',shared),('pred_position',position),('pred_immediate',pim)]:
                    arrays[f'{key}_{code:03d}']=value
                row={'run':run_no,'condition':label,'nominal_horizon':d+1,'distractors':d,
                     'write_density':fraction,'actual_fraction':len(sites)/(p.side*p.side),'lambda':lam,
                     'memory_accuracy':float(np.mean(shared==bits)),
                     'position_accuracy':float(np.mean(position==bits)),
                     'immediate_accuracy':float(np.mean(pim==bits)),
                     'exact_5bit_shared':float(np.mean(np.all(shared==bits,axis=1))),
                     'exact_5bit_position':float(np.mean(np.all(position==bits,axis=1))),
                     'cue_distinct_states_round7':int(cue_distinct),
                     'episodes':32,'folds':4,'seed':seed,'geometry':'Ra4_Ri2_Wa0.30_Wi0.60'}
                for j in range(5):
                    row[f'shared_bit_{j+1}']=float(np.mean(shared[:,j]==bits[:,j]))
                    row[f'position_bit_{j+1}']=float(np.mean(position[:,j]==bits[:,j]))
                rows.append(row)
            np.savez_compressed(condition_dir/f'run_{run_no:03d}_features_predictions.npz',**arrays)
            print(f'XBIT run {run_no}/{doc["runs"]} condition {label} complete',flush=True)
    frame=pd.DataFrame(rows).sort_values(['condition','run','lambda'])
    frame.to_csv(dest/'XBIT_FOUR_CONDITIONS_PER_RUN.csv',index=False,float_format='%.12g')
    write_json(dest/'COMPLETE.json',{'status':'SIMULATED','run_count':doc['runs'],
         'conditions':[q[0] for q in XBIT_CONDITIONS], 'rows':len(frame),
         'design_sha256':digest(doc),'historical_data_read_only':True})

if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parent)
