#!/usr/bin/env python3
"""Supplementary Figures S1-S3 for the source-faithful MNIST R1-05 study.

Scientific guardrails:
 * verified frozen validation-selected test predictions only;
 * one test evaluation per group per seed; no post-test selection;
 * paired controls at the validation-selected AI geometry/readout penalty;
 * parameter robustness figure uses TRAIN activity and VALIDATION accuracy only;
 * synthetic smoke results can be plotted only with --allow-synthetic and large warning.

No changes are made to R1-05's frozen CA, inputs, readout, or selection code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# Plotting deliberately does not import PyTorch or scikit-learn. On some Windows
# Conda installations, loading those libraries after matplotlib activates a second
# libiomp5md.dll OpenMP runtime and terminates the process (OMP Error #15).
# Execute the FROZEN verifier in a separate Python process instead.

def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

# Frozen display labels only. They are cross-checked against the verified design
# document before any scientific figure can be generated.
CONFIGS = tuple(SimpleNamespace(**d) for d in (
    dict(name='N1', Ra=1, Ri=3, Wa=0.2, Wi=0.8, lb=0.4, nested=True),
    dict(name='N2', Ra=1, Ri=3, Wa=0.2, Wi=0.8, lb=0.8, nested=True),
    dict(name='A1', Ra=4, Ri=2, Wa=0.3, Wi=0.6, lb=0.4, nested=False),
    dict(name='A2', Ra=4, Ri=2, Wa=0.3, Wi=0.6, lb=0.8, nested=False),
    dict(name='A3', Ra=4, Ri=2, Wa=0.3, Wi=0.6, lb=1.0, nested=False),
    dict(name='A4', Ra=4, Ri=2, Wa=0.3, Wi=0.6, lb=1.2, nested=False),
    dict(name='A5', Ra=3, Ri=2, Wa=0.3, Wi=0.6, lb=0.8, nested=False),
    dict(name='A6', Ra=4, Ri=3, Wa=0.3, Wi=0.6, lb=0.8, nested=False),
))

def run_frozen_verifier_separately(root, path):
    # Keep the author-verified source pipeline and data provenance checks intact.
    cmd = [sys.executable, str(root / 'r105_run.py'), 'verify', '--out', str(path)]
    proc = subprocess.run(cmd, cwd=str(root), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError('Frozen R1-05 verifier failed in isolated process.\n'
                           + proc.stdout[-4000:] + '\n' + proc.stderr[-4000:])
    receipt_path = path / 'VERIFICATION_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if receipt.get('status') != 'PASS':
        raise RuntimeError('Frozen R1-05 verifier did not return PASS')
    print('Independent frozen verifier: PASS (separate process)', flush=True)
    return receipt

REQUIRED_GROUPS = ("AI_NON_NESTED", "AI_NESTED", "LEAK_MATCHED", "LINEAR_MATCHED",
                   "RANDOM_CA_MATCHED", "RAW_LOGREG")
FAMILY_ORDER = ("AI_NON_NESTED", "AI_NESTED", "LEAK", "LINEAR", "RANDOM_CA",
                "IDENTITY", "RAW_LOGREG", "RAW_MLP", "RAW_CNN")
LABELS = {
    "AI_NON_NESTED":"Activator-inhibitor (non-nested)",
    "AI_NESTED":"Activator-inhibitor (nested)",
    "LEAK":"Leak-only (validation selected)",
    "LINEAR":"Linear-state dynamics + pooling",
    "RANDOM_CA":"Random nonlinear CA",
    "IDENTITY":"Repeated input (identity)",
    "RAW_LOGREG":"Raw-pixel logistic regression",
    "RAW_MLP":"Raw-pixel MLP",
    "RAW_CNN":"LeNet-style CNN",
}
CTRL_KEYS = ("LEAK_MATCHED", "LINEAR_MATCHED", "RANDOM_CA_MATCHED")
CTRL_LABELS = ("Leak-only dynamics", "Linear-state dynamics + pooling", "Random nonlinear CA")


def fail_if(condition:bool,message:str):
    if condition: raise ValueError(message)


def boot_mean_ci(values, repeats=8000, seed=8407):
    """Percentile seed-resampling interval: descriptive, not population-image CI."""
    v=np.asarray(values,dtype=float)
    fail_if(v.ndim!=1 or len(v)==0 or not np.isfinite(v).all(),"Non-finite/empty bootstrap input")
    m=float(np.mean(v))
    if len(v)<2:
        return (m, float('nan'), float('nan'))
    rng=np.random.default_rng(seed)
    ind=rng.integers(0,len(v),size=(repeats,len(v)))
    means=v[ind].mean(axis=1)
    return m,float(np.quantile(means,.025)),float(np.quantile(means,.975))


def _selected_tests(test:pd.DataFrame, expected_runs:int):
    bad=set(REQUIRED_GROUPS)-set(test.group)
    fail_if(bool(bad),f"Missing necessary test groups: {sorted(bad)}")
    if 'purpose' not in test.columns:
        raise ValueError('Expected purpose column in test_scores.csv')
    sel=test[test.purpose=='validation_selected'].copy()
    dup=sel.groupby(['run','group']).size()
    fail_if(not bool((dup==1).all()),'Each run/group must have exactly one validation-selected test entry')
    for run,g in test.groupby('run'):
        for group in REQUIRED_GROUPS:
            fail_if(int((g.group==group).sum())!=1,
                    f'Group {group} absent or duplicated in run {run}')
    fail_if(int(test.run.nunique())!=expected_runs,'Seed count does not match design lock')
    fail_if(not bool(test.test_accuracy.between(0,1).all()),'Invalid test accuracy')
    return sel


def compute_pairs(test:pd.DataFrame)->pd.DataFrame:
    """No test-set winner search. Selection and matching already fixed by prior locks."""
    rows=[]
    for run,g in test.groupby('run',sort=True):
        ai=g[(g.group=='AI_NON_NESTED') & (g.purpose=='validation_selected')]
        fail_if(len(ai)!=1,f'Run {run}: expected one selected non-nested AI')
        selected=ai.iloc[0]
        for ctrl in CTRL_KEYS:
            c=g[(g.group==ctrl) & (g.purpose=='prespecified_matched_control')]
            fail_if(len(c)!=1,f'Run {run}: missing frozen control {ctrl}')
            c=c.iloc[0]
            fail_if(str(c['config'])!=str(selected['config']) or
                    abs(float(c['readout_param'])-float(selected['readout_param']))>1e-10,
                    f'Run {run}: control {ctrl} has unmatched config/readout penalty')
            fail_if(int(c.feature_dim)!=int(selected.feature_dim),
                    f'Run {run}: control {ctrl} feature dimension mismatch')
            rows.append({
                'run':int(run),'comparison':ctrl,'ai_config':str(selected['config']),
                'readout_param':float(selected['readout_param']),
                'feature_dim':int(selected.feature_dim),
                'training_positive_branch_fraction':float(selected.activity_fraction),
                'ai_heldout_accuracy':float(selected.test_accuracy),
                'control_heldout_accuracy':float(c.test_accuracy),
                'delta_accuracy':float(selected.test_accuracy)-float(c.test_accuracy)
            })
    return pd.DataFrame(rows).sort_values(['comparison','run']).reset_index(drop=True)


def load_verified(path:Path, allow_synthetic:bool=False, min_runs:int=5):
    path=Path(path).resolve()
    if not path.is_dir():raise FileNotFoundError(path)
    lock=json.loads((path/'DESIGN_LOCK.json').read_text(encoding='utf-8'))
    # Verify that the frozen R1-05 implementation used for this study matches
    # the original source files shipped alongside this plotting extension.
    root=Path(__file__).resolve().parent
    for fname,want in lock['source_hashes'].items():
        actual=(root/'original_source'/fname) if fname.startswith('mnist_rc_') else (root/fname)
        if not actual.is_file() or sha_file(actual)!=want:
            raise RuntimeError(f'Frozen implementation mismatch: {fname}')
    doc=lock['protocol']
    display_configs = [vars(c) for c in CONFIGS]
    if doc.get('configs') != display_configs:
        raise RuntimeError('Frozen configuration labels differ from the experiment design')
    mode=doc['data_mode']
    # Fail before touching the verifier on synthetic data unless explicitly in QA mode.
    if mode!='mnist' and not allow_synthetic:
        raise RuntimeError('REFUSED: synthetic smoke data cannot be used for publication figures')
    if mode=='mnist' and int(doc['runs'])<min_runs:
        raise RuntimeError(f'Refusing fewer than {min_runs} independent runs in publication mode')
    receipt=run_frozen_verifier_separately(root, path)
    # Independently verify the dataset type and frozen design SHA from the receipt.
    if receipt.get('design_sha256') != lock.get('design_sha256'):
        raise RuntimeError('Verifier design SHA does not match experiment design lock')
    if int(receipt.get('independent_runs_verified', -1)) != int(doc['runs']):
        raise RuntimeError('Verifier did not establish every seeded run')
    official=receipt.get('data_type')=='OFFICIAL_MNIST'
    if not official and not allow_synthetic:
        raise RuntimeError('REFUSED: dataset verification did not establish official MNIST')
    if not official and mode=='mnist':
        raise RuntimeError('Dataset/protocol mismatch')
    va=[];te=[];source_paths=[]
    for i in range(1,int(doc['runs'])+1):
        run_dir=path/'runs'/f'run_{i:03d}'
        vpath=run_dir/'validation_grid.csv';tpath=run_dir/'test_scores.csv'
        v=pd.read_csv(vpath);t=pd.read_csv(tpath)
        fail_if(not bool((v.run==i).all() and (t.run==i).all()),f'Run ID mismatch {i}')
        va.append(v);te.append(t);source_paths.extend([vpath,tpath,run_dir/'SELECTION_LOCK.json'])
    val=pd.concat(va,ignore_index=True)
    test=pd.concat(te,ignore_index=True)
    selected=_selected_tests(test,int(doc['runs']))
    return dict(path=path,document=doc,receipt=receipt,official=official,
                synthetic=not official,val=val,test=test,selected=selected,
                paired=compute_pairs(test),source_paths=source_paths,
                design_sha256=lock['design_sha256'])


def setup_style():
    plt.rcParams.update({
        'font.size':9, 'axes.titlesize':10.3, 'axes.labelsize':9.2,
        'figure.titlesize':11.8, 'axes.spines.top':False,
        'axes.spines.right':False, 'pdf.fonttype':42,
        'savefig.facecolor':'white', 'figure.facecolor':'white',
        'axes.grid':False
    })


def annotate_qa(fig,synthetic):
    if synthetic:
        fig.text(.5,.50,'SYNTHETIC SOFTWARE QA - NOT MNIST',fontsize=19,
                 fontweight='bold',alpha=.21,rotation=16,ha='center',va='center')
        fig.text(.5,.012,'QA ONLY - NOT FOR SCIENTIFIC INTERPRETATION',
                 fontsize=10,ha='center',weight='bold')


def save_figure(fig,out:Path,stem:str,synthetic:bool):
    annotate_qa(fig,synthetic)
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/f'{stem}.pdf',bbox_inches='tight')
    fig.savefig(out/f'{stem}.png',dpi=240,bbox_inches='tight')
    plt.close(fig)


def plot_s1(primary,out:Path):
    sel=primary['selected'];syn=primary['synthetic']
    groups=[g for g in FAMILY_ORDER if g in set(sel.group)]
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(14.3,5.2),gridspec_kw={'width_ratios':[1.15,1]})
    outrows=[]
    for pos,group in enumerate(groups):
        ss=sel[sel.group==group].sort_values('run')
        x=100.0*ss.test_accuracy.to_numpy(float)
        mean,lo,hi=boot_mean_ci(x,seed=7310+pos)
        rng=np.random.default_rng(2100+pos)
        jitter=rng.uniform(-.13,.13,len(x))
        ax.scatter(x,np.full(len(x),pos)+jitter,alpha=.33,s=26,marker='o',zorder=2)
        if np.isfinite(lo):
            ax.plot([lo,hi],[pos,pos],lw=3.2,solid_capstyle='round',zorder=3)
        ax.scatter([mean],[pos],marker='D',s=52,zorder=4)
        outrows.append(dict(group=group,n_runs=len(x),mean_test_accuracy=mean/100,
                            bootstrap_ci95_low=lo/100 if np.isfinite(lo) else None,
                            bootstrap_ci95_high=hi/100 if np.isfinite(hi) else None))
    ax.set_yticks(range(len(groups)),[LABELS[g] for g in groups])
    ax.invert_yaxis()
    lim=sel.test_accuracy.to_numpy(float)*100
    ax.set_xlim(max(0,float(np.min(lim))-8),min(101.5,float(np.max(lim))+8))
    ax.set_xlabel('Untouched MNIST test accuracy (%)')
    ax.set_title('(A) Validation-selected method families')
    ax.grid(axis='x',alpha=.18)
    ax.set_axisbelow(True)
    # Panel B: show the validation/test generalization gap by seed; no test-based re-selection.
    ai=sel[sel.group=='AI_NON_NESTED'].sort_values('run')
    runs=ai.run.to_numpy(int)
    ax2.plot(runs,100*ai.val_accuracy.to_numpy(float),marker='o',label='Selection validation')
    ax2.plot(runs,100*ai.test_accuracy.to_numpy(float),marker='s',label='Untouched test')
    for _,r in ai.iterrows():
        ax2.plot([int(r['run'])]*2,[100*float(r.val_accuracy),100*float(r.test_accuracy)],
                 lw=.8,alpha=.38)
    ax2.set_xticks(runs)
    ax2.set_xlabel('Independent seeded run')
    ax2.set_ylabel('Non-nested AI classification accuracy (%)')
    ax2.set_title('(B) Validation versus held-out test by run')
    ax2.grid(alpha=.18)
    v=np.r_[100*ai.val_accuracy.to_numpy(float),100*ai.test_accuracy.to_numpy(float)]
    ax2.set_ylim(max(0,float(v.min())-7),min(100.7,float(v.max())+2))
    ax2.legend(fontsize=8.5,frameon=False,loc='best')
    fig.suptitle('Supplementary Figure S1  |  MNIST validation-selected generalisation',y=.985)
    fig.text(.5,.057,'Diamonds: run means; thick lines: descriptive 95% run-bootstrap intervals; '
             'small circles: individual seeded runs. Test data never selected models.',
             ha='center',fontsize=8.3)
    fig.tight_layout(rect=(0,.10,1,.92),w_pad=3)
    save_figure(fig,out,'Figure_S1_validation_selected_accuracy',syn)
    return pd.DataFrame(outrows)


def plot_s2(primary,out:Path):
    pairs=primary['paired'];syn=primary['synthetic']
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(13.7,4.75),gridspec_kw={'width_ratios':[1.07,1]})
    recs=[]
    for pos,key in enumerate(CTRL_KEYS):
        dat=pairs[pairs.comparison==key].sort_values('run')
        x=100*dat.delta_accuracy.to_numpy(float)
        m,lo,hi=boot_mean_ci(x,seed=508+pos)
        rng=np.random.default_rng(4081+pos)
        jitter=rng.uniform(-.10,.10,len(x))
        ax.scatter(x,np.full(len(x),pos)+jitter,alpha=.40,s=28,zorder=2)
        if np.isfinite(lo):ax.plot([lo,hi],[pos,pos],lw=3.3,zorder=3)
        ax.scatter([m],[pos],marker='D',s=60,zorder=4)
        recs.append(dict(comparison=key,n_runs=len(x),
            mean_paired_delta_pp=m,bootstrap_ci95_low_pp=lo if np.isfinite(lo) else None,
            bootstrap_ci95_high_pp=hi if np.isfinite(hi) else None))
    ax.axvline(0,color='.36',lw=1.2,ls='--')
    ax.set_yticks(range(3),CTRL_LABELS)
    ax.invert_yaxis()
    ax.set_xlabel('Source-faithful AI minus matched control (percentage points)')
    dmax=max(1.0,float(np.max(np.abs(100*pairs.delta_accuracy.to_numpy(float))))*1.20)
    ax.set_xlim(-dmax,dmax)
    ax.set_title('(A) Same input, config, feature width and readout')
    ax.grid(axis='x',alpha=.18)
    ax.set_axisbelow(True)
    leak=pairs[pairs.comparison=='LEAK_MATCHED']
    activity=leak.training_positive_branch_fraction.to_numpy(float)
    delta=100*leak.delta_accuracy.to_numpy(float)
    ax2.scatter(activity,delta,s=52)
    for r in leak.itertuples():
        ax2.annotate(f'{r.run}: {r.ai_config}',
           (r.training_positive_branch_fraction,100*r.delta_accuracy),
           xytext=(5,5),textcoords='offset points',fontsize=8)
    ax2.axhline(0,color='.36',lw=1.1,ls='--')
    ax2.set_xlim(-.04,1.04)
    ax2.set_xlabel('Observed positive-balance updates B>0 (training trajectories)')
    ax2.set_ylabel('AI versus matched leak-only (percentage points)')
    yl=max(1.0,float(np.max(np.abs(delta)))*1.3)
    ax2.set_ylim(-yl,yl)
    ax2.set_title('(B) Branch activity does not imply performance gain')
    ax2.grid(alpha=.18)
    fig.suptitle('Supplementary Figure S2  |  Contribution of activator-inhibitor dynamics',y=.985)
    fig.text(.5,.057,'Paired seed-level contrasts use one validation-selected non-nested AI configuration per run. '
             'Intervals resample runs, not individual images.',ha='center',fontsize=8.1)
    fig.tight_layout(rect=(0,.10,1,.92),w_pad=3.0)
    save_figure(fig,out,'Figure_S2_matched_mechanistic_controls',syn)
    return pd.DataFrame(recs)


def parameter_table(primary):
    v=primary['val']
    va=v[v.model=='ai'].copy()
    if len(va)==0:raise ValueError('Missing validation AI sweep')
    # Regularisation grid was fixed in advance. Taking its within-configuration maximum
    # is for descriptive VALIDATION landscape only; no test values are consulted.
    co=va.groupby(['run','config'],as_index=False).agg(
        validation_accuracy=('val_accuracy','max'),
        training_positive_branch_fraction=('activity_fraction','mean'))
    configs=[c.name for c in CONFIGS]
    runs=sorted(primary['val'].run.unique().tolist())
    fail_if(len(co)!=len(configs)*len(runs),'Incomplete AI config by run validation matrix')
    table=co.pivot(index='config',columns='run',values='validation_accuracy').reindex(configs)
    act=co.pivot(index='config',columns='run',values='training_positive_branch_fraction').reindex(configs)
    fail_if(bool(table.isna().any().any() or act.isna().any().any()),'Missing validation or activity cell')
    return co,table,act


def plot_s3(primary,out:Path):
    syn=primary['synthetic']
    co,table,act=parameter_table(primary)
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(14.2,5.5),gridspec_kw={'width_ratios':[1.04,1]})
    # Preserve full validation profile, never test accuracy.
    arr=table.to_numpy(float)
    if not np.isfinite(arr).all():raise ValueError('Non-finite parameter validation matrix')
    lo=max(0.,float(np.nanmin(arr))-.03);hi=min(1.,float(np.nanmax(arr))+.03)
    if hi-lo < .005:
        lo=max(0.,float(np.nanmin(arr))-.05)
        hi=min(1.,float(np.nanmax(arr))+.005)
    if hi<=lo:lo,hi=0,1
    im=ax.imshow(100*arr,aspect='auto',vmin=100*lo,vmax=100*hi,cmap='viridis')
    names=[f'{c.name}  R={c.Ra}/{c.Ri}, λ={c.lb:g}' for c in CONFIGS]
    ax.set_yticks(range(len(CONFIGS)),names)
    ax.set_xticks(range(len(table.columns)),[str(s) for s in table.columns])
    ax.set_xlabel('Seeded validation run')
    ax.set_title('(A) Prespecified CA validation parameter landscape')
    # Circle the per-run validation winner from AI_NON_NESTED selection, not a test winner.
    selected=primary['selected']
    ai=selected[selected.group=='AI_NON_NESTED']
    for r in ai.itertuples():
        if r.config in table.index and r.run in table.columns:
            ci=list(table.columns).index(r.run)
            ri=list(table.index).index(r.config)
            ax.scatter([ci],[ri],s=130,facecolors='none',edgecolors='white',linewidths=1.4)
    fig.colorbar(im,ax=ax,fraction=.045,pad=.025,label='Validation accuracy (%)')

    means=act.mean(axis=1).to_numpy(float)
    std=act.std(axis=1,ddof=1).fillna(0.).to_numpy(float)
    yy=np.arange(len(CONFIGS))
    ax2.errorbar(means,yy,xerr=std,fmt='o',capsize=3,lw=1.5)
    ax2.axvline(0,color='.45',lw=1,ls='--')
    ax2.set_yticks(yy,[c.name for c in CONFIGS]);ax2.invert_yaxis()
    ax2.set_xlim(-.04,1.04)
    ax2.set_xlabel('Fraction with B>0 (training; mean ± seed SD)')
    ax2.set_title('(B) Measured nonlinear-branch activity')
    ax2.grid(axis='x',alpha=.2)
    fig.suptitle('Supplementary Figure S3  |  Validation robustness and CA activity',y=.985)
    fig.text(.5,.057,'White circles: validation-selected non-nested AI configurations. '
             'Heatmap shows max validation accuracy across the frozen readout penalty grid. '
             'No test-set scores used.',ha='center',fontsize=8.2)
    fig.tight_layout(rect=(0,.10,1,.91),w_pad=2.3)
    save_figure(fig,out,'Figure_S3_validation_robustness_and_activity',syn)
    co.to_csv(out/'S3_VALIDATION_AND_ACTIVITY.csv',index=False)
    return co


def plot_optional_multisize(primary,additional:list,out:Path):
    """Optional non-paired descriptive curve; each size was independently validation-selected."""
    bundles=[primary]+list(additional)
    doc0=primary['document']
    forbidden={'train_n','val_n','test_n','runs','base_seed'}
    base={k:v for k,v in doc0.items() if k not in forbidden}
    rows=[]
    for b in bundles:
        doc=b['document']
        other={k:v for k,v in doc.items() if k not in forbidden}
        fail_if(other!=base,'Incompatible source/protocol/method families across sample-size studies')
        fail_if(b['synthetic']!=primary['synthetic'],'Cannot mix synthetic and real MNIST')
        sub=b['selected']
        for group in FAMILY_ORDER:
            gg=sub[sub.group==group]
            if len(gg)==0:continue
            mean,lo,hi=boot_mean_ci(100*gg.test_accuracy.to_numpy(float),
                                     seed=11800+int(doc['train_n'])+len(group))
            rows.append(dict(train_n=int(doc['train_n']),group=group,n_runs=len(gg),
                             mean_accuracy_percent=mean,ci95_low_percent=lo,
                             ci95_high_percent=hi))
    df=pd.DataFrame(rows)
    fail_if(df.train_n.nunique()<2,'Need two or more different preplanned train sizes')
    fail_if(df[['train_n','group']].duplicated().any(),'Duplicate train size and group')
    fig,ax=plt.subplots(figsize=(9.3,5.5))
    keys=['AI_NON_NESTED','AI_NESTED','LEAK','RANDOM_CA','RAW_LOGREG','RAW_MLP','RAW_CNN']
    for group in keys:
        g=df[df.group==group].sort_values('train_n')
        if g.empty:continue
        x=g.train_n.to_numpy(int);y=g.mean_accuracy_percent.to_numpy(float)
        ax.plot(x,y,marker='o',label=LABELS[group])
        if np.isfinite(g.ci95_low_percent.to_numpy(float)).all():
            ax.fill_between(x,g.ci95_low_percent,g.ci95_high_percent,alpha=.12)
    ax.set_xticks(sorted(df.train_n.unique().tolist()))
    ax.set_xlabel('Training examples, excluding validation images')
    ax.set_ylabel('Untouched official-MNIST test accuracy (%)')
    ax.set_title('Supplementary Figure S1b  |  Preplanned training-sample-size profile')
    ax.grid(alpha=.2)
    ax.legend(ncol=2,fontsize=7.9,frameon=False)
    fig.text(.5,.055,'Separate validation selections at each sample size; cross-size points are not paired. '
             'Seed-bootstrap intervals are descriptive.',ha='center',fontsize=8.1)
    fig.tight_layout(rect=(0,.10,1,.94))
    save_figure(fig,out,'Figure_S1b_optional_training_sample_sizes',primary['synthetic'])
    df.to_csv(out/'S1b_SAMPLE_SIZE_ACCURACY.csv',index=False)
    return df


def make_all(primary_dir,out_dir,additional_dirs=(),allow_synthetic=False):
    setup_style()
    main=load_verified(Path(primary_dir),allow_synthetic=allow_synthetic)
    extras=[]
    for p in additional_dirs:
        extras.append(load_verified(Path(p),allow_synthetic=allow_synthetic))
    out=Path(out_dir).resolve()
    fail_if(out==main['path'] or out in [a['path'] for a in extras],
            'Output folder must not overwrite an experiment results directory')
    out.mkdir(parents=True,exist_ok=True)
    s1=plot_s1(main,out);s1.to_csv(out/'S1_VALIDATION_SELECTED_ACCURACY.csv',index=False)
    s2=plot_s2(main,out);s2.to_csv(out/'S2_PAIRED_CONTROL_EFFECTS.csv',index=False)
    plot_s3(main,out)
    if extras:plot_optional_multisize(main,extras,out)
    sources=[main]+extras
    digests={str(path):sha_file(path) for b in sources for path in b['source_paths']}
    meta={
      'status':'PASS_SOFTWARE_QA_ONLY' if main['synthetic'] else 'PLOTS_COMPLETE_OFFICIAL_MNIST',
      'publication_eligible':bool(main['official'] and all(e['official'] for e in extras)),
      'primary_output_directory':str(main['path']),
      'additional_sample_size_directories':[str(e['path']) for e in extras],
      'independent_runs':int(main['document']['runs']),
      'train_n':int(main['document']['train_n']),
      'val_n':int(main['document']['val_n']),
      'test_n':int(main['document']['test_n']),
      'design_sha256':main['design_sha256'],
      'code_sha256':sha_file(Path(__file__)),
      'source_input_sha256':digests,
      'plots':[p.name for p in sorted(out.glob('Figure_*.pdf'))],
      'interval_definition':'95% percentile bootstrap of run-level means, 8000 draws; descriptive, not independent-image CI',
      'selection_rule':'test labels never used to choose configurations, controls or readout penalties',
      'control_rule':'paired at selected AI geometry/config/readout penalty, matched feature width',
      'activity_definition':'fraction of positive local balance B>0 during training trajectories',
      'warning':'Synthetic data used; NOT FOR PUBLICATION' if main['synthetic'] else
         'Real MNIST but paper conclusions require author review; five runs have limited precision.'
    }
    (out/'SUPPLEMENT_FIGURE_PROVENANCE.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({k:meta[k] for k in ('status','publication_eligible','independent_runs','train_n','plots','warning')},indent=2))
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',required=True,help='One fully verified R1-05 results directory')
    p.add_argument('--out',required=True,help='New directory for supplementary figures')
    p.add_argument('--additional-sizes',nargs='*',default=[],help='Optional other preplanned, verified real-MNIST sample-size directories')
    p.add_argument('--allow-synthetic',action='store_true',help='Only for software QA; watermarked and NOT publication-eligible')
    a=p.parse_args()
    make_all(a.primary,a.out,a.additional_sizes,a.allow_synthetic)

if __name__=='__main__':main()
