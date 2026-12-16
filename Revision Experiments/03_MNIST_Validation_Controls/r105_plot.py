"""Publication-style plots of frozen, validation-selected test evaluations.

IMPORTANT: plotting is downstream of selection and verification. It must not search for
better configurations on test. Smoke outputs are prominently marked invalid for science.
"""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from r105_core import CONFIGS


def watermark(fig,synthetic):
    if synthetic:
        fig.text(.50,.51,'SYNTHETIC SMOKE TEST - NOT MNIST',ha='center',va='center',
                 fontsize=22,alpha=.19,rotation=23,weight='bold')


def savefig(fig,prefix,name,synthetic):
    watermark(fig,synthetic)
    fig.savefig(prefix/f'{name}.png',dpi=190,bbox_inches='tight')
    fig.savefig(prefix/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def bootstrap_means(x, seed=801, repeats=3000):
    x=np.asarray(x,dtype=float)
    if len(x)<2:return (float(np.mean(x)),float('nan'),float('nan'))
    rng=np.random.default_rng(seed)
    samples=x[rng.integers(0,len(x),size=(repeats,len(x)))].mean(axis=1)
    return float(x.mean()),float(np.quantile(samples,.025)),float(np.quantile(samples,.975))


def create_plots(out:Path):
    out=Path(out).resolve()
    receipt=json.loads((out/'VERIFICATION_RECEIPT.json').read_text(encoding='utf-8'))
    if receipt['status']!='PASS':raise RuntimeError('Verify before plotting')
    lock=json.loads((out/'DESIGN_LOCK.json').read_text(encoding='utf-8'))
    doc=lock['protocol'];synthetic=receipt['data_type']!='OFFICIAL_MNIST'
    d=out/'figures';d.mkdir(exist_ok=True)
    val=pd.concat([pd.read_csv(out/'runs'/f'run_{i:03d}'/'validation_grid.csv') for i in range(1,doc['runs']+1)],ignore_index=True)
    tests=pd.concat([pd.read_csv(out/'runs'/f'run_{i:03d}'/'test_scores.csv') for i in range(1,doc['runs']+1)],ignore_index=True)
    val.to_csv(out/'ALL_VALIDATION_CANDIDATES.csv',index=False)
    tests.to_csv(out/'ALL_HELDOUT_TEST_SCORES.csv',index=False)
    paired=[]
    for i,g in tests.groupby('run',sort=True):
        ai=g[(g.group=='AI_NON_NESTED') & (g.purpose=='validation_selected')]
        if len(ai)!=1:raise RuntimeError('No validation selected nonnested AI row')
        a=float(ai.iloc[0].test_accuracy)
        for key in ('LEAK_MATCHED','LINEAR_MATCHED','RANDOM_CA_MATCHED'):
            ctr=g[g.group==key]
            if len(ctr)!=1:raise RuntimeError(f'missing matched control {key}')
            paired.append({'run':int(i),'comparison':key,'ai_test_acc':a,
               'control_test_acc':float(ctr.iloc[0].test_accuracy),
               'delta_accuracy':a-float(ctr.iloc[0].test_accuracy),
               'selected_ai_config':str(ai.iloc[0]['config'])})
    paired_df=pd.DataFrame(paired)
    paired_df.to_csv(out/'PAIRED_HELDOUT_DIFFERENCES.csv',index=False)
    rows=[]
    for group,g in tests.groupby('group'):
        vals=g.test_accuracy.values
        mean,lo,hi=bootstrap_means(vals)
        rows.append({'group':group,'n_runs':len(vals),'mean_test_accuracy':mean,
           'ci95_low':lo,'ci95_high':hi,'std':float(np.std(vals,ddof=1)) if len(vals)>1 else float('nan')})
    summ=pd.DataFrame(rows).sort_values('group')
    summ.to_csv(out/'PRIMARY_SUMMARY.csv',index=False)
    summary={'status':'PLOTS_GENERATED','data_type':receipt['data_type'],'runs':doc['runs'],
             'primary_contrast':doc['single_primary_contrast'],
             'paired_differences':{},'all_test_selection_frozen':True}
    for key,g in paired_df.groupby('comparison'):
        m,lo,hi=bootstrap_means(g.delta_accuracy.values)
        summary['paired_differences'][key]={'mean':m,'ci95':[lo if np.isfinite(lo) else None,hi if np.isfinite(hi) else None],
            'n_runs':len(g)}
    (out/'SCIENTIFIC_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

    # Figure 1: validation landscape only, selected on validation.
    fig,ax=plt.subplots(figsize=(10,4.5))
    ai=val[val.model=='ai'].copy()
    pivot=ai.groupby(['config','run']).val_accuracy.max().unstack('run').reindex([x.name for x in CONFIGS])
    z=pivot.to_numpy(float)
    im=ax.imshow(z,aspect='auto',vmin=0,vmax=1,cmap='viridis')
    ax.set_yticks(np.arange(len(pivot.index)),pivot.index)
    ax.set_xticks(np.arange(len(pivot.columns)),[f'Run {i}' for i in pivot.columns])
    ax.set_xlabel('Seeded train/validation run')
    ax.set_ylabel('Frozen CA configuration')
    for row in range(len(pivot.index)):
        for col in range(len(pivot.columns)):
            if np.isfinite(z[row,col]):ax.text(col,row,f'{z[row,col]:.2f}',ha='center',va='center',fontsize=8,
                         color='white' if z[row,col]<.50 else 'black')
    ax.set_title('CA validation landscape - NOT test-selected')
    fig.colorbar(im,ax=ax,label='Validation accuracy',shrink=.92)
    savefig(fig,d,'F1_validation_landscape',synthetic)

    # Figure 2: only validation-selected and matched test results, no best-of-test envelope.
    groups=list(summ.group)
    fig,ax=plt.subplots(figsize=(11,max(4,0.44*len(groups)+1)))
    for k,row in enumerate(summ.itertuples()):
        ax.plot(float(row.mean_test_accuracy),k,'o')
        if np.isfinite(row.ci95_low):ax.plot([row.ci95_low,row.ci95_high],[k,k],'-',lw=1.7)
    ax.set_yticks(np.arange(len(groups)),groups)
    ax.set_xlim(0,1)
    ax.set_xlabel('Untouched test-set accuracy (means and run-bootstrap 95% CI)')
    ax.set_title('Held-out performance: validation-selected configurations and matched controls')
    ax.grid(axis='x',alpha=.3)
    savefig(fig,d,'F2_heldout_test_accuracy',synthetic)

    # Figure 3: paired per-run benefits, explicit zero line.
    fig,ax=plt.subplots(figsize=(10,4.5))
    comps=['LEAK_MATCHED','LINEAR_MATCHED','RANDOM_CA_MATCHED']
    for i,key in enumerate(comps):
        dlt=paired_df[paired_df.comparison==key].sort_values('run')
        for valx in dlt.delta_accuracy:
            ax.plot(100*valx,i,'o',alpha=.7)
        mean,lo,hi=bootstrap_means(dlt.delta_accuracy.values)
        if np.isfinite(lo):ax.plot([100*lo,100*hi],[i,i],'-',lw=3)
        ax.plot(100*mean,i,'D',ms=8)
    ax.axvline(0,ls='--',lw=1)
    ax.set_yticks(np.arange(len(comps)),['Leak-only','Linear dynamics','Generic nonlinear CA'])
    ax.set_xlabel('Paired difference: AI - matched control (test accuracy, percentage points)')
    ax.set_title('Prespecified mechanistic comparisons at the validation-selected AI geometry')
    ax.grid(axis='x',alpha=.3)
    savefig(fig,d,'F3_matched_paired_effects',synthetic)

    # Figure 4: measured positive-branch activity (train only) and validation accuracy.
    fig,ax=plt.subplots(figsize=(8,5.5))
    z=ai.groupby(['run','config'],as_index=False).agg({'val_accuracy':'max','activity_fraction':'mean','nested':'first'})
    for key,g in z.groupby('nested'):
        ax.scatter(g.activity_fraction,g.val_accuracy,label=('Nested radii' if key==True else 'Non-nested radii'),alpha=.7)
    ax.set_xlabel('Observed fraction of AI local balances B > 0 (training features)')
    ax.set_ylabel('Validation accuracy')
    ax.set_ylim(0,1.05)
    ax.set_title('Nonlinear branch activity vs task usefulness (descriptive only)')
    ax.legend();ax.grid(alpha=.25)
    savefig(fig,d,'F4_positive_branch_activity',synthetic)

    # Compact 2-panel journal export (matching evidence, not implying significance).
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12.4,4.7))
    for key,g in z.groupby('nested'):
        ax1.scatter(g.activity_fraction,g.val_accuracy,alpha=.65,label='Nested' if key else 'Non-nested')
    ax1.set_xlabel('Positive update fraction, B>0 (training)')
    ax1.set_ylabel('Validation accuracy')
    ax1.set_ylim(0,1.05)
    ax1.set_title('(A) Operational activity and validation performance')
    ax1.legend();ax1.grid(alpha=.25)
    for i,key in enumerate(comps):
        dlt=paired_df[paired_df.comparison==key].delta_accuracy.values
        mean,lo,hi=bootstrap_means(dlt)
        ax2.plot(100*mean,i,'o',ms=7)
        if np.isfinite(lo):ax2.plot([100*lo,100*hi],[i,i],lw=2)
    ax2.set_yticks(np.arange(3),['Leak-only','Linear','Generic nonlinear'])
    ax2.axvline(0,ls='--',lw=1)
    ax2.set_xlabel('AI benefit (held-out test, percentage points)')
    ax2.set_title('(B) Prespecified paired control comparisons')
    ax2.grid(axis='x',alpha=.25)
    fig.suptitle('New MNIST validation-and-controls study (not historical Figure 8/9)',fontsize=12)
    fig.tight_layout()
    savefig(fig,d,'SUPPLEMENT_MNIST_R1_05',synthetic)

    print(json.dumps({'status':'PLOTS_COMPLETE','data_type':receipt['data_type'],
        'figures':sorted(p.name for p in d.glob('*.pdf')),
        'n_summary_rows':len(summ),'n_paired_rows':len(paired_df)},indent=2),flush=True)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',default='RESULTS_MNIST_R1_05')
    args=p.parse_args();create_plots(Path(args.out))
