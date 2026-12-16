"""Plot verified wide-parameter survey; intentionally no torch import.
All uncertainty is descriptive across sampled configurations and seeded runs.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wide_design import lock_read,digest,save_json,file_sha,CONDITIONS
from wide_selection import read_selection


def load_verified(out,stage):
    p=out/'stages'/stage
    receipt=json.loads((p/'VERIFY_PASS.json').read_text(encoding='utf-8'))
    if receipt['status']!='PASS' or receipt['stage']!=stage:
        raise RuntimeError(f'{stage}: missing verified results')
    a=p/'MNIST_PER_RUN.csv';b=p/'XBIT_PER_RUN.csv'
    if receipt['data_file_hashes']!={'mnist':file_sha(a),'xbit':file_sha(b)}:
        raise RuntimeError(f'{stage}: summary CSV hash changed since verification')
    return pd.read_csv(a),pd.read_csv(b)


def config_series(df,value,stage_kind=None,condition=None):
    t=df if condition is None else df[df.condition==condition]
    return t.groupby(['config_id','geometry_class','lambda'],as_index=False)[value].mean()


def median_band(df,value,lambdas):
    d=df.groupby(['config_id','lambda'])[value].mean().unstack('lambda')
    d=d.reindex(columns=lambdas)
    if d.isna().any().any():raise RuntimeError('Incomplete profile for plot')
    return (np.median(d.values,axis=0),np.percentile(d.values,25,axis=0),
            np.percentile(d.values,75,axis=0),d)


def plot(out,root):
    doc=lock_read(out,root)
    if not (out/'SELECTION_LOCK.json').exists():raise RuntimeError('No selected dense-scan designs')
    read_selection(out,doc)
    mb,xb=load_verified(out,'tune')
    mc,xc=load_verified(out,'confirm')
    a=doc['stage_lambdas']['tune']; b=doc['stage_lambdas']['confirm']
    dest=out/'FIGURES';dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(15.5,10),constrained_layout=True)
    ax=axes[0,0];colors=['#2563a6','#d4811d','#3e8759','#a84355']
    for color,(label,_,_) in zip(colors,CONDITIONS):
        median,q1,q3,_=median_band(xb[xb.condition==label],'memory',a)
        ax.plot(a,median*100,linewidth=1.8,label=label,color=color)
        ax.fill_between(a,q1*100,q3*100,color=color,alpha=.11)
    ax.axvline(1,color='black',ls='--',alpha=.45)
    ax.axhline(50,color='grey',ls=':',linewidth=1.1)
    ax.set(title='(A) Delayed X-bit decoding: four challenges',xlabel='Relaxation $\\lambda$',ylabel='Mean bit accuracy (%)',ylim=(35,90))
    ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.15)

    ax=axes[0,1]
    median,q1,q3,_=median_band(mb,'mnist_test',a)
    ax.plot(a,median*100,color='#2563a6',lw=2,label='Selected 8: median')
    ax.fill_between(a,q1*100,q3*100,color='#2563a6',alpha=.16,label='Interquartile range')
    cm,_,_,_=median_band(mc,'mnist_test',b)
    ax.plot(b,cm*100,color='#c06e37',lw=1.8,ls='--',marker='s',markersize=3.5,label='12 unseen configs: median')
    ax.axvline(1,color='black',ls='--',alpha=.45)
    ax.axhline(10,color='grey',ls=':',linewidth=1)
    ax.set(title='(B) MNIST: selected versus unscreened geometries',xlabel='Relaxation $\\lambda$',ylabel='Held-out accuracy (%)',ylim=(0,100))
    ax.legend(fontsize=8);ax.grid(alpha=.15)

    ax=axes[1,0]
    ms=mb.groupby(['config_id','lambda']).mnist_test.mean().unstack('lambda').reindex(columns=a)
    baseline=ms[doc['reference_lambda']]
    dif=(ms.subtract(baseline,axis=0)*100).to_numpy()
    lim=max(1,float(np.max(np.abs(dif))))
    im=ax.imshow(dif,aspect='auto',origin='upper',cmap='RdBu_r',vmin=-lim,vmax=lim,
                 interpolation='nearest',extent=[min(a)-.025,max(a)+.025,len(ms)-.5,-.5])
    ax.set_yticks(range(len(ms)),labels=list(ms.index),fontsize=7)
    ax.set_xticks([.2,.4,.6,.8,1.0,1.2,1.4,1.6,1.8]);ax.set_xlabel('Relaxation $\\lambda$')
    ax.set(title='(C) Selected profiles: MNIST changes vs $\\lambda=0.8$',ylabel='Parameter configuration')
    fig.colorbar(im,ax=ax,shrink=.77,label='Accuracy difference (percentage points)')

    ax=axes[1,1]
    cprofiles=mc.groupby(['config_id','geometry_class','lambda']).mnist_test.mean().reset_index()
    for cid,group in cprofiles.groupby('config_id'):
        ax.plot(group['lambda'],group.mnist_test*100,linewidth=.8,alpha=.38,
                color='#6f8698' if group.geometry_class.iloc[0]=='nested' else '#b45e47')
    for typ,color in [('nested','#6f8698'),('nonnested','#b45e47')]:
        sub=cprofiles[cprofiles.geometry_class==typ]
        if len(sub):
            mid=sub.groupby('lambda').mnist_test.median().reindex(b)
            ax.plot(b,mid*100,color=color,lw=2.5,marker='o',markersize=3,label=typ)
    ax.axvline(1,color='black',ls='--',alpha=.45)
    ax.axhline(10,color='grey',ls=':',linewidth=1)
    ax.set(title='(D) Unseen-geometry confirmation: all 12 profiles',xlabel='Relaxation $\\lambda$',ylabel='Held-out MNIST accuracy (%)',ylim=(0,100))
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    fig.suptitle('Paper II | Functional probes across stratified activator-inhibitor parameters',fontsize=15)
    fig.text(.5,-.005,'Stage A selects representatives without MNIST test labels. Stage B uses new seeds; Stage C uses unscreened geometries and new seeds. Shading is descriptive, not a population interval.',
             ha='center',fontsize=8)
    if doc['mode']=='SYNTHETIC_QA_ONLY':
        fig.text(.52,.50,'SYNTHETIC QA - NOT FOR PUBLICATION',color='red',alpha=.22,
                 fontsize=26,ha='center',rotation=22,weight='bold')
    path=dest/'Figure_Wide_Five_Probe_Parameter_Survey'
    fig.savefig(str(path)+'.pdf',bbox_inches='tight')
    fig.savefig(str(path)+'.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

    # Full wide-screening validation-only parameter landscape, no test values.
    ma,xa=load_verified(out,'screen')
    gm=ma.groupby(['config_id','lambda']).mnist_val.mean().unstack('lambda').reindex(columns=doc['stage_lambdas']['screen'])
    fig2,ax2=plt.subplots(figsize=(11,7.2),constrained_layout=True)
    i=ax2.imshow(gm.to_numpy()*100,aspect='auto',cmap='viridis',vmin=0,vmax=100)
    ax2.set(xticks=range(len(gm.columns)),xticklabels=[str(k) for k in gm.columns],
            yticks=range(len(gm)),yticklabels=list(gm.index),
            title='Stage A | Stratified 24-configuration validation survey',
            xlabel='Relaxation $\\lambda$',ylabel='Screened configuration (never test-selected)')
    ax2.tick_params(labelsize=7)
    fig2.colorbar(i,ax=ax2,label='MNIST validation accuracy (%)')
    if doc['mode']=='SYNTHETIC_QA_ONLY':
        fig2.text(.48,.5,'SYNTHETIC QA',fontsize=30,rotation=23,alpha=.20,color='red')
    fig2.savefig(dest/'Figure_StageA_Validation_Screen.pdf',bbox_inches='tight')
    fig2.savefig(dest/'Figure_StageA_Validation_Screen.png',dpi=180,bbox_inches='tight')
    plt.close(fig2)

    # Pre-specified two-sided paired differences relative to lambda=0.8, per config.
    rows=[]
    for stage,m,x in [('tune',mb,xb),('confirm',mc,xc)]:
        for task,tab,value in [('MNIST',m,'mnist_test')]+[(k,x[x.condition==k],'memory') for k,_,_ in CONDITIONS]:
            t=tab.pivot_table(index=['config_id','run_seed'],columns='lambda',values=value)
            baseline=t[doc['reference_lambda']]
            for lam in t.columns:
                dif=t[lam]-baseline
                for (cid,seed),value_ in dif.items():
                    rows.append({'stage':stage,'task':task,'config_id':cid,'run_seed':seed,
                                 'lambda':float(lam),'delta_vs_0_8':float(value_),
                                 'baseline':float(baseline.loc[(cid,seed)])})
    pd.DataFrame(rows).to_csv(dest/'PAIRED_WITHIN_TASK_DELTAS.csv',index=False)
    save_json(dest/'PLOTTING_PROVENANCE.json',{'status':'PLOTS_FROM_VERIFIED_DATA',
              'publication_eligible':doc['mode']=='OFFICIAL_MNIST',
              'figures':['Figure_Wide_Five_Probe_Parameter_Survey.pdf','Figure_StageA_Validation_Screen.pdf'],
              'stageB_configs':mb.config_id.nunique(),'stageC_unseen_configs':mc.config_id.nunique(),
              'scale_note':'No direct absolute accuracy comparison across tasks; 50% Xbit vs 10% MNIST baselines',
              'design_sha256':digest(doc)})
    print(json.dumps({'plot_status':'COMPLETE','publication_eligible':doc['mode']=='OFFICIAL_MNIST',
                      'directory':str(dest)},indent=2),flush=True)

if __name__=='__main__':
    import sys
    plot(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parent)
