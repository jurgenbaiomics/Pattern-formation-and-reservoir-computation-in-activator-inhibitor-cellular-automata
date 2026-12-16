#!/usr/bin/env python3
"""Replot the real wide-parameter five-probe survey from its verified derived CSV.

Does not rerun simulations, choose hyperparameters, or alter accuracy estimates.
Source: PAIRED_WITHIN_TASK_DELTAS.csv from user's verified stages B and C.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'DATA' / 'PAIRED_WITHIN_TASK_DELTAS.csv'
OUTPUT = ROOT / 'FIGURES'
OUTPUT.mkdir(parents=True, exist_ok=True)

D = pd.read_csv(SOURCE)
keys = ['stage','task','config_id','run_seed','lambda']
assert len(D) == 9300 and not D.duplicated(keys).any()
assert not D.isna().any().any()
assert set(D.stage) == {'tune','confirm'}
assert set(D.task) == {'MNIST','20/30','20/60','60/30','60/60'}
assert D[D.stage == 'tune'].config_id.nunique() == 8
assert D[D.stage == 'confirm'].config_id.nunique() == 12
assert D[D.stage == 'tune']['lambda'].nunique() == 33
assert D[D.stage == 'confirm']['lambda'].nunique() == 9
D['accuracy'] = D['baseline'] + D['delta_vs_0_8']
assert D.accuracy.between(-1e-10,1+1e-10).all()
assert np.max(np.abs(D[D['lambda']==0.8]['delta_vs_0_8'])) < 1e-10


def geometry(x):
    m = re.fullmatch(r'Ra(\d+)_Ri(\d+)_Q(\d+)',x)
    assert m is not None, x
    ra,ri,q = map(int,m.groups())
    return 'inhibition-enclosing' if ri>=ra else 'activation-enclosing'

D['geometry'] = D['config_id'].map(geometry)
# Aggregate seeds first; median/IQR is across configurations, not pooled seed rows.
P = D.groupby(['stage','task','config_id','geometry','lambda'], as_index=False).accuracy.mean()

COLORS = {'20/30':'#266ba1','20/60':'#e2882b','60/30':'#32866a','60/60':'#bd4b61'}
GEO_COLORS = {'inhibition-enclosing':'#3c79ac','activation-enclosing':'#c16c44'}
for a in ('tune','confirm'):
    subset=P[(P.stage==a)&(P.task=='MNIST')]
    assert subset.config_id.nunique()==(8 if a=='tune' else 12)

plt.rcParams.update({
  'font.family':'DejaVu Sans',
  'font.size':10.5,
  'axes.titlesize':11.4,
  'axes.labelsize':10.4,
  'legend.fontsize':8.6,
  'xtick.labelsize':9.0,
  'ytick.labelsize':9.0,
  'axes.spines.top':False,
  'axes.spines.right':False,
  'pdf.fonttype':42,
  'ps.fonttype':42,
})
fig,axs=plt.subplots(2,2,figsize=(11.25,9.6),layout='constrained')

# A: cross-geometry X-bit, stage B versus unseen geometries stage C.
ax=axs[0,0]
for task,color in COLORS.items():
    for stage in ('tune','confirm'):
        t=P[(P.task==task)&(P.stage==stage)]
        by=t.groupby('lambda').accuracy.agg('median')
        x=by.index.to_numpy(dtype=float)
        y=by.values*100
        ax.plot(x,y,color=color,ls='-' if stage=='tune' else '--',
                linewidth=1.9 if stage=='tune' else 1.25,
                marker='o' if stage=='confirm' else None,
                markersize=2.8,alpha=1. if stage=='tune' else .73)
ax.axhline(50,ls=':',color='#666666',lw=1.0)
ax.axvline(1.,ls='--',color='#777777',lw=.9)
ax.axvspan(1.0,1.8,color='#000000',alpha=.035,zorder=0)
ax.set(xlim=(.18,1.83),ylim=(46,69),xlabel=r'Relaxation $\lambda$',ylabel='Held-out bit accuracy (%)',
       title='')
legitems=[Line2D([0],[0],color=c,lw=2,label=k) for k,c in COLORS.items()]
legitems.extend([Line2D([0],[0],color='#333333',lw=1.9,ls='-',label='Stage B'),
                 Line2D([0],[0],color='#333333',lw=1.2,ls='--',marker='o',markersize=3,label='Stage C')])
ax.legend(handles=legitems,ncol=2,loc='upper left',frameon=False,handlelength=2.1,columnspacing=1.0)

# B: geometry-stratified MNIST, crucial comparison of Stage B/C.
ax=axs[0,1]
for geometry_class in ('inhibition-enclosing','activation-enclosing'):
    color=GEO_COLORS[geometry_class]
    for stage in ('tune','confirm'):
        t=P[(P.task=='MNIST')&(P.stage==stage)&(P.geometry==geometry_class)]
        by=t.groupby('lambda').accuracy.median()
        x=by.index.to_numpy(dtype=float)
        ax.plot(x,by.values*100,color=color,ls='-' if stage=='tune' else '--',
                linewidth=2.15 if stage=='tune' else 1.55,
                marker='o' if stage=='confirm' else None,markersize=3.4,
                label=f"{geometry_class.capitalize()} ("+('B)' if stage=='tune' else 'C)'))
ax.axhline(10,ls=':',color='#666666',lw=1)
ax.axvline(1,ls='--',color='#777777',lw=.9)
ax.axvspan(1.,1.8,color='#000000',alpha=.035,zorder=0)
ax.set(xlim=(.18,1.83),ylim=(5,98),xlabel=r'Relaxation $\lambda$',ylabel='MNIST test accuracy (%)',
       title='')
geohandles = [Line2D([0],[0],color=GEO_COLORS['inhibition-enclosing'],lw=2,label='Inhibition-enclosing'),
              Line2D([0],[0],color=GEO_COLORS['activation-enclosing'],lw=2,label='Activation-enclosing'),
              Line2D([0],[0],color='#333333',lw=1.9,ls='-',label='Stage B'),
              Line2D([0],[0],color='#333333',lw=1.3,ls='--',marker='o',markersize=3,label='Stage C')]
ax.legend(handles=geohandles,frameon=True,framealpha=.94,facecolor='white',edgecolor='none',
          loc='lower right',fontsize=8.0,ncol=1,handlelength=1.8,columnspacing=.9)

# C: individual screened/selected Stage B profiles (not cherry-picked peak).
ax=axs[1,0]
ms=P[(P.task=='MNIST')&(P.stage=='tune')].pivot(index='config_id',columns='lambda',values='accuracy')
cols=sorted(ms.columns.tolist()); ms=ms.reindex(columns=cols)
base=ms[.8]
delta=(ms.sub(base,axis=0)*100)
maxval=max(50,float(np.abs(delta).max().max()))
im=ax.imshow(delta.values,interpolation='none',aspect='auto',cmap='RdBu_r',vmin=-maxval,vmax=maxval,
             extent=[min(cols)-.025,max(cols)+.025,len(ms)-.5,-.5])
labels=[]
for key in ms.index:
    m=re.fullmatch(r'Ra(\d+)_Ri(\d+)_Q(\d+)',key)
    labels.append(f"{m.group(1)}/{m.group(2)}, q={m.group(3)}")
ax.set_yticks(np.arange(len(ms)),labels=labels)
ax.set_xticks(np.arange(.2,1.81,.2))
ax.axvline(1,ls='--',color='white',alpha=.8,lw=1)
ax.set(xlabel=r'Relaxation $\lambda$',ylabel=r'$R_a/R_i$, inhibition ratio $q$',
       title='')
cb=fig.colorbar(im,ax=ax,shrink=.8,pad=.02,aspect=22)
cb.ax.set_ylabel('Change in accuracy (pp)',fontsize=9)
cb.ax.tick_params(labelsize=8)

# D: all Stage C unseen geometry MNIST profiles; no apparent independent sample inference.
ax=axs[1,1]
d=P[(P.task=='MNIST')&(P.stage=='confirm')]
for (cid,klass),g in d.groupby(['config_id','geometry']):
    g=g.sort_values('lambda')
    ax.plot(g['lambda'],g['accuracy']*100,color=GEO_COLORS[klass],lw=1.05,alpha=.25)
for klass,color in GEO_COLORS.items():
    t=d[d.geometry==klass].groupby('lambda').accuracy.median()
    ax.plot(t.index.values,t.values*100,color=color,lw=2.7,marker='o',markersize=3.7,
            label=f'{klass.capitalize()} (6 configurations)')
ax.axhline(10,ls=':',color='#666666',lw=.95)
ax.axvline(1,ls='--',color='#777777',lw=.9)
ax.axvspan(1.,1.8,color='#000000',alpha=.035,zorder=0)
ax.set(xlim=(.18,1.83),ylim=(5,98),xlabel=r'Relaxation $\lambda$',ylabel='MNIST test accuracy (%)',
       title='')
ax.legend(loc='upper left',fontsize=7.8,frameon=True,framealpha=.9,facecolor='white',edgecolor='none')

for ax in axs.flat:
    ax.grid(alpha=.12,axis='both')
    ax.set_axisbelow(True)
    ax.tick_params(direction='out')

# Output names fixed for LaTeX includegraphics.
for ext in ('pdf','png'):
    fig.savefig(OUTPUT/('Figure_3_3_Wide_Functional_Probe_Survey.'+ext),
                bbox_inches='tight',dpi=240 if ext=='png' else None,facecolor='white')
plt.close(fig)

sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
report={
    'status':'RENDERED_FROM_USER_VERIFIED_DERIVED_DATA',
    'source_csv_sha256':sha(SOURCE),
    'plot_script_sha256':sha(Path(__file__)),
    'stage_B_configurations':8,
    'stage_C_unseen_configurations':12,
    'stage_B_lambda_points':33,
    'stage_C_lambda_points':9,
    'source_csv_rows':len(D),
    'aggregation':'per-seed accuracy averaged within configuration; medians across configurations',
    'note':'No scientific re-simulation or inferential p-values generated by this plotting script.'
}
(OUTPUT/'FIGURE_PROVENANCE.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))
