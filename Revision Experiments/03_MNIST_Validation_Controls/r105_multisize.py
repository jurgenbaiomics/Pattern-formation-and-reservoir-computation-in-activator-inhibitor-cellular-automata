"""Optional sample-size figure using separately verified, validation-selected R1-05 runs.

Never chooses a parameter or sample size from test accuracy. Requires >=2 input
result directories with identical frozen CA grid and downstream processing.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from r105_verify import verify
from r105_plot import bootstrap_means


def run_aggregate(inputs:list[Path],out:Path):
    if len(inputs)<2:raise ValueError('Need at least two prespecified sample-size results')
    all_rows=[];ref=None
    for path in inputs:
        path=path.resolve()
        receipt=verify(path)
        if receipt['data_type']!='OFFICIAL_MNIST':
            raise RuntimeError('SYNTHETIC smoke results are prohibited from sample-size scientific figure')
        doc=json.loads((path/'DESIGN_LOCK.json').read_text(encoding='utf-8'))['protocol']
        comparability={k:v for k,v in doc.items() if k not in ('train_n','val_n','test_n','runs','base_seed')}
        if ref is None: ref=comparability
        if comparability!=ref:raise RuntimeError('Incompatible model protocols across sample-size studies')
        if not (path/'ALL_HELDOUT_TEST_SCORES.csv').exists():
            from r105_plot import create_plots
            create_plots(path)
        data=pd.read_csv(path/'ALL_HELDOUT_TEST_SCORES.csv')
        for group,g in data.groupby('group'):
            m,l,h=bootstrap_means(g.test_accuracy.values,seed=1000+doc['train_n'])
            all_rows.append({'train_n':doc['train_n'],'val_n':doc['val_n'],
                 'test_n':doc['test_n'],'n_runs':doc['runs'],'group':group,
                 'mean_test_acc':m,'ci95_low':l,'ci95_high':h,
                 'data_dir':str(path)})
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(out/'SAMPLE_SIZE_PRIMARY_SUMMARY.csv',index=False)
    keys=['AI_NON_NESTED','AI_NESTED','LEAK','LINEAR','RANDOM_CA','RAW_LOGREG','RAW_MLP','RAW_CNN']
    fig,ax=plt.subplots(figsize=(10.2,5.4))
    for group in keys:
        sub=frame[frame.group==group].sort_values('train_n')
        if len(sub)==0:continue
        xx=sub.train_n.values
        yy=sub.mean_test_acc.values
        ax.plot(xx,yy,marker='o',label=group)
        if len(sub)>0 and np.isfinite(sub.ci95_low.values).all():
            ax.fill_between(xx,sub.ci95_low.values,sub.ci95_high.values,alpha=.12)
    ax.set_xticks(sorted(frame.train_n.unique().tolist()))
    ax.set_ylim(0,1.02)
    ax.set_xlabel('Training examples (validation data excluded)')
    ax.set_ylabel('Untouched test accuracy')
    ax.set_title('Generalisation across sample sizes: validation-selected CA and controls')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(out/'F8_REVISED_validation_selected_sample_sizes.png',dpi=190)
    fig.savefig(out/'F8_REVISED_validation_selected_sample_sizes.pdf')
    plt.close(fig)
    print(json.dumps({'status':'PASS','sizes':sorted(frame.train_n.unique().tolist()),
          'n_rows':len(frame),'figure':str(out/'F8_REVISED_validation_selected_sample_sizes.pdf')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',nargs='+',required=True)
    p.add_argument('--out',default='SAMPLE_SIZE_FIGURES')
    a=p.parse_args();run_aggregate([Path(x) for x in a.inputs],Path(a.out))
