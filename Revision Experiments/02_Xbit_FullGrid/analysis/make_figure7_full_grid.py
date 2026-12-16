"""Generate Figure 7 directly from the audited corrected full-grid Figure 6 export.
No experimental rerun, data selection or value interpolation.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator

FAMILIES = ('sigmoid', 'step')
CHALLENGES = ('20/30','20/60','60/30','60/60')

def generate(csv_file: Path, out_dir: Path):
    df = pd.read_csv(csv_file)
    cols = ('family','tuning','Ra','Ri','Wa','Wi','challenge','projection_seed','delayed_accuracy')
    assert all(c in df.columns for c in cols)
    assert len(df)==756000 and df[list(cols[:-1])].duplicated().sum()==0
    assert set(df.family)==set(FAMILIES) and set(df.challenge)==set(CHALLENGES)
    assert (df.delayed_accuracy.between(0,1)).all()
    assert df.groupby(['family','challenge','Ra','Ri']).size().nunique()==2
    # Every cell is the equally weighted average of all weights, family tuning settings,
    # and fixed projection seeds at the specified radius pair / challenge.
    df['weight_pair_key'] = (np.rint(df['Wa']*10).astype(int)*100 + np.rint(df['Wi']*10).astype(int))
    table = df.groupby(['family','challenge','Ra','Ri'],sort=True).agg(
        delayed_mean=('delayed_accuracy','mean'),
        trial_count=('delayed_accuracy','size'),
        weight_pairs=('weight_pair_key','nunique'),
        tuning_values=('tuning','nunique'),
        projection_seeds=('projection_seed','nunique'),
    ).reset_index()
    assert len(table)==80
    assert set(table.projection_seeds)=={10}
    assert set(table.weight_pairs)=={45}
    assert (table.trial_count.isin([7200,11700])).all()
    out_dir.mkdir(parents=True,exist_ok=True)
    table['delayed_percent'] = 100*table['delayed_mean']
    table.to_csv(out_dir/'Figure7_Full_Grid_Radius_Means.csv',index=False,float_format='%.10g')

    plt.rcParams.update({'font.size':13, 'axes.titlesize':15, 'axes.labelsize':14,
                         'xtick.labelsize':12,'ytick.labelsize':12,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig, axes = plt.subplots(4,2,figsize=(10.6,10.9),sharex=True,sharey=True,
                            gridspec_kw={'hspace':0.16,'wspace':0.13})
    cmap=plt.get_cmap('viridis').copy()
    cmap.set_bad('#eeeeee')
    norm=Normalize(vmin=50.0, vmax=61.0)
    for row, ch in enumerate(CHALLENGES):
      for col, family in enumerate(FAMILIES):
        ax=axes[row,col]
        arr=np.full((4,4),np.nan)
        sel=table.loc[(table.family==family)&(table.challenge==ch)]
        for record in sel.itertuples():
            arr[int(record.Ri)-2,int(record.Ra)-1]=record.delayed_percent
        mesh=ax.pcolormesh(np.arange(.5,5.5,1),np.arange(1.5,6.5,1),arr,
                           cmap=cmap,norm=norm,linewidth=.75,edgecolors='white',shading='flat')
        ax.set_xlim(.5,4.5); ax.set_ylim(1.5,5.5)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([1,2,3,4]);ax.set_yticks([2,3,4,5])
        if row==0:
            ax.set_title('Sigmoid' if family=='sigmoid' else 'Logistic–step',pad=8,weight='bold')
        if col==0:
            ax.set_ylabel(r'Inhibitor radius $R_i$')
        if row==3:
            ax.set_xlabel(r'Activator radius $R_a$')
        # Put the challenge name in every panel so panels are interpretable alone.
        ax.text(0.80,0.12,ch.replace('/',' / '),transform=ax.transAxes,
                va='center',ha='center',fontweight='bold',fontsize=12,
                bbox={'facecolor':'white','edgecolor':'none','alpha':0.92,'pad':2.4})
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0,pad=5)
    fig.subplots_adjust(left=.10,right=.83,bottom=.065,top=.935,hspace=.22,wspace=.12)
    cax=fig.add_axes([.86,.18,.026,.66])
    cb=fig.colorbar(mesh,cax=cax,extend='neither',ticks=[50,52,54,56,58,60,61])
    cb.set_label('Mean held-out delayed bitwise accuracy (%)', fontsize=13,labelpad=10)
    cb.ax.tick_params(labelsize=12)
    fig.text(.5,.985,'Radius-pair memory landscape: complete corrected X-bit survey',
             ha='center',va='top',fontsize=16,fontweight='bold')
    fig.text(.5,.014,'Each cell averages all admissible weight pairs, family-specific tuning values and 10 projection seeds; blank cells have $R_a\\geq R_i$.',
             ha='center',fontsize=9)
    pdf=out_dir/'Figure7_Corrected_FullGrid_Radius_Maps.pdf'
    png=out_dir/'Figure7_Corrected_FullGrid_Radius_Maps.png'
    fig.savefig(pdf,bbox_inches='tight',pad_inches=.11)
    fig.savefig(png,dpi=230,bbox_inches='tight',pad_inches=.11)
    plt.close(fig)
    print('Fig7 global min/max:',table.delayed_percent.min(),table.delayed_percent.max())
    print('Fig7 row count:',len(table),'files:',pdf,png)

if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--csv',type=Path,default=Path('/mnt/data/Figure6_Wide_Reviewed_20261116/input/figure6_exhaustive_results.csv'))
    pa.add_argument('--out',type=Path,default=Path('/mnt/data/PaperII_Xbit_Wide_Integrated_20261118/analysis'))
    args=pa.parse_args()
    generate(args.csv,args.out)
