#!/usr/bin/env python3
"""Reproducible, design-aware analysis of the corrected exhaustive Figure 6 CSV.

Outputs are descriptive of the frozen 450-geometry full-factorial design. The
geometry-profile bootstrap is a resampling sensitivity analysis, not a claim
that the geometry grid was a probabilistic sample. The seed bootstrap treats
10 shared random-projection seed identities as paired blocks across geometry.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'input'
OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)
B = 6000
BOOT_SEED = 20261116
CHALLENGES = ['20/30', '20/60', '60/30', '60/60']
FAMILIES = ['sigmoid', 'step']
COLORS = {'20/30': '#2964A3', '20/60': '#DE833D', '60/30': '#2C9075', '60/60': '#9D66AD'}
LABELS = {'20/30': '20 / 30%', '20/60': '20 / 60%', '60/30': '60 / 30%', '60/60': '60 / 60%'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def main():
    csv = INPUT / 'figure6_exhaustive_results.csv'
    summary = INPUT / 'figure6_exhaustive_tuning_means.csv'
    proto = json.loads((INPUT / 'PROTOCOL_EXHAUSTIVE.json').read_text())
    receipt = json.loads((INPUT / 'PASS_EXHAUSTIVE.json').read_text())
    g = proto['full_grid']
    assert receipt['status'] == 'PASS_COMPLETE'
    assert proto['row_count'] == receipt['rows'] == 756000
    assert receipt['grid_sha256'] == proto['grid_sha256']
    df = pd.read_csv(csv)
    assert len(df) == 756000
    assert df.isna().sum().sum() == 0
    keys = ['family', 'tuning', 'Ra', 'Ri', 'Wa', 'Wi', 'challenge', 'projection_seed']
    assert not df.duplicated(keys).any()
    assert (df.total_bits == 160).all()
    assert (df.correct_bits.between(0, 160) & df.immediate_correct_bits.between(0, 160)).all()
    np.testing.assert_allclose(df.correct_bits / 160, df.delayed_accuracy, rtol=0, atol=1e-14)
    np.testing.assert_allclose(df.immediate_correct_bits / 160, df.immediate_accuracy, rtol=0, atol=1e-14)
    assert set(df.family.unique()) == set(FAMILIES)
    assert set(df.challenge.unique()) == set(CHALLENGES)
    assert set(df.projection_seed.unique()) == set(g['input_projection_seeds'])
    assert ((df.horizon.astype(str) + '/' + df.write_percentage.astype(str)) == df.challenge).all()
    assert ((df.Ra < df.Ri) & (df.Wa > df.Wi)).all()
    assert df.groupby(['family', 'tuning', 'challenge']).size().eq(4500).all()
    historical_csv_summary = pd.read_csv(summary)
    profile_all = []
    condition_rows = []
    seed_rows = []
    effects_rows = []
    summary_json = {'archive_sha256': sha(csv), 'protocol_sha256': sha(INPUT/'PROTOCOL_EXHAUSTIVE.json'),
                    'resample_seed': BOOT_SEED, 'bootstrap_samples': B,
                    'errorbar_interpretation': 'Descriptive nonparametric resampling of 450 complete radius/weight profiles, each retaining all ten seeds and all tunings/challenges. This is not a population confidence interval for the exhaustively enumerated grid.',
                    'seed_ci_interpretation': 'Ten projection seeds resampled as complete blocks shared across the 450 enumerated geometries; this estimates projection-seed variation for the fixed grid.',
                    'families': {}}
    plot_data = {}
    for ii, family in enumerate(FAMILIES):
        d = df.loc[df.family.eq(family)].copy()
        tunings = sorted(map(float, g['family_tunings'][family]))
        seeds = sorted(map(int, g['input_projection_seeds']))
        geoms = (d[['Ra','Ri','Wa','Wi']].drop_duplicates()
                   .sort_values(['Ra','Ri','Wa','Wi']).reset_index(drop=True))
        assert len(geoms) == 450
        geometries = list(geoms.itertuples(index=False, name=None))
        # Equal-weighted full factorial: all 450 unique geometry profiles, each
        # repeated at every tuning, challenge, and independent projection seed.
        ordered = d.sort_values(['Ra','Ri','Wa','Wi','tuning','challenge','projection_seed'])
        arr = ordered.delayed_accuracy.to_numpy().reshape(450, len(tunings), 4, 10)
        arr_imm = ordered.immediate_accuracy.to_numpy().reshape(450, len(tunings), 4, 10)
        # Validate reshaped grid from sorted independent cells using row labels.
        for gi in (0, 103, 449):
            for ti in (0, len(tunings)-1):
                p = d[(d[['Ra','Ri','Wa','Wi']] == geometries[gi]).all(axis=1)
                      & d.tuning.eq(tunings[ti]) & d.challenge.eq(CHALLENGES[1])
                      & d.projection_seed.eq(seeds[3])]
                assert len(p) == 1 and float(p.delayed_accuracy.iloc[0]) == arr[gi, ti, 1, 3]
        geom_means = arr.mean(axis=3)  # (geometry,tuning,challenge)
        mu = geom_means.mean(axis=0)
        immediate_mean = arr_imm.mean(axis=(0,3))
        sd_geo = geom_means.std(axis=0, ddof=1)
        sd_seed = arr.mean(axis=0).std(axis=2, ddof=1)
        g25, g75 = np.quantile(geom_means, [.25, .75], axis=0)
        g10, g90 = np.quantile(geom_means, [.10, .90], axis=0)
        # Geometry-profile bootstrap paired over all tunings, challenges, and seeds.
        rng = np.random.default_rng(BOOT_SEED + ii)
        gw = rng.multinomial(450, np.full(450,1.0/450), size=B).astype(np.float64)/450
        gb = (gw @ geom_means.reshape(450,-1)).reshape(B,len(tunings),4)
        lo_geo, hi_geo = np.quantile(gb, [.025,.975],axis=0)
        # Seed bootstrap paired over all geometries/tunings/challenges.
        sw = rng.multinomial(10,np.full(10,.1),size=B).astype(np.float64)/10
        sb = (sw @ arr.mean(axis=0).transpose(2,0,1).reshape(10,-1)).reshape(B,len(tunings),4)
        lo_seed, hi_seed = np.quantile(sb,[.025,.975],axis=0)
        plot_data[family] = dict(tunings=np.asarray(tunings),mu=mu,geolo=lo_geo,geohi=hi_geo,
                                 seedlo=lo_seed,seedhi=hi_seed,geo_sd=sd_geo,
                                 g25=g25,g75=g75,g10=g10,g90=g90,immediate=immediate_mean,
                                 geo_means=geom_means)
        source_summary=d.groupby(['tuning','challenge'])[['delayed_accuracy','immediate_accuracy']].mean()
        for ti,t in enumerate(tunings):
            for ci,c in enumerate(CHALLENGES):
                q=source_summary.loc[(t,c)]
                assert np.isclose(q['delayed_accuracy'],mu[ti,ci],atol=1e-12)
                published=historical_csv_summary[(historical_csv_summary.family==family)&
                         (historical_csv_summary.tuning==t)&
                         (historical_csv_summary.challenge==c)]
                assert len(published)==1
                assert np.isclose(published.mean_delayed_accuracy.iloc[0],mu[ti,ci],atol=1e-12)
                assert np.isclose(published.mean_immediate_accuracy.iloc[0],immediate_mean[ti,ci],atol=1e-12)
                condition_rows.append(dict(family=family,tuning=t,challenge=c,
                   n_geometries=450,n_projection_seeds=10,n_evaluations=4500,
                   mean_delayed_accuracy=mu[ti,ci],mean_immediate_accuracy=immediate_mean[ti,ci],
                   geo_profile_bootstrap_95_low=lo_geo[ti,ci],geo_profile_bootstrap_95_high=hi_geo[ti,ci],
                   projection_seed_bootstrap_95_low=lo_seed[ti,ci],projection_seed_bootstrap_95_high=hi_seed[ti,ci],
                   geo_profile_sd=sd_geo[ti,ci],geo_profile_p10=g10[ti,ci],geo_profile_p25=g25[ti,ci],
                   geo_profile_p75=g75[ti,ci],geo_profile_p90=g90[ti,ci],
                   seed_mean_sd=sd_seed[ti,ci],
                   geometry_exact_chance_fraction=np.mean(np.isclose(geom_means[:,ti,ci], .5,atol=1e-12))))
                # Per-seed mean across all 450 geometries.
                for si,seed in enumerate(seeds):
                    seed_rows.append(dict(family=family,tuning=t,challenge=c,projection_seed=seed,
                           mean_delayed_accuracy=arr[:,ti,ci,si].mean(),
                           mean_immediate_accuracy=arr_imm[:,ti,ci,si].mean()))
        # Geometry summary, retaining original 4D parameters.
        geo_data = geom_means.mean(axis=(1,2))
        for gi, geo in enumerate(geometries):
            profile_all.append(dict(family=family,Ra=geo[0],Ri=geo[1],Wa=geo[2],Wi=geo[3],
                                    mean_delayed_accuracy=geo_data[gi],
                                    mean_immediate_accuracy=arr_imm[gi].mean(),
                                    fraction_trials_exact_chance=float(np.mean(np.isclose(arr[gi],.5,atol=1e-12)))))
        # Frozen grid conditional, not probabilistic effect estimates.
        summary_json['families'][family] = dict(n_geometries=len(geoms),
            n_tunings=len(tunings),n_trials=int(len(d)),
            mean_delayed_accuracy=float(arr.mean()),mean_immediate_accuracy=float(arr_imm.mean()),
            median_geometry_mean=float(np.median(geo_data)),
            exact_chance_geometry_count=int(np.isclose(geo_data,.5,atol=1e-12).sum()),
            below_chance_geometry_count=int((geo_data<.5-1e-12).sum()),
            max_grid_averaged_tuning=float(tunings[int(mu.mean(axis=1).argmax())]),
            peak_grid_mean_accuracy=float(mu.mean(axis=1).max()),
            chance_reference=0.5)
        for c in CHALLENGES:
            sub=d.loc[d.challenge==c]
            effects_rows.append(dict(family=family,challenge=c,
                 mean_delayed_accuracy=float(sub.delayed_accuracy.mean()),
                 mean_immediate_accuracy=float(sub.immediate_accuracy.mean())))
        print(f'{family}: {len(d):,} rows, {len(tunings)} tunings, grid mean {arr.mean():.6f}, '
              f'geom profile bootstrap at first point: {lo_geo[0,0]:.6f}...{hi_geo[0,0]:.6f}; '
              f'seed CI: {lo_seed[0,0]:.6f}...{hi_seed[0,0]:.6f}')

    summary_json['n_rows']=len(df)
    summary_json['origin_counts']=df.origin.value_counts().to_dict()
    pd.DataFrame(condition_rows).to_csv(OUT/'Figure6_Wide_Conditions_with_Uncertainty.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(OUT/'Figure6_Wide_Seed_Means.csv',index=False)
    pd.DataFrame(profile_all).to_csv(OUT/'Figure6_Wide_Geometry_Profiles.csv',index=False)
    pd.DataFrame(effects_rows).to_csv(OUT/'Figure6_Wide_Challenge_Means.csv',index=False)
    (OUT/'Figure6_Wide_Analysis_Summary.json').write_text(json.dumps(summary_json,indent=2)+'\n')
    create_figures(plot_data)
    print(json.dumps(summary_json['families'],indent=2))


def tune_axes(ax,fam):
    if fam == 'sigmoid':
        ax.set_xscale('log')
        ticks=[.75,1,1.5,2,3,4,5,7.5,10,15,20,30]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels(['0.75','1','1.5','2','3','4','5','7.5','10','15','20','30'])
        ax.set_xlabel(r'Sigmoid gain $\Theta$',fontsize=14)
    else:
        ax.set_xlabel(r'Logistic–step relaxation $\lambda$',fontsize=14)
        ax.set_xlim(.07,1.43)
        ax.set_xticks([.1,.2,.4,.6,.8,1.0,1.2,1.4])
    ax.set_ylim(48.0,68.5)
    ax.set_yticks([50,55,60,65])
    ax.tick_params(axis='both',labelsize=11.7)
    ax.grid(True,alpha=.16,linewidth=.7)
    ax.set_axisbelow(True)
    ax.axhline(50,color='#525963',linewidth=1.1,linestyle='--',zorder=2)
    for sp in ('top','right'):
        ax.spines[sp].set_visible(False)


def create_figures(data):
    # Main manuscript figure: four horizon/write traces with geometry-resampling
    # sensitivity intervals (descriptive; fixed exhaustive parameter design).
    fig, axes=plt.subplots(1,2,figsize=(12.8,5.95),sharey=True)
    fig.subplots_adjust(left=.085,right=.984,bottom=.15,top=.785,wspace=.12)
    for ax,fam,ttl in zip(axes,FAMILIES,['Sigmoid activation','Logistic–step activation']):
        x=data[fam]['tunings'];dat=data[fam]
        for ci,c in enumerate(CHALLENGES):
            mu=dat['mu'][:,ci]*100
            lo=dat['geolo'][:,ci]*100
            hi=dat['geohi'][:,ci]*100
            ax.fill_between(x,lo,hi,color=COLORS[c],alpha=.10,zorder=1,lw=0)
            ax.plot(x,mu,marker='o',markersize=2.7,lw=1.9,color=COLORS[c],label=LABELS[c],zorder=3)
            ax.errorbar(x,mu,yerr=[mu-lo,hi-mu],fmt='none',elinewidth=.65,
                        capsize=1.5,alpha=.75,color=COLORS[c],zorder=2)
        tune_axes(ax,fam)
        ax.set_title(ttl,fontsize=16.5,pad=14,fontweight='semibold')
    axes[0].set_ylabel('Held-out delayed bitwise accuracy (%)',fontsize=14)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False,
               title='Horizon / nominal write percentage',title_fontsize=13,
               fontsize=12.3,bbox_to_anchor=(.53,1.00))
    fig.savefig(OUT/'Figure6_Wide_FP64_Main.png',dpi=320,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'Figure6_Wide_FP64_Main.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)

    # Evidence of design heterogeneity: mean across 4 challenges per parameter
    # vs geometry-profile IQR; thin seed CI is not substituted for spread.
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.75),sharey=True)
    fig.subplots_adjust(left=.085,right=.984,bottom=.155,top=.78,wspace=.12)
    for ax,fam,ttl in zip(axes,FAMILIES,['Sigmoid geometry dependence','Logistic–step geometry dependence']):
        dat=data[fam];x=dat['tunings']
        per_geo=dat['geo_means'].mean(axis=2)
        q10,q25,q75,q90=np.quantile(per_geo,[.1,.25,.75,.9],axis=0)
        mu=per_geo.mean(axis=0)
        seedlo=dat['seedlo'].mean(axis=1)
        seedhi=dat['seedhi'].mean(axis=1)
        # Correct the averaging of separate quantiles by bootstrap of seed-averaged
        # challenge means only; seed interval here is tiny and indicative.
        ax.fill_between(x,q10*100,q90*100,color='#B7C5D4',alpha=.32,label='10th–90th percentile across geometries')
        ax.fill_between(x,q25*100,q75*100,color='#6386AA',alpha=.24,label='Geometry interquartile range')
        ax.plot(x,mu*100,color='#1C486F',lw=2.6,marker='o',markersize=3.3,label='Equal-weighted grid mean')
        ax.axhline(50,color='#5C6268',ls='--',lw=1.0)
        if fam=='sigmoid':
            ax.set_xscale('log');ax.set_xticks([.75,1,2,3,5,10,20,30]);ax.set_xticklabels(['0.75','1','2','3','5','10','20','30']);ax.set_xlabel(r'Sigmoid gain $\Theta$',fontsize=14)
        else:
            ax.set_xlim(.07,1.43);ax.set_xticks([.1,.3,.5,.7,.9,1.1,1.3]);ax.set_xlabel(r'Logistic–step relaxation $\lambda$',fontsize=14)
        ax.set_title(ttl,fontsize=16,pad=13,fontweight='semibold')
        ax.tick_params(labelsize=12)
        ax.grid(alpha=.15);ax.set_axisbelow(True)
        ax.set_ylim(47,83)
        for sp in ('top','right'):ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('Delayed bitwise accuracy (%)',fontsize=14)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=12.0,
               bbox_to_anchor=(.52,.985))
    fig.savefig(OUT/'Figure6_Wide_Geometry_Heterogeneity.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'Figure6_Wide_Geometry_Heterogeneity.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':main()
