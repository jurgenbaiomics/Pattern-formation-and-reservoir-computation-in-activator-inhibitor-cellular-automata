#!/usr/bin/env python3
"""R1-04 frozen primary replication plus independently labelled robustness analyses.

All sensitivity analyses use the NEW raw state arrays/compression records and do not
rerun the cellular automaton. Primary data and primary test are left untouched.
"""
from __future__ import annotations
import argparse
import bz2
from collections import defaultdict
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import warnings
import zlib

import numpy as np
import pandas as pd
from frozen_core import fresh_xmem as b
from run04 import REFERENCE, confirmation_protocol, core_frozen_checks

PRIMARY = ('DNOS_p7','DPC_three_codec')
CODECS = ('gzip','lzma','zlib')


def conditional_rho(g:pd.DataFrame,metric:str,outcome:str='memory_accuracy',control:str='tuning')->float:
    g=g.sort_values(['tuning','geo_id'])
    return b._sp(b._demean(g[metric].to_numpy(float),g[control].to_numpy()),
                 b._demean(g[outcome].to_numpy(float),g[control].to_numpy()))


def build_codec_sensitivity(comp:pd.DataFrame,summary:pd.DataFrame,
                            ref:pd.DataFrame,raw:Path,p:b.Protocol) -> pd.DataFrame:
    """Sensitivity is descriptive; alternatives are not treated as new hypothesis tests."""
    assert set(comp.config_id)==set(summary.config_id)
    configs=summary[['config_id','family','tuning','geo_id','memory_accuracy']].copy()
    coded=comp.copy()
    refcoded=ref.copy()
    result=[]

    def calc_one(name:str,source:pd.DataFrame,sel:tuple[str,...],
                 pool:str='family',bins:int=100,refcomp:pd.DataFrame|None=None):
        vals={}
        for fam,g in source.groupby('family',sort=False):
            subref=None if refcomp is None else refcomp[refcomp.family==fam]
            arrays={}
            for codec in sel:
                if pool=='family': bounds=(float(g[codec].min()),float(g[codec].max()))
                elif pool=='combined': bounds=(float(source[codec].min()),float(source[codec].max()))
                elif pool=='reference_family':
                    if subref is None: raise ValueError('reference pool missing')
                    bounds=(float(subref[codec].min()),float(subref[codec].max()))
                elif pool=='trimmed_family':
                    bounds=tuple(np.quantile(g[codec].to_numpy(float),[.01,.99]).tolist())
                else:raise ValueError(pool)
                low,hi=bounds
                for cfg,z in g.groupby('config_id',sort=False):
                    idx=(fam,cfg)
                    arrays.setdefault(idx,[]).append(b._occ_bins(z[codec].to_numpy(float),low,hi,bins))
            for (f,c),counts in arrays.items():
                vals[c]=float(np.mean(counts))
        data=configs.copy()
        data[name]=data.config_id.map(vals)
        if data[name].isna().any():raise RuntimeError(f'Missing new DPC in {name}')
        for fam,g in data.groupby('family',sort=False):
            result.append({'family':fam,'variant':name,'n_bins':bins,
                 'pool':pool,'codecs':'+'.join(sel),
                 'spearman_within_tuning':conditional_rho(g,name),
                 'spearman_within_geometry':conditional_rho(g,name,control='geo_id'),
                 'n_configs':len(g),
                 'interpretation':'descriptive sensitivity only; not multiplicity-adjusted new hypothesis test'})
        return data

    baseline=calc_one('rgb_three_family_b100',coded,CODECS)
    reference=summary.set_index('config_id')['DPC_three_codec']
    assert np.allclose(baseline.set_index('config_id')['rgb_three_family_b100'].loc[reference.index],
                       reference.to_numpy(float),atol=1e-11), 'Primary DPC not preserved exactly'
    for c in CODECS:
        calc_one('rgb_'+c+'_family_b100',coded,(c,))
    for bins in (50,200):calc_one('rgb_three_family_b'+str(bins),coded,CODECS,bins=bins)
    calc_one('rgb_three_combined_b100',coded,CODECS,pool='combined')
    calc_one('rgb_three_ref_R1_03_b100',coded,CODECS,pool='reference_family',refcomp=refcoded)
    calc_one('rgb_three_trim_1_99_b100',coded,CODECS,pool='trimmed_family')

    # Re-encode the SAME saved autonomous lattice snapshots as one-channel uint8
    # and evaluate bz2; only representation/codec change, not reservoir evolution.
    with np.load(raw,allow_pickle=False) as s:
        states=s['final_states']; ids=s['config_ids'].tolist()
    assert states.shape==(96,24,24,24)
    cfgfam=summary.set_index('config_id')['family'].to_dict()
    additional=[]
    for i,config_id in enumerate(ids):
        for j in range(states.shape[1]):
            yy,_,_=b.analysis_state(states[i,j])
            pix=np.rint(np.clip(yy,0,1)*255).astype(np.uint8)
            gray=pix.tobytes(order='C')
            rgb=np.repeat(pix[:,:,None],3,axis=2).tobytes(order='C')
            additional.append({'config_id':config_id,'family':cfgfam[config_id],
                'replicate':j,
                'gray_gzip':len(gzip.compress(gray,mtime=0))/len(gray),
                'gray_lzma':len(lzma.compress(gray,preset=3))/len(gray),
                'gray_zlib':len(zlib.compress(gray,level=6))/len(gray),
                'rgb_bz2':len(bz2.compress(rgb,compresslevel=9))/len(rgb)})
    more=pd.DataFrame(additional)
    assert len(more)==len(coded)
    more=more.merge(coded[['config_id','replicate',*CODECS]],on=['config_id','replicate'],validate='one_to_one')
    calc_one('grayscale_three_family_b100',more,('gray_gzip','gray_lzma','gray_zlib'))
    calc_one('rgb_four_codec_family_b100',more,('gzip','lzma','zlib','rgb_bz2'))
    return pd.DataFrame(result),more[['config_id','family','replicate',
                                     'gray_gzip','gray_lzma','gray_zlib','rgb_bz2']]


def seed_stability(summary:pd.DataFrame,mem:pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for fam,g in summary.groupby('family',sort=False):
        structural=g[['config_id','family','tuning','geo_id',*PRIMARY]]
        for seed,z in mem[mem.family==fam].groupby('seed',sort=True):
            m=structural.merge(z[['config_id','memory_accuracy']],on='config_id',validate='one_to_one')
            assert len(m)==48
            for metric in PRIMARY:
                rows.append({'family':fam,'memory_seed':int(seed),'metric':metric,
                             'spearman_within_tuning':conditional_rho(m,metric),
                             'spearman_within_geometry':conditional_rho(m,metric,control='geo_id'),
                             'mean_memory_accuracy':float(m.memory_accuracy.mean())})
    return pd.DataFrame(rows)


def hierarchy_bootstrap(summary:pd.DataFrame,comp:pd.DataFrame,mem:pd.DataFrame,
                        nboot:int=1200,seed:int=104042) -> pd.DataFrame:
    """Preserve common initial-pattern and input-mask streams across configurations.

    Resample geometries as clusters (8), pattern replicate indices (24) jointly,
    memory mask-seed indices (10) jointly. DPC global min/max stays fixed at the
    observed R1-04 family-wide value; other choices are analysed separately.
    These are design-conditional sensitivity intervals, not population-universal CIs.
    """
    rng=np.random.default_rng(seed)
    rows=[]
    for fam,g in summary.groupby('family',sort=False):
        tune=sorted(g.tuning.unique()); geo=sorted(g.geo_id.unique())
        seedlist=sorted(mem.seed.unique())
        assert len(tune)==6 and len(geo)==8 and len(seedlist)==10
        idgrid=g.set_index(['tuning','geo_id']).loc[[(t,gg) for t in tune for gg in geo]]['config_id'].to_numpy().reshape(6,8)
        dn=np.empty((6,8,24),dtype=float)
        compbin=np.empty((6,8,24,3),dtype=np.int16)
        mw=np.empty((6,8,10),dtype=float)
        allcomp=comp[comp.family==fam]
        limits={c:(float(allcomp[c].min()),float(allcomp[c].max())) for c in CODECS}
        compids=comp.set_index(['config_id','replicate'])
        memids=mem.set_index(['config_id','seed'])
        for i in range(6):
            for j in range(8):
                k=idgrid[i,j]
                for r in range(24):
                    cr=compids.loc[(k,r)]
                    dn[i,j,r]=cr.DNOS_p7
                    for ci,codec in enumerate(CODECS):
                        low,high=limits[codec];v=float(cr[codec]);s=(v-low)/(high-low) if high>low else 0
                        compbin[i,j,r,ci]=max(0,min(99,int(100*max(0,min(1,s)))))
                for m,s in enumerate(seedlist):mw[i,j,m]=memids.loc[(k,s)].memory_accuracy
        vals={metric:[] for metric in PRIMARY}
        for _ in range(nboot):
            gidx=rng.integers(0,8,size=8)
            ridx=rng.integers(0,24,size=24)
            sidx=rng.integers(0,10,size=10)
            yy=mw[:,:,sidx].mean(axis=2)[:,gidx]
            dnos=dn[:,:,ridx].mean(axis=2)[:,gidx]
            bins=compbin[:,:,ridx,:]
            dpc=np.empty((6,8),dtype=float)
            for i in range(6):
                for j in range(8):
                    dpc[i,j]=np.mean([len(np.unique(bins[i,j,:,ci])) for ci in range(3)])
            dpc=dpc[:,gidx]
            for metric,xx in [('DNOS_p7',dnos),('DPC_three_codec',dpc)]:
                a=xx-xx.mean(axis=1,keepdims=True)
                bb=yy-yy.mean(axis=1,keepdims=True)
                rho=b._sp(a.ravel(),bb.ravel())
                if np.isfinite(rho):vals[metric].append(rho)
        for metric, v in vals.items():
            if len(v)<nboot*.9:raise RuntimeError('Too many undefined bootstrap associations')
            rows.append({'family':fam,'metric':metric,'n_bootstrap':len(v),
                 'joint_resample_ci95_low':float(np.quantile(v,.025)),
                 'joint_resample_ci95_high':float(np.quantile(v,.975)),
                 'joint_resample_median':float(np.median(v)),
                 'conditioning':'family minmax DPC bounds fixed; resample 8 geometries, 10 mask seeds, 24 common autonomous replicate IDs'})
    return pd.DataFrame(rows)


def scatter_figure_comparison(ref:pd.DataFrame,new:pd.DataFrame,out:Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q=[]
    for fam in ('sigmoid','step'):
        for met in PRIMARY:
            def rec(frame):return frame[(frame.family==fam)&(frame.metric==met)&(frame.outcome=='memory_accuracy')].iloc[0]
            q.append((fam+' / '+met,rec(ref),rec(new)))
    fig,ax=plt.subplots(figsize=(10.5,5.2),constrained_layout=True)
    for i,(label,o,n) in enumerate(q):
        for j,z in enumerate((o,n)):
            low=z.within_tuning_cluster_boot_ci95_low
            hi=z.within_tuning_cluster_boot_ci95_high
            val=z.spearman_within_tuning
            ax.errorbar(i+(-.12 if j==0 else .12),val,
                 yerr=[[max(0,val-low)],[max(0,hi-val)]],fmt='o',capsize=4,
                 color=('tab:blue' if j==0 else 'tab:orange'),
                 label=('R1-03 reference' if j==0 else 'R1-04 independent seeds') if i==0 else None)
    ax.axhline(0,ls='--',color='gray')
    ax.set_xticks(range(4),[v[0].replace('DPC_three_codec','DPC') for v in q],rotation=15)
    ax.set_ylabel('Within-tuning Spearman rho (95% geometry-cluster bootstrap)')
    ax.set_ylim(-.65,1.1)
    ax.set_title('Independent seed replication at the SAME 96 configurations')
    ax.legend()
    fig.savefig(out/'R1_04_REPLICATION_WITH_CI.png',dpi=180)
    fig.savefig(out/'R1_04_REPLICATION_WITH_CI.pdf')
    plt.close(fig)


def sensitivity_figure(sensitivity:pd.DataFrame,out:Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=sensitivity[sensitivity.family=='sigmoid'].variant.tolist()
    fig,ax=plt.subplots(figsize=(11,6),constrained_layout=True)
    for fam in ('sigmoid','step'):
        sub=sensitivity[sensitivity.family==fam].set_index('variant').loc[names]
        ax.plot(sub.spearman_within_tuning.to_numpy(float),range(len(names)),marker='o',
                label=fam,linestyle='--')
    ax.axvline(0,color='gray',ls='--')
    ax.set_yticks(range(len(names)),names)
    ax.set_xlabel('Within-tuning Spearman rho with held-out memory')
    ax.invert_yaxis(); ax.legend()
    ax.set_title('Descriptive DPC sensitivity: pool, binning, codec and rasterisation')
    fig.savefig(out/'R1_04_DPC_SENSITIVITY.png',dpi=180)
    fig.savefig(out/'R1_04_DPC_SENSITIVITY.pdf')
    plt.close(fig)


def report(out:Path,old:pd.DataFrame,new:pd.DataFrame,
           summ:pd.DataFrame,sens:pd.DataFrame,seed_df:pd.DataFrame,joint:pd.DataFrame) -> None:
    lines=['# XMEM-R1-04 — independent-seed confirmation of configuration-matched complexity and memory',
           '', '**Status: completed fresh simulation; no changes to the frozen R1-03 mathematical or measurement engine.**',
           '', '## Frozen design and actual samples',
           '', '- Exactly 96 prespecified configurations: two families × six tuning values × eight spatial geometries.',
           '- **Only three randomness fields changed:** 10 new input-mask seeds; an independent input-projection base seed; an independent autonomous initial-pattern seed.',
           '- Twenty-four new autonomous calibration lattices per configuration (2,304 total) and ten new memory-projection seeds per configuration (960 evaluations).',
           '- The exact same 32 five-bit sequences, four held-out folds, ridge readout, feature dimension, CA rules, spatial weights, precision-based DNOS and three-codec DPC definition are retained.',
           '- Results are aggregated at **full configuration** level; DPC ensemble counts are NOT duplicated as independent episode-level observations.',
           '', '## Primary confirmation (prespecified four tests)',
           '', '| Family | Measure | R1-03 rho | R1-04 rho | R1-04 geom.-cluster 95% CI | R1-04 joint-resampling 95% interval | R1-04 exact 8! p | R1-04 Holm (4) p |',
           '|---|---|---:|---:|---|---|---:|---:|']
    successes=[]
    for fam in ('sigmoid','step'):
        for metric in PRIMARY:
            def get(df):return df[(df.family==fam)&(df.outcome=='memory_accuracy')&(df.metric==metric)].iloc[0]
            a=get(old);z=get(new)
            jt=joint[(joint.family==fam)&(joint.metric==metric)].iloc[0]
            lines.append('| {} | {} | {:+.3f} | {:+.3f} | [{:+.3f}, {:+.3f}] | [{:+.3f}, {:+.3f}] | {:.5f} | {:.5f} |'.format(
                fam,metric,a.spearman_within_tuning,z.spearman_within_tuning,
                z.within_tuning_cluster_boot_ci95_low,z.within_tuning_cluster_boot_ci95_high,
                jt.joint_resample_ci95_low,jt.joint_resample_ci95_high,
                z.p_exact_geometry_cluster_within_tuning,z.primary_holm_p_four_tests))
            successes.append((fam,metric,bool(z.spearman_within_tuning>0),float(z.spearman_within_tuning)))
    lines+=['', 'The same-positive-sign criterion is {}'.format('met for all four comparisons' if all(s[2] for s in successes) else 'NOT met for all comparisons'),
            '. Statistical significance is described rather than used to selectively exclude discordant effects.',
            '', '## Within-geometry changes across tuning',
            '', '| Family | Metric | R1-03 within-geometry rho | R1-04 within-geometry rho | R1-04 exact 6! p |',
            '|---|---|---:|---:|---:|']
    for fam in ('sigmoid','step'):
        for metric in PRIMARY:
            a=old[(old.family==fam)&(old.outcome=='memory_accuracy')&(old.metric==metric)].iloc[0]
            z=new[(new.family==fam)&(new.outcome=='memory_accuracy')&(new.metric==metric)].iloc[0]
            lines.append(f'| {fam} | {metric} | {a.spearman_within_geometry:+.3f} | {z.spearman_within_geometry:+.3f} | {z.p_exact_tuning_cluster_within_geometry:.5f} |')
    lines +=['', '## Seed-to-seed stability of the config-level associations',
              '', 'Each seed-specific association uses one measured memory score per configuration; the structural calibration ensemble is kept at configuration level.',
              '', '| Family | Metric | 10-seed median rho | Min..max rho | 2.5..97.5% seed quantiles (descriptive, NOT CI) |',
              '|---|---|---:|---|---|']
    for fam in ('sigmoid','step'):
        for metric in PRIMARY:
            v=seed_df[(seed_df.family==fam)&(seed_df.metric==metric)].spearman_within_tuning.to_numpy(float)
            lines.append(f'| {fam} | {metric} | {np.median(v):+.3f} | [{np.min(v):+.3f}, {np.max(v):+.3f}] | [{np.quantile(v,.025):+.3f}, {np.quantile(v,.975):+.3f}] |')
    lines+=['', '## DPC definition sensitivity',
           '', 'The primary analysis **retains** family-wide min/max normalisation, 100 occupied bins, 24 calibration patterns and the mean of gzip, lzma and zlib, applied to a three-channel uint8 raster. Alternatives only test robustness; they are not used to choose a stronger primary result.',
           '', '| Variant | Sigmoid rho | Step rho |',
           '|---|---:|---:|']
    for k in sens[sens.family=='sigmoid'].variant:
        a=sens[(sens.family=='sigmoid')&(sens.variant==k)].iloc[0]
        z=sens[(sens.family=='step')&(sens.variant==k)].iloc[0]
        lines.append(f'| {k} | {a.spearman_within_tuning:+.3f} | {z.spearman_within_tuning:+.3f} |')
    lines+=['', '## Interpretation and limits',
      '', '1. The analysis is a **fresh independent-random-stream confirmation** of R1-03 and not a reconstruction of original X-bit Figures 6 and 7.',
      '2. The same 96 design points and 32 input sequences are shared with R1-03. Replication of random conditions does not independently sample an entirely new geometry population, nor establish a causal complexity-to-memory mechanism.',
      '3. The main 95% intervals resample geometry profiles (8 clusters); additional intervals jointly perturb all eight geometry profiles, memory-seed streams and 24 autonomous pattern indices, while fixing DPC normalisation ranges to the new cohort.',
      '4. DPC is pool-sensitive. Moving from family-specific to pooled or reference-derived bounds can alter occupied-bin counts. The sensitivity table explicitly discloses whether associations remain in the same direction and approximate magnitude.',
      '5. Sigmoid gain and logistic–step relaxation are different interventions. Within-geometry tuning effects should be interpreted separately from differences across geometries at fixed tuning.',
      '6. Successful raw-array verification is a computational reproducibility check, not a mathematical theorem about complex-state computational capacity or edge of chaos.',
      '7. The same fixed-projection, exact-overwrite task correction and 24×24 lattice introduced by R1-03 are retained; neither study validates the historical injector.',
      '', '## Data outputs',
      '', '- `R1_04_PREDECLARED_DESIGN.json`: frozen plan and source checksum, created before simulator invocation.',
      '- `PROTOCOL.json` and `raw_*.npz`: complete original-mechanism R1-03 engine records for new streams.',
      '- `R1_04_VERIFY_RECEIPT.json`: independent raw-array arithmetic replay and checksum receipt.',
      '- `R1_04_PRIMARY_COMPARISON.csv`: replication versus reference statistics.',
      '- `R1_04_SEED_STABILITY.csv`: distribution across 10 independent mask seeds.',
      '- `R1_04_HIERARCHICAL_INTERVALS.csv`: geometry + seed + calibration-pattern resampling intervals.',
      '- `R1_04_DPC_SENSITIVITY.csv` and `R1_04_ADDITIONAL_COMPRESSION.csv`: descriptive codec/pooling/binning stress tests.',
      '', '## Manuscript use',
      '', 'Report the replicated configuration-level association with its family-specific distinctions. Do not treat DPC as an intrinsic system-independent scalar or a direct formal capacity estimate, and do not claim equivalence to the original X-bit experiment.', '']
    (out/'R1_04_RESULTS_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    draft=('The prespecified independent-seed confirmation retained all 96 complete parameter configurations, '+
           'the original R1-03 update/readout definitions, and the primary DNOS and three-codec DPC measures. '+
           'We generated 2,304 new autonomous calibration patterns and 960 independently seeded memory evaluations. '+
           'Configuration-level associations were recomputed using whole-geometry-profile exact permutations, '+
           'with uncertainty estimated by geometry-cluster and hierarchical resampling. '+
           'The sensitivity analysis tested alternative compression codecs, normalisation pools, raster encodings '+
           'and bin counts without selecting the method yielding the strongest association. '+
           'These new experiments use a corrected fixed input projection; they are independent-seed confirmations '+
           'of the new benchmark rather than corrections of the original Figure 6 or 7 measurements. '+
           'The results must be interpreted as empirical associations, not causal effects or a universal complexity-capacity law.\n')
    (out/'R1_04_REVIEWER1_POINT2_DRAFT.md').write_text('# Suggested addition to point 2 response\n\n'+draft,encoding='utf-8')


def run(out:Path,boots:int=1200) ->None:
    checks=core_frozen_checks()
    assert (out/'R1_04_VERIFY_RECEIPT.json').exists(), 'Run verify04.py first'
    receipt=json.loads((out/'R1_04_VERIFY_RECEIPT.json').read_text())
    assert receipt['status']=='PASS'
    summary=pd.read_csv(out/'configuration_results.csv',float_precision='round_trip')
    comp=pd.read_csv(out/'compression_per_pattern.csv',float_precision='round_trip')
    mem=pd.read_csv(out/'memory_per_seed.csv',float_precision='round_trip')
    cor=pd.read_csv(out/'correlation_results.csv',float_precision='round_trip')
    oldcor=pd.read_csv(REFERENCE/'correlation_results.csv',float_precision='round_trip')
    refcomp=pd.read_csv(REFERENCE/'compression_per_pattern.csv',float_precision='round_trip')
    sensitivity,more=build_codec_sensitivity(comp,summary,refcomp,out/'raw_autonomous_states.npz',confirmation_protocol())
    sensitivity.to_csv(out/'R1_04_DPC_SENSITIVITY.csv',index=False)
    more.to_csv(out/'R1_04_ADDITIONAL_COMPRESSION.csv',index=False)
    stability=seed_stability(summary,mem)
    stability.to_csv(out/'R1_04_SEED_STABILITY.csv',index=False)
    joint=hierarchy_bootstrap(summary,comp,mem,nboot=boots)
    joint.to_csv(out/'R1_04_HIERARCHICAL_INTERVALS.csv',index=False)
    pairs=[]
    for fam in ('sigmoid','step'):
        for metric in PRIMARY:
            def get(df):return df[(df.family==fam)&(df.outcome=='memory_accuracy')&(df.metric==metric)].iloc[0]
            a=get(oldcor);z=get(cor)
            pairs.append({'family':fam,'metric':metric,
              'reference_within_tuning_rho':a.spearman_within_tuning,
              'confirmation_within_tuning_rho':z.spearman_within_tuning,
              'reference_cluster_ci95_low':a.within_tuning_cluster_boot_ci95_low,
              'reference_cluster_ci95_high':a.within_tuning_cluster_boot_ci95_high,
              'confirmation_cluster_ci95_low':z.within_tuning_cluster_boot_ci95_low,
              'confirmation_cluster_ci95_high':z.within_tuning_cluster_boot_ci95_high,
              'confirmation_exact_geometry_cluster_p':z.p_exact_geometry_cluster_within_tuning,
              'confirmation_holm_four_p':z.primary_holm_p_four_tests,
              'reference_within_geometry_rho':a.spearman_within_geometry,
              'confirmation_within_geometry_rho':z.spearman_within_geometry,
              'confirmation_exact_tuning_cluster_p':z.p_exact_tuning_cluster_within_geometry,
              'same_positive_direction':bool(a.spearman_within_tuning>0 and z.spearman_within_tuning>0)})
    comparisons=pd.DataFrame(pairs)
    comparisons.to_csv(out/'R1_04_PRIMARY_COMPARISON.csv',index=False)
    scatter_figure_comparison(oldcor,cor,out)
    sensitivity_figure(sensitivity,out)
    report(out,oldcor,cor,summary,sensitivity,stability,joint)
    audit={'status':'PASS','n_primary_comparisons':4,
           'same_positive_direction_count':int(comparisons.same_positive_direction.sum()),
           'n_seed_stability_rows':len(stability),'n_dpc_sensitivity_rows':len(sensitivity),
           'hierarchical_bootstraps':boots,
           'primary_analysis_unmodified':True,
           'experiment_frozen_sha256':checks['original_core_sha256']}
    (out/'R1_04_ANALYSIS_RECEIPT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
    print(comparisons.to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('RESULTS_CONFIRM'))
    ap.add_argument('--bootstraps',type=int,default=1200)
    a=ap.parse_args();run(a.out,boots=a.bootstraps)
