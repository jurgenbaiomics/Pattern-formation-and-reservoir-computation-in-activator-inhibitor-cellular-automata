#!/usr/bin/env python3
"""Independent raw-array reanalysis of XMEM-R1-04, without CA simulation."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from frozen_core import fresh_xmem as b
from run04 import confirmation_protocol, core_frozen_checks, REFERENCE


def sha(path:Path) ->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for ch in iter(lambda:f.read(1<<20),b''):h.update(ch)
    return h.hexdigest()


def verify(out:Path) -> dict:
    out=Path(out)
    checks=core_frozen_checks()
    p=confirmation_protocol()
    design=json.loads((out/'R1_04_PREDECLARED_DESIGN.json').read_text())
    meta=json.loads((out/'PROTOCOL.json').read_text())
    assert design['release']=='XMEM-R1-04/1.0'
    assert design['frozen_checks']==checks
    assert meta['version']==b.VERSION  # R1-03 frozen engine is intentionally unchanged
    for key,val in asdict(p).items():
        assert key in meta
        if isinstance(val,tuple):assert meta[key]==list(val)
        else: assert meta[key]==val,(key,meta[key],val)
    cfg=b.configs();ids=[x.config_id for x in cfg]
    with np.load(out/'raw_autonomous_states.npz',allow_pickle=False) as s:
        states=s['final_states']; initial=s['initial_states'];stateids=s['config_ids'].tolist()
    with np.load(out/'raw_memory_features.npz',allow_pickle=False) as s:
        feat=s['features'];immediate=s['immediate_features']; labels=s['labels']
        folds=s['folds'];memoryids=s['config_ids'].tolist();seeds=s['seeds'].tolist()
    assert stateids==memoryids==ids
    assert states.shape==(96,p.autonomous_replicates,p.side,p.side)
    assert initial.shape==(p.autonomous_replicates,p.side,p.side)
    assert feat.shape==(96,len(p.memory_seeds),32,5,(p.side//p.pooled_block)**2)
    assert immediate.shape==feat.shape
    assert seeds==list(p.memory_seeds)
    assert np.array_equal(labels,b.all_sequences())
    assert np.array_equal(folds,b.standard_folds(p))
    assert np.isfinite(states).all() and np.isfinite(feat).all()
    summary=pd.read_csv(out/'configuration_results.csv',float_precision='round_trip')
    comp=pd.read_csv(out/'compression_per_pattern.csv',float_precision='round_trip')
    mem=pd.read_csv(out/'memory_per_seed.csv',float_precision='round_trip')
    cor=pd.read_csv(out/'correlation_results.csv',float_precision='round_trip')
    assert len(summary)==96 and len(comp)==96*p.autonomous_replicates
    assert len(mem)==96*len(p.memory_seeds) and len(cor)==24
    assert not summary.config_id.duplicated().any()
    assert np.array_equal(summary.config_id,ids)
    old=pd.read_csv(REFERENCE/'configuration_results.csv')
    assert np.array_equal(old.config_id,summary.config_id)
    for k in ('family','tuning','geo_id','Ra','Ri','Wa','Wi'):
        x=summary[k].to_numpy();y=old[k].to_numpy()
        if k in ('tuning','Wa','Wi'):assert np.allclose(x,y,atol=1e-12,rtol=0),k
        else: assert np.array_equal(x,y),k
    compidx=comp.set_index(['config_id','replicate'])
    memidx=mem.set_index(['config_id','seed'])
    for i,c in enumerate(cfg):
        dn=[];nb=[];accuracies=[];prob=[]
        for j in range(p.autonomous_replicates):
            row=compidx.loc[(c.config_id,j)]
            a,d,sd,outside,const=b.observed_dnos(states[i,j],p)
            assert a==int(row.DNOS_p7) and d==int(row.DNOS_bin100)
            assert np.isclose(sd,row.state_std,atol=1e-6)
            ratios=b.compression_ratios(states[i,j])
            for codec in b.COMPRESSORS:
                assert np.isclose(ratios[codec],row[codec],atol=1e-12)
            dn.append(a);nb.append(d)
        for si,seed in enumerate(p.memory_seeds):
            row=memidx.loc[(c.config_id,seed)]
            r=b.heldout_memory(feat[i,si],labels,folds,p)
            q=b.heldout_memory(immediate[i,si],labels,folds,p)
            assert r['bit_correct']==row.bit_correct
            assert np.isclose(r['accuracy'],row.memory_accuracy,atol=1e-12)
            assert np.isclose(q['accuracy'],row.probe_accuracy,atol=1e-12)
            accuracies.append(r['accuracy']);prob.append(q['accuracy'])
        row=summary.iloc[i]
        assert np.isclose(row.DNOS_p7,np.mean(dn),atol=1e-6)
        assert np.isclose(row.DNOS_bin100,np.mean(nb),atol=1e-6)
        assert np.isclose(row.memory_accuracy,np.mean(accuracies),atol=1e-12)
        assert np.isclose(row.probe_accuracy,np.mean(prob),atol=1e-12)
    calc=b.add_dpc(comp,summary.drop(columns=[c for c in summary.columns if c.startswith('DPC_')]),p)
    for k in (*['DPC_'+c for c in b.COMPRESSORS],'DPC_three_codec'):
        assert np.allclose(calc[k].to_numpy(float),summary[k].to_numpy(float),atol=1e-12),k
    calc=b.correlations(summary,p)
    for k in ('spearman_marginal','spearman_within_tuning',
              'p_exact_geometry_cluster_within_tuning','p_exact_tuning_cluster_within_geometry',
              'primary_holm_p_four_tests','within_tuning_cluster_boot_ci95_low',
              'within_tuning_cluster_boot_ci95_high'):
        assert np.allclose(calc[k],cor[k],atol=1e-12,equal_nan=True),k
    receipt={'status':'PASS','release':design['release'],
         'independent_memory_seeds':list(p.memory_seeds),
         'reference_memory_seeds':list(b.Protocol().memory_seeds),
         'frozen_core_sha256':checks['original_core_sha256'],
         'configuration_rows_verified':96,
         'autonomous_patterns_verified':len(comp),
         'memory_seed_readouts_verified':len(mem),
         'readout_folds_per_seed':p.cv_folds,
         'raw_arrays_reanalysed_without_simulation':True,
         'design_sha256':sha(out/'R1_04_PREDECLARED_DESIGN.json'),
         'raw_states_sha256':sha(out/'raw_autonomous_states.npz'),
         'raw_memory_sha256':sha(out/'raw_memory_features.npz'),
         'configuration_results_sha256':sha(out/'configuration_results.csv'),
         'reference_configuration_results_sha256':sha(REFERENCE/'configuration_results.csv'),
         'interpretation':'Independent RNG replication of R1-03; not historical X-bit replication and not a new spatial geometry sample'}
    (out/'R1_04_VERIFY_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--out',type=Path,default=Path('RESULTS_CONFIRM'))
    a=arg.parse_args()
    print(json.dumps(verify(a.out),indent=2))
