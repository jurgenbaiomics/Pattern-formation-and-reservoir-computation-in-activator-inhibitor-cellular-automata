#!/usr/bin/env python3
"""Recompute all XMEM-R1-03 metrics from saved fresh raw arrays (NO CA rerun)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fresh_xmem import (Protocol,configs,all_sequences,standard_folds,heldout_memory,
                        observed_dnos,compression_ratios,add_dpc,correlations,
                        raw_task_file)


def verify(output:Path) -> dict:
    p=Protocol()
    meta=json.loads((output/'PROTOCOL.json').read_text())
    assert meta['version']=='XMEM-R1-03/1.0.0'
    assert meta['input_projection']=='fixed_per_seed_across_tokens_and_episodes'
    assert meta['dnos_legacy_p']==p.dnos_legacy_p
    cfgs=configs(); ids=[c.config_id for c in cfgs]
    with np.load(output/'raw_autonomous_states.npz',allow_pickle=False) as npz:
        states=npz['final_states']; aid=npz['config_ids'].tolist()
    with np.load(output/'raw_memory_features.npz',allow_pickle=False) as npz:
        features=npz['features']; immediate=npz['immediate_features']
        labels=npz['labels']; fold=npz['folds'];mid=npz['config_ids'].tolist();seeds=npz['seeds']
    assert aid==mid==ids
    assert states.shape==(96,p.autonomous_replicates,p.side,p.side)
    assert features.shape==(96,5,32,5,(p.side//p.pooled_block)**2)
    assert immediate.shape==features.shape
    assert np.array_equal(labels,all_sequences())
    assert np.array_equal(fold,standard_folds(p))
    assert np.array_equal(seeds,p.memory_seeds)
    summary=pd.read_csv(output/'configuration_results.csv',float_precision='round_trip')
    compression=pd.read_csv(output/'compression_per_pattern.csv',float_precision='round_trip')
    memory=pd.read_csv(output/'memory_per_seed.csv')
    correlation=pd.read_csv(output/'correlation_results.csv',float_precision='round_trip')
    assert len(summary)==96 and len(compression)==96*p.autonomous_replicates
    assert len(memory)==96*len(p.memory_seeds)
    assert len(correlation)==24
    assert not summary.duplicated('config_id').any()
    if not np.isfinite(states).all() or not np.isfinite(features).all():
        raise ValueError('Nonfinite saved state/features')
    checked_patterns=0;checked_memory=0
    for ci,c in enumerate(cfgs):
        row=summary.set_index('config_id').loc[c.config_id]
        dnos=[];dnosb=[]
        for k in range(p.autonomous_replicates):
            rec=compression[(compression.config_id==c.config_id)&(compression.replicate==k)]
            assert len(rec)==1
            rec=rec.iloc[0]
            dn,db,sd,outside,const=observed_dnos(states[ci,k],p)
            assert dn==rec.DNOS_p7 and db==rec.DNOS_bin100
            assert np.isclose(sd,rec.state_std,atol=1e-6)
            cr=compression_ratios(states[ci,k])
            for codec in ('gzip','lzma','zlib'):
                assert np.isclose(cr[codec],rec[codec],atol=1e-12), (c.config_id,k,codec)
            dnos.append(dn);dnosb.append(db)
            checked_patterns+=1
        assert np.isclose(np.mean(dnos),row.DNOS_p7,atol=1e-6)
        assert np.isclose(np.mean(dnosb),row.DNOS_bin100,atol=1e-6)
        accuracies=[];probe_scores=[]
        for si,seed in enumerate(p.memory_seeds):
            rec=memory[(memory.config_id==c.config_id)&(memory.seed==seed)]
            assert len(rec)==1
            rec=rec.iloc[0]
            res=heldout_memory(features[ci,si],labels,fold,p)
            pr=heldout_memory(immediate[ci,si],labels,fold,p)
            assert np.isclose(res['accuracy'],rec.memory_accuracy,atol=1e-12)
            assert np.isclose(pr['accuracy'],rec.probe_accuracy,atol=1e-12)
            assert res['bit_correct']==rec.bit_correct
            accuracies.append(res['accuracy']);probe_scores.append(pr['accuracy'])
            checked_memory+=1
        assert np.isclose(np.mean(accuracies),row.memory_accuracy,atol=1e-12)
        assert np.isclose(np.mean(probe_scores),row.probe_accuracy,atol=1e-12)
    reconstructed=add_dpc(compression,summary.drop(columns=[col for col in summary.columns
                              if col.startswith('DPC_')]),p)
    for metric in ('DPC_gzip','DPC_lzma','DPC_zlib','DPC_three_codec'):
        u=reconstructed.set_index('config_id').loc[ids,metric].to_numpy(float)
        v=summary.set_index('config_id').loc[ids,metric].to_numpy(float)
        assert np.allclose(u,v,atol=1e-12),metric
    rerun=correlations(summary,p)
    for metric in ('spearman_marginal','spearman_within_tuning',
                   'p_exact_geometry_cluster_within_tuning',
                   'p_exact_tuning_cluster_within_geometry',
                   'primary_holm_p_four_tests'):
        assert np.allclose(rerun[metric].to_numpy(float),correlation[metric].to_numpy(float),
                           equal_nan=True,atol=1e-12),metric
    def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    receipt={'status':'PASS','configurations':len(cfgs),
             'autonomous_patterns_verified':checked_patterns,
             'memory_seed_readouts_verified':checked_memory,
             'readout_folds_per_seed':p.cv_folds,
             'raw_arrays_reanalysed_without_simulation':True,
             'protocol_sha256':sha256(output/'PROTOCOL.json'),
             'raw_states_sha256':sha256(output/'raw_autonomous_states.npz'),
             'raw_memory_sha256':sha256(output/'raw_memory_features.npz'),
             'analysis_file_sha256':sha256(output/'configuration_results.csv'),
             'warning':'New corrected/fixed-projection experiment, not a historical X-bit replication.'}
    (output/'VERIFY_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--out',type=Path,default=Path('RESULTS_FULL'))
    a=pa.parse_args()
    print(json.dumps(verify(a.out),indent=2))
