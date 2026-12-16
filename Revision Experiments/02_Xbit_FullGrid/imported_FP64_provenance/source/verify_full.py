#!/usr/bin/env python3
"""Verify Figure 6 full data. --deep rechecks raw bit predictions and fold readouts."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from fresh_xmem import Protocol, configs, standard_folds, all_sequences
from figure6_pilot import make_schedule, fixed_sites, predict_folds, CHALLENGES

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out',type=Path,required=True)
ap.add_argument('--deep',action='store_true',help='Recompute 4-fold predictions from saved feature arrays')
a=ap.parse_args()
d=a.out
m=json.loads((d/'PROTOCOL_FULL.json').read_text())
rows=list(csv.DictReader((d/'figure6_full_results.csv').open(newline='',encoding='utf-8')))
if len(rows)!=m['n_jobs']:raise AssertionError(f'Unexpected row count: {len(rows)} != {m["n_jobs"]}')
assert len(set((r['config_id'],r['challenge'],r['projection_seed']) for r in rows))==len(rows)
assert set(r['family'] for r in rows)=={'sigmoid','step'} if m['n_jobs']>=8 else True
p=Protocol()
folds=standard_folds(p)
for k,r in enumerate(rows,1):
    ncorrect=int(r['correct_bits']); nbits=int(r['total_bits'])
    assert nbits==160 and 0<=ncorrect<=nbits
    assert abs(ncorrect/nbits-float(r['delayed_accuracy']))<1e-12
    assert abs(int(r['immediate_correct_bits'])/nbits-float(r['immediate_accuracy']))<1e-12
    assert int(r['horizon'])-1==int(r['distractors'])
    assert int(r['horizon'])+10==int(r['tokens_per_episode'])
    raw_path=d/r['raw_file']
    assert raw_path.is_file(),raw_path
    if a.deep:
        with np.load(raw_path,allow_pickle=False) as arr:
            bits=arr['true_bits']; pred=arr['predictions'];ipred=arr['immediate_predictions']
            assert bits.shape==pred.shape==ipred.shape==(32,5)
            assert np.array_equal(bits,all_sequences())
            assert np.array_equal(arr['folds'],folds)
            assert np.array_equal(arr['sites'],fixed_sites(p,int(r['projection_seed']),float(r['write_fraction'])))
            assert np.array_equal(arr['tokens'],make_schedule(int(r['horizon']))[0])
            assert int(np.sum(pred==bits))==ncorrect
            assert int(np.sum(ipred==bits))==int(r['immediate_correct_bits'])
            assert np.array_equal(pred,predict_folds(arr['delayed'],bits,folds,p.alpha_ridge))
            assert np.array_equal(ipred,predict_folds(arr['immediate'],bits,folds,p.alpha_ridge))
    if k%500==0:print(f'Checked {k}/{len(rows)}',flush=True)
receipt_file=d/'PASS_FULL.json'
assert receipt_file.is_file(), 'Missing completion receipt'
receipt=json.loads(receipt_file.read_text())
assert receipt['n_rows']==len(rows) and receipt['status']=='PASS_COMPLETE'
print(f'PASS: {len(rows)}/{m["n_jobs"]} records, unique job keys, accuracy counts and raw files checked; deep={a.deep}')
print(f'MODE: {m["type"]}')
