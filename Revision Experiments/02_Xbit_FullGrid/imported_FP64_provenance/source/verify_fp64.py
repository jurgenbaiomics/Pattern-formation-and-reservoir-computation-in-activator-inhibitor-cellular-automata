#!/usr/bin/env python3
"""Verify completed FP64 recovery; deep mode rechecks every held-out readout."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from fresh_xmem import Protocol,all_sequences,standard_folds
from figure6_pilot import make_schedule,fixed_sites
from figure6_continue_fp64 import V2_FIELDNAMES,predict_folds_fp64

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--deep',action='store_true')
a=parser.parse_args();d=a.out
manifest=json.loads((d/'PROTOCOL_FP64.json').read_text(encoding='utf-8'))
with (d/'figure6_fp64_results.csv').open(newline='',encoding='utf-8') as f:
    reader=csv.DictReader(f)
    assert tuple(reader.fieldnames or ())==V2_FIELDNAMES,'Incorrect CSV header'
    rows=list(reader)
assert len(rows)==manifest['n_jobs'],f'Incomplete: {len(rows)}/{manifest["n_jobs"]}'
assert len({(r['config_id'],r['challenge'],r['projection_seed']) for r in rows})==len(rows)
assert (d/'PASS_FP64.json').is_file(),'Completion receipt missing'
receipt=json.loads((d/'PASS_FP64.json').read_text(encoding='utf-8'))
assert receipt['n_rows']==len(rows) and receipt['status']=='PASS_COMPLETE_FP64'
p=Protocol(memory_seeds=tuple(manifest['projection_seeds']))
folds=standard_folds(p);bits=all_sequences()
for ix,row in enumerate(rows,1):
    rfile=d/row['raw_file']
    assert rfile.is_file(),rfile
    correct=int(row['correct_bits']);icorrect=int(row['immediate_correct_bits']);nbits=int(row['total_bits'])
    assert nbits==160
    assert abs(float(row['delayed_accuracy'])-correct/nbits)<1e-12
    assert abs(float(row['immediate_accuracy'])-icorrect/nbits)<1e-12
    if a.deep:
        with np.load(rfile,allow_pickle=False) as arr:
            assert np.array_equal(arr['true_bits'],bits)
            assert np.array_equal(arr['folds'],folds)
            assert np.array_equal(arr['sites'],fixed_sites(p,int(row['projection_seed']),float(row['write_fraction'])))
            assert np.array_equal(arr['tokens'],make_schedule(int(row['horizon']))[0])
            assert np.isfinite(arr['delayed']).all() and np.isfinite(arr['immediate']).all()
            assert int(np.sum(arr['predictions']==bits))==correct
            assert int(np.sum(arr['immediate_predictions']==bits))==icorrect
            assert np.array_equal(arr['predictions'],predict_folds_fp64(arr['delayed'],bits,folds,p.alpha_ridge))
            assert np.array_equal(arr['immediate_predictions'],predict_folds_fp64(arr['immediate'],bits,folds,p.alpha_ridge))
            if row['record_origin']=='rescored_from_v1_raw':
                assert int(row['v1_prediction_bit_flips'])==np.count_nonzero(arr['predictions']!=arr['v1_predictions'])
                assert int(row['v1_immediate_prediction_bit_flips'])==np.count_nonzero(arr['immediate_predictions']!=arr['v1_immediate_predictions'])
    if ix%500==0:print('Verified',ix,'/',len(rows),flush=True)
print(f'PASS: FP64 recovery {len(rows)}/{manifest["n_jobs"]}; deep={a.deep}')
print('Origin counts:',receipt['origin_counts'])
print('Rows with modified v1 delayed predictions:',receipt['rows_with_changed_delayed_predictions'])
