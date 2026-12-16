"""Independent read-only verification of frozen test selection and saved predictions."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from r105_core import SOURCE_SHA256,CONFIG_BY_NAME, json_digest, sha_file, sort_select


def read_rows(path:Path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def fail(condition:bool,message:str):
    if not condition:raise AssertionError(message)


def verify(out: Path) -> dict:
    out=Path(out).resolve()
    lock=json.loads((out/'DESIGN_LOCK.json').read_text(encoding='utf-8'))
    doc=lock['protocol']
    fail(lock['design_sha256']==json_digest(doc),'design hash mismatch')
    fail(lock['source_hashes'].get('mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py')==SOURCE_SHA256,'original source hash mismatch')
    data=json.loads((out/'DATASET_LOCK.json').read_text(encoding='utf-8'))
    synthetic=data['data_type']!='OFFICIAL_MNIST'
    fail((doc['data_mode']=='mnist')!=synthetic,'data type / lock mismatch')
    all_test=[]; all_val=[];runs=0
    for i in range(1,doc['runs']+1):
        d=out/'runs'/f'run_{i:03d}'
        completed=json.loads((d/'TEST_COMPLETE.json').read_text(encoding='utf-8'))
        splitlock=json.loads((d/'SPLIT_LOCK.json').read_text(encoding='utf-8'))
        sel=json.loads((d/'SELECTION_LOCK.json').read_text(encoding='utf-8'))
        plan=json.loads((d/'TEST_PLAN_LOCK.json').read_text(encoding='utf-8'))
        fail(completed['status']=='COMPLETE','not complete')
        fail(completed['design_sha256']==lock['design_sha256'],'run design differs')
        fail(completed['selection_lock_sha256']==sha_file(d/'SELECTION_LOCK.json'),'selection lock was changed')
        fail(completed['test_plan_sha256']==sha_file(d/'TEST_PLAN_LOCK.json'),'test plan changed')
        fail(completed['test_scores_sha256']==sha_file(d/'test_scores.csv'),'test table changed')
        fail(completed['predictions_sha256']==sha_file(d/'test_predictions.npz'),'prediction archive changed')
        fail(splitlock['split_sha256']==sha_file(d/'split_indices.npz'),'split indices changed')
        fail(sel['design_sha256']==lock['design_sha256'],'selection design differs')
        fail(sel['validation_sha256']==sha_file(d/'validation_grid.csv'),'validation grid changed')
        fail(plan['selection_lock_sha256']==sha_file(d/'SELECTION_LOCK.json'),'plan made before/after changed selection')
        split=np.load(d/'split_indices.npz',allow_pickle=False)
        tr,va,te=(split[n] for n in ('train','val','test'))
        fail(len(tr)==doc['train_n'] and len(va)==doc['val_n'] and len(te)==doc['test_n'],'split sizes')
        fail(len(set(tr))==len(tr) and len(set(va))==len(va) and len(set(te))==len(te),'duplicated image in split')
        fail(len(set(tr)&set(va))==0,'train-val overlap')
        trainpool=60000 if not synthetic else 1000
        fail(max(tr.max(),va.max())<trainpool<=te.min(),'official test disjointness violated')
        val=read_rows(d/'validation_grid.csv')
        selected=sort_select(val)
        fail(set(selected)==set(doc['selection_groups']),'selection groups differ')
        for row in sel['chosen']:
            rr=selected[row['group']]
            fail(row['config']==rr['config'] and row['model']==rr['model'] and
                 abs(float(row['readout_param'])-float(rr['readout_param']))<1e-12,
                 'test-chosen settings not selected using validation')
            fail(abs(float(row['val_accuracy'])-float(rr['val_accuracy']))<1e-9,
                 'selected validation accuracy mismatch')
        fail(len(sel['chosen'])==len(doc['selection_groups']),'selected group count mismatch')
        allowed={(p['group'],p['model'],p['config'],float(p['readout_param'])) for p in plan['plan']}
        tests=read_rows(d/'test_scores.csv')
        seen={(r['group'],r['model'],r['config'],float(r['readout_param'])) for r in tests}
        fail(len(tests)==len(allowed) and seen==allowed,'test evaluations not exactly frozen plan')
        fail(len({r['test_key'] for r in tests})==len(tests),'predictions key duplicate')
        with np.load(d/'test_predictions.npz',allow_pickle=False) as p:
            targets=p['test_y_true']
            fail(len(targets)==doc['test_n'],'test targets length')
            fail(np.array_equal(p['test_original_indices'],te),'test indices differ from split lock')
            for r in tests:
                key=r['test_key']
                fail(key in p.files,f'prediction missing {key}')
                pred=p[key]
                fail(pred.shape==targets.shape,'prediction shape mismatch')
                acc=np.mean(pred==targets)
                fail(abs(float(acc)-float(r['test_accuracy']))<1e-12,'accuracy not reconstructed')
                matches=[t for t in val if t['model']==r['model'] and
                         t['config']==r['config'] and
                         abs(float(t['readout_param'])-float(r['readout_param']))<1e-12]
                fail(len(matches)==1,'selected validation record not uniquely identified')
                fail(abs(float(r['val_accuracy'])-float(matches[0]['val_accuracy']))<1e-8,
                     'incorrect val metadata')
        # Nested original AI rule has no positive-branch events if lambda <= 1.
        for r in val:
            if r['model']=='ai' and r['config'] in CONFIG_BY_NAME:
                cfg=CONFIG_BY_NAME[r['config']]
                if cfg.nested and cfg.lb<=1.0:
                    fail(float(r['activity_fraction'])<=1e-7,
                         'nested original AI reported positive threshold branch')
        runs+=1
        all_test.extend(tests);all_val.extend(val)
    result={'status':'PASS','release':doc['release'],'data_type':data['data_type'],
       'independent_runs_verified':runs,'selected_test_evaluations_verified':len(all_test),
       'validation_grid_rows_verified':len(all_val),
       'all_test_metrics_reconstructed_from_predictions':True,
       'all_test_evaluations_validation_selected_or_prespecified_matched_controls':True,
       'original_source_sha256':SOURCE_SHA256,
       'design_sha256':lock['design_sha256'],
       'caution':'Synthetic smoke results are NOT valid scientific MNIST evidence' if synthetic else
          'Official MNIST split verified; still requires scientific review and manuscript claim audit.'}
    (out/'VERIFICATION_RECEIPT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',default='RESULTS_MNIST_R1_05')
    a=p.parse_args();verify(Path(a.out))
