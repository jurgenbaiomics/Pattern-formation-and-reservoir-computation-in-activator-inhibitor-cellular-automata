"""PAPER2-WIDE-READOUT-RECOVERY/1.0: provenance-safe, resume-in-place patch.

Only modifies five_probe_xbit.py, and the code-hash entry in the run's
DESIGN_LOCK.json AFTER replaying all prior committed X-bit predictions.
No scientific design, source CA, data arrays, stage receipts or historical
results are changed. Any disagreement rolls back the code and the lock.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

PATCH_DIR=Path(__file__).resolve().parent
ROOT=PATCH_DIR.parent
PATCHED=PATCH_DIR/'five_probe_xbit.py'
TARGET=ROOT/'five_probe_xbit.py'
ORIGINAL_EXPECTED='997335ced7ac02e3a1e48ae6b06a7be77d9262dc138f74935bb4633d166e7951'


def sha(b):return hashlib.sha256(b).hexdigest()


def write_atomic(p,b):
    p=Path(p);temp=p.with_name(p.name+'.recoverytmp')
    temp.write_bytes(b)
    temp.replace(p)


def audit_all_saved_xbit(out):
    import numpy as np
    from five_probe_xbit import readout_by_position,readout_shared
    from wide_design import CONDITIONS,file_sha
    locked_design=json.loads((out/'DESIGN_LOCK.json').read_text(encoding='utf-8'))['design']
    stage_counts={}; readouts=0
    for stage in ('screen','tune'):
        stage_root=out/'stages'/stage
        if not stage_root.is_dir():
            if stage=='screen':raise RuntimeError('Stage A screen directory missing')
            continue
        units=sorted(stage_root.glob('units/*/SCORES_seed_*.json'))
        if not units:raise RuntimeError(f'No committed saved units for {stage}')
        stage_counts[stage]=len(units)
        for i,receipt_file in enumerate(units,1):
            info=json.loads(receipt_file.read_text(encoding='utf-8'))
            prefix=receipt_file.stem.replace('SCORES_seed_','')
            xp=receipt_file.with_name('XBIT_seed_'+prefix+'.npz')
            mp=receipt_file.with_name('MNIST_seed_'+prefix+'.npz')
            if not xp.is_file() or not mp.is_file():
                raise RuntimeError(f'Incomplete committed unit: {receipt_file}')
            if file_sha(xp)!=info['xbit_sha256'] or file_sha(mp)!=info['mnist_sha256']:
                raise RuntimeError(f'Unit hash mismatch: {receipt_file}')
            with np.load(xp,allow_pickle=False) as data:
                folds=data['folds']
                for condition,_,_ in CONDITIONS:
                    tag=condition.replace('/','_'); bits=data[f'bits_{tag}']
                    for lam in locked_design['stage_lambdas'][stage]:
                        lk=f'{tag}_{round(lam*100):03d}'
                        delayed=data[f'delayed_{lk}']; immediate=data[f'immediate_{lk}']
                        for fn,features,kind in [
                            (readout_shared,delayed,'pred_shared'),
                            (readout_by_position,delayed,'pred_position'),
                            (readout_shared,immediate,'pred_immediate')]:
                            pred=fn(features,bits,folds,10.0)
                            if not np.array_equal(pred,data[f'{kind}_{lk}']):
                                raise RuntimeError(f'Readout changed for saved {stage}/{info["config_id"]}/{info["seed"]} {lk} {kind}: DO NOT MIX OLD AND NEW RESULTS')
                            readouts+=1
            if i==1 or i%8==0 or i==len(units):
                print(f'REPLAY {stage}: {i}/{len(units)} committed units match (no changes to raw arrays)',flush=True)
    return stage_counts,readouts


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',required=True)
    args=a.parse_args()
    out=Path(args.out).resolve();lock_path=out/'DESIGN_LOCK.json'
    if not lock_path.is_file():raise RuntimeError(f'Design lock missing: {lock_path}')
    current=TARGET.read_bytes();patch=PATCHED.read_bytes()
    if sha(current)!=ORIGINAL_EXPECTED:
        if sha(current)==sha(patch) and (out/'NUMERIC_RECOVERY_01'/'PASS.json').is_file():
            print('ALREADY_PATCHED_AND_AUDITED: use --resume for Stage B',flush=True);return
        raise RuntimeError('Original readout file hash does not match this patch. Do not overwrite custom edits.')
    old_lock=lock_path.read_bytes(); doc=json.loads(old_lock)
    if sha(current)!=doc['code_hashes']['five_probe_xbit.py']:
        raise RuntimeError('Existing frozen code hash mismatch: stop and inspect')
    sys.path.insert(0,str(ROOT))
    from wide_design import code_hashes,digest,check_assets,file_sha
    if code_hashes(ROOT)!=doc['code_hashes']:
        raise RuntimeError('Another code file differs from frozen lock: stop and inspect')
    if digest(doc['design'])!=doc['design_sha256']:
        raise RuntimeError('Experiment design lock not valid')
    check_assets(ROOT)
    a_receipt=out/'stages'/'screen'/'VERIFY_PASS.json'
    if not a_receipt.is_file() or json.loads(a_receipt.read_text(encoding='utf-8')).get('status')!='PASS':
        raise RuntimeError('Stage A must be completed and verified before readout recovery')
    tune=out/'stages'/'tune'
    if not tune.is_dir():raise RuntimeError('Stage B directory missing')
    if (tune/'COMPLETE.json').exists():
        raise RuntimeError('Stage B already complete: do not apply mid-run recovery')
    if (out/'stages'/'confirm').exists():
        raise RuntimeError('Stage C exists, expected only Stage B partial')
    backup_dir=out/'NUMERIC_RECOVERY_01'
    if backup_dir.exists():raise RuntimeError(f'Recovery directory exists already: {backup_dir}')
    backup_dir.mkdir()
    (backup_dir/'ORIGINAL_five_probe_xbit.py').write_bytes(current)
    (backup_dir/'ORIGINAL_DESIGN_LOCK.json').write_bytes(old_lock)
    old_receipt=a_receipt.read_bytes()
    (backup_dir/'ORIGINAL_SCREEN_VERIFY_PASS.json').write_bytes(old_receipt)
    print('Preflight: frozen design, original CA sources and Stage A verification PASS.',flush=True)
    write_atomic(TARGET,patch)
    nextdoc=dict(doc)
    nextdoc['code_hashes']=dict(doc['code_hashes'])
    nextdoc['code_hashes']['five_probe_xbit.py']=sha(patch)
    newlock=(json.dumps(nextdoc,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')
    write_atomic(lock_path,newlock)
    try:
        from wide_design import lock_read
        lock_read(out,ROOT)
        # Import the newly installed readout AFTER updating source.
        count, n_readouts=audit_all_saved_xbit(out)
        if a_receipt.read_bytes()!=old_receipt:
            raise RuntimeError('Stage A verification receipt changed unexpectedly')
        newdoc=json.loads(lock_path.read_bytes())
        if digest(newdoc['design'])!=doc['design_sha256']:
            raise RuntimeError('Design hash changed')
        if newdoc['code_hashes'].keys()!=doc['code_hashes'].keys():
            raise RuntimeError('Unexpected added/removed code hashes')
        if any(newdoc['code_hashes'][k]!=v for k,v in doc['code_hashes'].items() if k!='five_probe_xbit.py'):
            raise RuntimeError('Unrelated source hash changed')
        receipt={'status':'PASS_NUMERIC_READOUT_PATCH','release':'PAPER2-WIDE-READOUT-RECOVERY/1.0',
           'design_sha256_unchanged':doc['design_sha256'],
           'old_readout_sha256':sha(current),'patched_readout_sha256':sha(patch),
           'old_lock_sha256':sha(old_lock),'patched_lock_sha256':sha(newlock),
           'committed_units_unmodified':count,'readouts_replayed_without_change':n_readouts,
           'source_CA_unchanged':True,'stage_data_unmodified':True,
           'numerical_fix':'Original float32 readout unchanged when successful. On sklearn nonfinite scaling failure, rerun that fit in float64, with subnormal float32 scale columns treated as unstandardized (scale=1), fitted solely on training folds.',
           'notes':'Readout-only numerical recovery. Prespecified experimental designs, CA trajectory arrays, old XBIT/MNIST predictions and Stage A selection unchanged.'}
        write_atomic(backup_dir/'PASS.json',(json.dumps(receipt,indent=2,sort_keys=True)+'\n').encode())
        print(json.dumps(receipt,indent=2),flush=True)
    except BaseException:
        write_atomic(TARGET,current)
        write_atomic(lock_path,old_lock)
        write_atomic(a_receipt,old_receipt)
        print('ROLLBACK: original code and code-hash lock restored. Saved stage arrays never changed.',file=sys.stderr,flush=True)
        raise

if __name__=='__main__':main()
