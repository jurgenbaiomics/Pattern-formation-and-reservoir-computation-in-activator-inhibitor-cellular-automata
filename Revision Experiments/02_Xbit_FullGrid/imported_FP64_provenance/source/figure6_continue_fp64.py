#!/usr/bin/env python3
"""Figure 6 FP64 readout recovery: reuse frozen v1 state features, compute missing jobs.

Does NOT alter v1 code, CSV, manifest or raw files. Every row in the v2 dataset
is scored with identical float64 StandardScaler+Ridge. Original input simulator,
challenged conditions, geometry/seed design and Ridge alpha are unchanged.

Usage:
  python figure6_continue_fp64.py --source FIGURE6_FULL_DATA --out FIGURE6_FULL_DATA_FP64
  python figure6_continue_fp64.py --source FIGURE6_FULL_DATA --out FIGURE6_FULL_DATA_FP64 --resume
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fresh_xmem import Protocol, standard_folds, all_sequences
from figure6_pilot import fixed_sites, make_schedule, simulate
from figure6_full import (
    DEFAULT_SEEDS, FIELDNAMES, VERSION as V1_VERSION,
    atomic_npz, make_jobs, row_key, sha256,
)

VERSION = 'FIGURE6-FULL-20261115-FP64-RECOVERY-v2'
EXTRA_FIELDS = (
    'record_origin', 'v1_correct_bits', 'v1_immediate_correct_bits',
    'v1_prediction_bit_flips', 'v1_immediate_prediction_bit_flips',
)
V2_FIELDNAMES = FIELDNAMES + EXTRA_FIELDS


def predict_folds_fp64(features: np.ndarray, labels: np.ndarray,
                       folds: np.ndarray, alpha: float) -> np.ndarray:
    """Minimal numerical correction: train-only StandardScaler and Ridge in float64.

    The original features are stored as float32 and remain unchanged; casting
    BEFORE the scaler prevents sklearn from casting a nonzero scale below the
    float32 smallest subnormal to zero during its in-place transform.
    No clipping, feature filtering, imputation, tuning or test-label access.
    """
    if features.shape[0:2] != labels.shape or features.ndim != 3:
        raise ValueError('Feature array/label dimensions mismatch')
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite original CA features (not a scaling failure)')
    preds = np.empty_like(labels, dtype=np.int8)
    for fold in range(4):
        train = folds != fold
        test = ~train
        xtrain = features[train].reshape(-1,features.shape[2]).astype(np.float64)
        xtest = features[test].reshape(-1,features.shape[2]).astype(np.float64)
        scaler = StandardScaler()
        xtrain = scaler.fit_transform(xtrain)
        xtest = scaler.transform(xtest)
        if not (np.isfinite(xtrain).all() and np.isfinite(xtest).all()):
            raise RuntimeError('Nonfinite float64 standardised features')
        ytrain = labels[train].reshape(-1)
        readout = Ridge(alpha=alpha,fit_intercept=True).fit(xtrain,ytrain)
        values = readout.predict(xtest)
        if not np.isfinite(values).all():
            raise RuntimeError('Nonfinite float64 readout prediction')
        preds[test] = (values>=0.5).astype(np.int8).reshape(-1,5)
    return preds


def read_v1(src:Path, p:Protocol, jobs:list):
    manifest_path=src/'PROTOCOL_FULL.json'
    result_path=src/'figure6_full_results.csv'
    if not manifest_path.is_file() or not result_path.is_file():
        raise FileNotFoundError('Source must contain PROTOCOL_FULL.json and figure6_full_results.csv')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['version']!=V1_VERSION:
        raise RuntimeError('Source is not the original frozen Figure6 v1 protocol')
    if int(manifest['n_jobs'])!=len(jobs):
        raise RuntimeError(f"Grid mismatch: source expects {manifest['n_jobs']} jobs, requested {len(jobs)}")
    module_dir=Path(__file__).resolve().parent
    for name,expected in manifest['source_files_sha256'].items():
        path=module_dir/name
        if not path.exists() or sha256(path)!=expected:
            raise RuntimeError(f'Original source changed: {name}. Extract patch into unchanged original package.')
    if manifest['protocol']['alpha_ridge']!=p.alpha_ridge:
        raise RuntimeError('Original Ridge alpha mismatch')
    old={}
    job_keys={(cfg.config_id, f'{h}/{round(w*100)}',s) for cfg,h,w,s in jobs}
    with result_path.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=FIELDNAMES:
            raise RuntimeError('Original CSV header mismatch')
        for row in reader:
            k=row_key(row)
            if k not in job_keys:raise RuntimeError(f'Unexpected row in source: {k}')
            if k in old:raise RuntimeError(f'Duplicate v1 source job {k}')
            if not (src/row['raw_file']).is_file():
                raise FileNotFoundError(f'Missing committed v1 raw file: {row["raw_file"]}')
            old[k]=row
    return manifest,old,result_path,manifest_path


def validate_original_raw(a, row, folds, bits, seed, challenge, cfg):
    if not np.array_equal(a['true_bits'],bits):
        raise ValueError('v1 raw file bit labels differ from frozen task')
    if not np.array_equal(a['folds'],folds):
        raise ValueError('v1 raw file held-out fold assignments differ')
    if not np.array_equal(a['predictions'].shape, bits.shape):
        raise ValueError('v1 prediction shape mismatch')
    if not np.array_equal(a['immediate_predictions'].shape, bits.shape):
        raise ValueError('v1 immediate prediction shape mismatch')
    if int(np.sum(a['predictions']==bits))!=int(row['correct_bits']):
        raise ValueError('v1 correct bit counts inconsistent with raw predictions')
    if int(np.sum(a['immediate_predictions']==bits))!=int(row['immediate_correct_bits']):
        raise ValueError('v1 immediate bit counts inconsistent with raw predictions')
    if int(a['seed'])!=int(seed) or str(a['configuration'])!=cfg.config_id:
        raise ValueError('v1 raw seed/config mismatch')
    if row['challenge']!=challenge:
        raise ValueError('v1 raw challenge mismatch')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True, help='Unmodified frozen Figure 6 v1 data folder')
    ap.add_argument('--out',type=Path,required=True,help='NEW output folder; source is never modified')
    ap.add_argument('--seeds',type=int,default=10)
    ap.add_argument('--max-evals',type=int,default=None,help='Match only a limited original engineering subset')
    ap.add_argument('--resume',action='store_true',help='Continue an interrupted v2 run')
    args=ap.parse_args()
    src=args.source.resolve();out=args.out.resolve()
    if src==out:ap.error('--source and --out MUST differ; never overwrite v1')
    if not (1<=args.seeds<=10):ap.error('--seeds must be 1..10')
    if args.max_evals is not None and args.max_evals<1:ap.error('--max-evals must be positive')
    jobs=make_jobs(args.seeds)
    if args.max_evals is not None:jobs=jobs[:args.max_evals]
    p=Protocol(memory_seeds=DEFAULT_SEEDS[:args.seeds])
    v1manifest,v1rows,v1csv,v1protocol=read_v1(src,p,jobs)
    if out.exists() and any(out.iterdir()) and not args.resume:
        ap.error(f'New output is not empty: {out}; choose a new folder or use --resume')
    out.mkdir(parents=True,exist_ok=True)
    raw_dir=out/'raw';raw_dir.mkdir(exist_ok=True)
    v2manifest={
        'version':VERSION,'type':'RECOVERED_FULL_GRID' if len(jobs)==3840 else 'RECOVERED_ENGINEERING_SUBSET',
        'source_v1_csv_sha256':sha256(v1csv),'source_v1_protocol_sha256':sha256(v1protocol),
        'source_v1_row_count':len(v1rows),'source_v1_version':v1manifest['version'],
        'source_v1_file_sha256':v1manifest['source_files_sha256'],
        'recovery_script_sha256':sha256(Path(__file__).resolve()),
        'n_jobs':len(jobs),'projection_seeds':list(DEFAULT_SEEDS[:args.seeds]),
        'protocol':asdict(p),'software':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},
        'change': 'Readout StandardScaler and Ridge use float64 arrays. Original float32 CA feature arrays and CA dynamics are unchanged. Every v1 row is rescored from saved features with the same new readout; no v1 results are mixed.',
        'methods_limitation': 'Float64 scaler avoids float32 underflow; it does not imply the historical W_d score was recovered.',
    }
    v2manifest=json.loads(json.dumps(v2manifest))
    manifest_file=out/'PROTOCOL_FP64.json'
    if manifest_file.exists():
        prior=json.loads(manifest_file.read_text(encoding='utf-8'))
        if prior!=v2manifest:
            raise RuntimeError('FP64 protocol/source checksum mismatch; refusing mixed resume')
    else:
        manifest_file.write_text(json.dumps(v2manifest,indent=2)+'\n',encoding='utf-8')

    csvfile=out/'figure6_fp64_results.csv'
    completed={}
    if csvfile.exists():
        with csvfile.open(newline='',encoding='utf-8') as fh:
            reader=csv.DictReader(fh)
            if tuple(reader.fieldnames or ())!=V2_FIELDNAMES:
                raise RuntimeError('FP64 output CSV header mismatch')
            for r in reader:
                k=row_key(r)
                if k in completed:raise RuntimeError(f'Duplicate FP64 record {k}')
                if not (out/r['raw_file']).is_file():
                    raise FileNotFoundError(f'Missing committed FP64 file {r["raw_file"]}')
                completed[k]=r

    folds=standard_folds(p)
    cached={h:make_schedule(h) for h in (20,60)}
    rescored=0;new_sims=0;changed=0
    with csvfile.open('a',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=V2_FIELDNAMES)
        if fh.tell()==0:
            writer.writeheader();fh.flush();os.fsync(fh.fileno())
        for cfg,h,w,seed in jobs:
            challenge=f'{h}/{round(w*100)}'
            key=(cfg.config_id,challenge,seed)
            if key in completed:continue
            tokens,bits,out_start=cached[h]
            sites=fixed_sites(p,seed,w)
            orig=v1rows.get(key)
            if orig is not None:
                with np.load(src/orig['raw_file'],allow_pickle=False) as a:
                    validate_original_raw(a,orig,folds,bits,seed,challenge,cfg)
                    delayed=a['delayed'];immediate=a['immediate']
                    legacy_pred=a['predictions'];legacy_immediate=a['immediate_predictions']
                    if not np.array_equal(a['sites'],sites):raise ValueError('v1 site mask mismatch')
                    if not np.array_equal(a['tokens'],tokens):raise ValueError('v1 token schedule mismatch')
                origin='rescored_from_v1_raw';rescored+=1
            else:
                delayed,immediate=simulate(cfg,p,tokens,sites,out_start)
                legacy_pred=None;legacy_immediate=None
                origin='new_simulation';new_sims+=1
            pred=predict_folds_fp64(delayed,bits,folds,p.alpha_ridge)
            immediate_pred=predict_folds_fp64(immediate,bits,folds,p.alpha_ridge)
            correct=int(np.sum(pred==bits));correct_immediate=int(np.sum(immediate_pred==bits))
            flips='' if legacy_pred is None else int(np.sum(pred!=legacy_pred))
            if legacy_pred is not None and flips>0:changed+=1
            i_flips='' if legacy_immediate is None else int(np.sum(immediate_pred!=legacy_immediate))
            rawname=f'{cfg.config_id}_h{h}_w{round(w*100)}_seed{seed}.npz'
            rawfile=raw_dir/rawname
            array_kwargs=dict(delayed=delayed,immediate=immediate,true_bits=bits,
                predictions=pred,immediate_predictions=immediate_pred,folds=folds,sites=sites,
                tokens=tokens,seed=np.array(seed),horizon=np.array(h),
                write_fraction=np.array(w),configuration=np.array(cfg.config_id))
            if orig is not None:
                array_kwargs['v1_predictions']=legacy_pred
                array_kwargs['v1_immediate_predictions']=legacy_immediate
            atomic_npz(rawfile,**array_kwargs)
            row={**asdict(cfg),'challenge':challenge,'horizon':h,'write_fraction':w,
                'distractors':h-1,'tokens_per_episode':len(tokens),'projection_seed':seed,
                'mask_site_count':len(sites),'delayed_accuracy':correct/bits.size,
                'immediate_accuracy':correct_immediate/bits.size,'correct_bits':correct,
                'total_bits':int(bits.size),'immediate_correct_bits':correct_immediate,
                'raw_file':f'raw/{rawname}',
                'record_origin':origin,
                'v1_correct_bits':'' if orig is None else orig['correct_bits'],
                'v1_immediate_correct_bits':'' if orig is None else orig['immediate_correct_bits'],
                'v1_prediction_bit_flips':flips,
                'v1_immediate_prediction_bit_flips':i_flips}
            writer.writerow(row);fh.flush();os.fsync(fh.fileno())
            completed[key]=row
            if len(completed)==1 or len(completed)%100==0 or len(completed)==len(jobs):
                print(f'FP64 COMMITTED {len(completed)}/{len(jobs)} | {origin} | {cfg.family} {challenge} {cfg.geo_id} tuning={cfg.tuning:g} seed={seed} accuracy={correct/bits.size:.4f}',flush=True)
    if len(completed)!=len(jobs):
        raise RuntimeError(f'Incomplete output: {len(completed)}/{len(jobs)}')
    origins={'rescored_from_v1_raw':0,'new_simulation':0}
    changes=0;bit_flips=0
    for row in completed.values():
        origins[row['record_origin']]+=1
        if row['v1_prediction_bit_flips'] not in ('',None):
            flips=int(row['v1_prediction_bit_flips'])
            changes+=int(flips>0);bit_flips+=flips
    receipt={'status':'PASS_COMPLETE_FP64','version':VERSION,'n_rows':len(completed),
         'origin_counts':origins,'rows_with_changed_delayed_predictions':changes,
         'changed_delayed_prediction_bits':bit_flips,
         'source_v1_csv_sha256':sha256(v1csv),'fp64_csv_sha256':sha256(csvfile),
         'note':'Stored per-bit values are rechecked by verify_fp64.py --deep.'}
    (out/'PASS_FP64.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(completed)} FP64 rows; reused feature arrays for {origins["rescored_from_v1_raw"]}, simulated {origins["new_simulation"]} missing jobs; {changes} historical rows changed at least one delayed bit.',flush=True)

if __name__=='__main__':main()
