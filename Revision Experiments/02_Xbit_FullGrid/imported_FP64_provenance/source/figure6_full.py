#!/usr/bin/env python3
"""Frozen, resumable Figure 6 replacement experiment.

One row per CA configuration x historical task challenge x independent input-mask seed.
Uses unchanged XMEM-R1-03 dynamics/readout and pilot-verified task generalization.
Historical W_d scorer is NOT recovered; outcome is held-out delayed bitwise accuracy.
Run command: python figure6_full.py --out FIGURE6_FULL_DATA
Resume: python figure6_full.py --out FIGURE6_FULL_DATA --resume
Tiny engineering smoke test: python figure6_full.py --out SMOKE_DATA --seeds 1 --max-evals 2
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
from typing import Any

import numpy as np

from fresh_xmem import Protocol, configs, GEOMETRIES, TUNINGS, standard_folds, all_sequences
from figure6_pilot import make_schedule, fixed_sites, simulate, predict_folds, CHALLENGES

VERSION = 'FIGURE6-FULL-20261115-v1'
DEFAULT_SEEDS = tuple(range(33001, 33011))
FIELDNAMES = (
    'config_id','family','tuning','geo_id','Ra','Ri','Wa','Wi',
    'challenge','horizon','write_fraction','distractors','tokens_per_episode',
    'projection_seed','mask_site_count','delayed_accuracy','immediate_accuracy',
    'correct_bits','total_bits','immediate_correct_bits','raw_file'
)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic_npz(path: Path, **data: Any) -> None:
    tmp = path.with_name(path.name + '.tmp')
    try:
        with tmp.open('wb') as fh:
            np.savez_compressed(fh, **data)
        os.replace(tmp, path)
    finally:
        if tmp.exists(): tmp.unlink()


def row_key(row: dict) -> tuple[str,str,int]:
    return str(row['config_id']), str(row['challenge']), int(row['projection_seed'])


def make_jobs(nseeds: int):
    return [(cfg, h, float(w), s)
            for cfg in configs()
            for h,w in CHALLENGES
            for s in DEFAULT_SEEDS[:nseeds]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('FIGURE6_FULL_DATA'))
    ap.add_argument('--seeds',type=int,default=10,help='Number of predeclared independent projection seeds; default 10')
    ap.add_argument('--max-evals',type=int,default=None,help='Engineering smoke test only; limits job count')
    ap.add_argument('--resume',action='store_true',help='Resume matching frozen protocol; skip verified complete records')
    args=ap.parse_args()
    if not 1<=args.seeds<=len(DEFAULT_SEEDS): ap.error('--seeds must be 1..10')
    if args.max_evals is not None and args.max_evals<1: ap.error('--max-evals must be positive')
    out=args.out.resolve()
    jobs=make_jobs(args.seeds)
    if args.max_evals is not None: jobs=jobs[:args.max_evals]
    assert len(make_jobs(10)) == 3840
    is_full=args.seeds==10 and args.max_evals is None
    if out.exists() and any(out.iterdir()) and not args.resume:
        ap.error(f'Output directory is not empty: {out}; choose a new --out or use --resume')
    out.mkdir(parents=True,exist_ok=True)
    raw_dir=out/'raw'
    raw_dir.mkdir(exist_ok=True)
    module_dir=Path(__file__).resolve().parent
    p=Protocol(memory_seeds=DEFAULT_SEEDS[:args.seeds])
    manifest={
        'version':VERSION,'type':'FROZEN_FULL_GRID' if is_full else 'ENGINEERING_SUBSET_NOT_PUBLICATION',
        'source_files_sha256':{name:sha256(module_dir/name) for name in ('fresh_xmem.py','figure6_pilot.py','figure6_full.py')},
        'protocol':asdict(p),'geometries':GEOMETRIES,'tunings':TUNINGS,
        'challenges':[{'horizon':h,'write_fraction':w,'distractors':h-1,'tokens_per_episode':h+10} for h,w in CHALLENGES],
        'projection_seeds':list(DEFAULT_SEEDS[:args.seeds]),'n_jobs':len(jobs),
        'ca_families':2,'geometry_count':8,'tuning_per_family':6,
        'heldout_folds':4,'five_bit_sequences':32,'ca_updates_per_input_token':p.reservoir_updates_per_token,
        'outcome':'held-out 5-bit delayed accuracy; 0.5 chance',
        'historical_Wd_comparable':False,'input_masks':'same deterministic seed-specific mask across configurations, episodes, and tokens within each write fraction',
        'scientific_status':'Not tested for population uncertainty until complete; bootstrap resamples complete geometry profiles and input seeds',
        'software':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()},
    }
    # JSON round-trip normalizes tuple-valued protocol definitions for resume comparison.
    manifest=json.loads(json.dumps(manifest))
    manifest_file=out/'PROTOCOL_FULL.json'
    if manifest_file.exists():
        previous=json.loads(manifest_file.read_text(encoding='utf-8'))
        comparable={k:v for k,v in previous.items() if k!='software'}
        current={k:v for k,v in manifest.items() if k!='software'}
        if comparable != current: raise RuntimeError('Existing protocol or source SHA differs. Refusing to mix data. Use a NEW folder.')
    else:
        manifest_file.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')

    csvfile=out/'figure6_full_results.csv'
    completed=set()
    if csvfile.exists():
        with csvfile.open(newline='',encoding='utf-8') as fh:
            reader=csv.DictReader(fh)
            if tuple(reader.fieldnames or ())!=FIELDNAMES: raise RuntimeError('CSV header mismatch')
            for row in reader:
                k=row_key(row)
                if k in completed: raise RuntimeError(f'Duplicate completed row {k}')
                if not (out/row['raw_file']).exists(): raise RuntimeError(f'CSV row missing raw npz {row["raw_file"]}')
                completed.add(k)
    folds=standard_folds(p)
    cached={h:make_schedule(h) for h in (20,60)}
    total_jobs=len(jobs)
    n_done=0
    with csvfile.open('a',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=FIELDNAMES)
        if fh.tell()==0:
            writer.writeheader();fh.flush();os.fsync(fh.fileno())
        for i,(cfg,h,fr,seed) in enumerate(jobs,1):
            challenge=f'{h}/{round(fr*100)}'
            key=(cfg.config_id,challenge,seed)
            if key in completed: continue
            tokens,bits,out_start=cached[h]
            sites=fixed_sites(p,seed,fr)
            delayed,immediate=simulate(cfg,p,tokens,sites,out_start)
            pred=predict_folds(delayed,bits,folds,p.alpha_ridge)
            probe=predict_folds(immediate,bits,folds,p.alpha_ridge)
            ncorrect=int(np.sum(pred==bits)); nprobe=int(np.sum(probe==bits))
            rawname=f'{cfg.config_id}_h{h}_w{round(fr*100)}_seed{seed}.npz'
            rawpath=raw_dir/rawname
            # Save raw per-bit labels/predictions + full readout features for reproducibility.
            atomic_npz(rawpath,delayed=delayed,immediate=immediate,true_bits=bits,
                       predictions=pred,immediate_predictions=probe,folds=folds,sites=sites,
                       tokens=tokens,seed=np.array(seed),horizon=np.array(h),
                       write_fraction=np.array(fr),configuration=np.array(cfg.config_id))
            row={**asdict(cfg),'challenge':challenge,'horizon':h,'write_fraction':fr,
                 'distractors':h-1,'tokens_per_episode':len(tokens),
                 'projection_seed':seed,'mask_site_count':len(sites),
                 'delayed_accuracy':ncorrect/bits.size,'immediate_accuracy':nprobe/bits.size,
                 'correct_bits':ncorrect,'total_bits':int(bits.size),
                 'immediate_correct_bits':nprobe,'raw_file':f'raw/{rawname}'}
            writer.writerow(row);fh.flush();os.fsync(fh.fileno())
            completed.add(key);n_done+=1
            if n_done==1 or n_done%10==0 or len(completed)==total_jobs:
                print(f'COMMITTED {len(completed)}/{total_jobs} | {cfg.family} {challenge} {cfg.geo_id} '
                      f'tuning={cfg.tuning:g} seed={seed} delayed={ncorrect/bits.size:.4f}',flush=True)
    if len(completed)!=total_jobs: raise RuntimeError(f'Incomplete output: {len(completed)}/{total_jobs}')
    completion={'status':'PASS_COMPLETE','version':VERSION,'n_rows':len(completed),
                'mode':manifest['type'],'result_csv_sha256':sha256(csvfile),
                'note':'Completion checks file/row count. Run verify_full.py --deep for stored prediction and fold audit.'}
    (out/'PASS_FULL.json').write_text(json.dumps(completion,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {len(completed)} committed rows. Results in {csvfile}',flush=True)


if __name__=='__main__': main()
