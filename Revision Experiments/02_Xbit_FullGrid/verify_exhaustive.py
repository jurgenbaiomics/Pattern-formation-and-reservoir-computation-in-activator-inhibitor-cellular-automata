#!/usr/bin/env python3
"""Verify exhaustive Figure 6 checkpoint integrity and replay selected trials."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import sqlite3
import numpy as np
from fresh_xmem import Config, Protocol, standard_folds
from figure6_pilot import fixed_sites, make_schedule, simulate
from figure6_exhaustive import (VERSION,DATABASE,MANIFEST,BASE,
    decode_grid, sha256_file, tuning_key, unpack, predict_fp64, row_key)


def verify(out:Path, deep_sample:int=0, grid_path:Path|None=None):
    m=json.loads((out/MANIFEST).read_text(encoding='utf-8'))
    if m['version']!=VERSION:raise RuntimeError('Wrong protocol version')
    for fname,sha in m['source_sha256'].items():
        if sha256_file(BASE/fname)!=sha:
            raise RuntimeError(f'Frozen source changed after run started: {fname}')
    grid_path=grid_path.resolve() if grid_path is not None else BASE/'figure6_grid.json'
    if sha256_file(grid_path)!=m['grid_sha256']:
        raise RuntimeError('Frozen grid differs')
    g,geoms=decode_grid(grid_path)
    if g!=m['full_grid']:
        raise RuntimeError('Grid mismatch')
    conn=sqlite3.connect(f'file:{out/DATABASE}?mode=ro',uri=True)
    db_ok=conn.execute('PRAGMA integrity_check').fetchone()[0]
    if db_ok!='ok':raise RuntimeError(f'SQLite integrity failure: {db_ok}')
    p=Protocol(memory_seeds=tuple(g['input_projection_seeds']))
    seeds=set(g['input_projection_seeds'])
    allowed={fam:{tuning_key(v) for v in val} for fam,val in g['family_tunings'].items()}
    geo=set(geoms)
    cache={h:make_schedule(h) for h in (20,60)}
    total=0;imported=0;new=0;invalid=0
    sample=[];rnd=random.Random(61193)
    q=('SELECT family,tuning_key,Ra,Ri,Wa_tenths,Wi_tenths,horizon,write_percentage,'
       'projection_seed,delayed_correct,immediate_correct,total_bits,'
       'delayed_prediction_bits,immediate_prediction_bits,origin,source_config FROM evaluations')
    try:
        for r in conn.execute(q):
            (fam,t,ra,ri,wa,wi,h,w,s,nc,ni,den,predblob,imblob,origin,config)=r
            total+=1
            if ((ra,ri,wa,wi) not in geo or t not in allowed.get(fam,set())
                or (h,w) not in {(20,30),(20,60),(60,30),(60,60)}
                or s not in seeds or den!=160):
                invalid+=1
                continue
            bits=cache[h][1]
            pred=unpack(predblob)
            immediate=unpack(imblob)
            if int(np.sum(pred==bits))!=nc or int(np.sum(immediate==bits))!=ni:
                invalid+=1
            if origin=='imported_verified_fp64':imported+=1
            elif origin=='new_simulation_fp64':new+=1
            else:invalid+=1
            if deep_sample:
                if len(sample)<deep_sample:sample.append(r)
                else:
                    j=rnd.randrange(total)
                    if j<deep_sample:sample[j]=r
        if invalid:raise RuntimeError(f'Invalid records: {invalid}/{total}')
        expected=m['row_count']
        status='PASS_COMPLETE' if total==expected else 'PASS_PARTIAL'
        print(f'{status}: {total:,}/{expected:,}; imported={imported:,} new={new:,} SQLite={db_ok}')
        if total>expected:raise RuntimeError('More rows than frozen design')
        folds=standard_folds(p)
        for j,r in enumerate(sample,1):
            (fam,t,ra,ri,wa,wi,h,w,s,nc,ni,den,predblob,imblob,origin,source_conf)=r
            cfg=Config(f'deep_{j}',fam,float(t),'verify',ra,ri,wa/10,wi/10)
            tokens,bits,out_start=cache[h]
            delayed,immediate=simulate(cfg,p,tokens,fixed_sites(p,s,w/100),out_start)
            pred=predict_fp64(delayed,bits,folds,p.alpha_ridge)
            probe=predict_fp64(immediate,bits,folds,p.alpha_ridge)
            if not (np.array_equal(pred,unpack(predblob))
                    and np.array_equal(probe,unpack(imblob))):
                raise RuntimeError(f'DEEP REPLAY FAILED for {row_key(fam,t,ra,ri,wa,wi,h,w,s)}')
            if j%10==0 or j==len(sample):
                print(f'  Deep replay {j}/{len(sample)} PASS',flush=True)
        if (out/'PASS_EXHAUSTIVE.json').exists():
            receipt=json.loads((out/'PASS_EXHAUSTIVE.json').read_text())
            if receipt.get('rows')!=total:raise RuntimeError('Completion count receipt mismatch')
            if sha256_file(out/DATABASE)!=receipt['db_sha256']:
                raise RuntimeError('Completion DB checksum mismatch')
        if status=='PASS_COMPLETE' and not (out/'PASS_EXHAUSTIVE.json').exists():
            raise RuntimeError('Missing PASS_EXHAUSTIVE completion receipt')
        print(f'VERIFIED: {total:,} prediction records and {len(sample)} independent source replays')
    finally:conn.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--deep-sample',type=int,default=24)
    ap.add_argument('--grid',type=Path,default=None)
    args=ap.parse_args()
    verify(args.out.resolve(),args.deep_sample,args.grid)
