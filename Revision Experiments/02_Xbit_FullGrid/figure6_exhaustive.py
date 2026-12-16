#!/usr/bin/env python3
"""Exhaustive historical-domain Figure 6 X-bit scan (corrected FP64 readout).

Default spatial grid: every documented Ra<Ri and Wa>Wi combination (450 per
family). Tuning point lists are EXPLICIT RECONSTRUCTIONS, not a claim that the
unrecovered historical launcher used precisely those increments. This is a new
held-out, bitwise-accuracy experiment; historical Wd is not reproduced.

Storage: SQLite transactional checkpoints and packed per-bit predictions.
Dependencies: numpy, scipy, scikit-learn (see requirements.txt).
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fresh_xmem import Config, Protocol, update, inject_overwrite, standard_folds
from figure6_pilot import make_schedule, fixed_sites, CHALLENGES

VERSION = 'FIGURE6-EXHAUSTIVE-20261115-FP64-v1'
DATABASE = 'figure6_exhaustive.sqlite3'
MANIFEST = 'PROTOCOL_EXHAUSTIVE.json'
TOTAL_BITS = 160
BASE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()


def tuning_key(x) -> str:
    return format(Decimal(str(x)).normalize(), 'f')


def decode_grid(path: Path):
    g = json.loads(path.read_text(encoding='utf-8'))
    sp = g['spatial_parameters']
    if not (sp['require_Ra_less_than_Ri'] and sp['require_Wa_greater_than_Wi']):
        raise ValueError('The documented Figure 6 grid requires Ra<Ri and Wa>Wi')
    for family, values in g['family_tunings'].items():
        if family not in ('sigmoid','step') or not values or len(set(map(tuning_key, values))) != len(values):
            raise ValueError('Unknown family, empty list or duplicate tuning')
        if not all(np.isfinite(float(v)) for v in values): raise ValueError('Nonfinite tuning')
    if set(g['family_tunings']) != {'sigmoid','step'}:
        raise ValueError('Expected both CA families')
    if len(set(g['input_projection_seeds'])) != len(g['input_projection_seeds']):
        raise ValueError('Duplicate projection seeds')
    if len(g['input_projection_seeds']) != 10:raise ValueError('Expected ten frozen projection seeds')
    challenges={(int(d['horizon']),int(d['write_percentage'])) for d in g['challenges']}
    if challenges != {(20,30),(20,60),(60,30),(60,60)}:
        raise ValueError('Unexpected historical challenge list')
    geometries=[(ra,ri,wa,wi)
        for ra in sp['Ra'] for ri in sp['Ri'] if int(ra)<int(ri)
        for wa in sp['weights_tenths'] for wi in sp['weights_tenths'] if int(wa)>int(wi)]
    if len(geometries) != len(set(geometries)):
        raise ValueError('Duplicate geometries')
    if any(int(x)!=x for geom in geometries for x in geom):raise ValueError('Invalid geometry integers')
    return g,geometries


def job_groups(g, geometries):
    for family, values in g['family_tunings'].items():
        for tuning in values:
            for ra,ri,wa,wi in geometries:
                for c in g['challenges']:
                    yield family,float(tuning),int(ra),int(ri),int(wa),int(wi),int(c['horizon']),int(c['write_percentage'])


def row_key(family,t,ra,ri,wa,wi,h,w,seed):
    return (family,tuning_key(t),int(ra),int(ri),int(wa),int(wi),int(h),int(w),int(seed))


def predict_fp64(features: np.ndarray, labels: np.ndarray, folds: np.ndarray, alpha: float):
    """Identical numerical procedure to validated figure6_continue_fp64.py."""
    preds=np.empty_like(labels,dtype=np.int8)
    for fold in range(4):
        train=folds!=fold
        test=~train
        xtrain=np.asarray(features[train].reshape(-1,features.shape[2]),dtype=np.float64)
        xtest=np.asarray(features[test].reshape(-1,features.shape[2]),dtype=np.float64)
        scaler=StandardScaler()
        xtrain=scaler.fit_transform(xtrain)
        xtest=scaler.transform(xtest)
        if not (np.isfinite(xtrain).all() and np.isfinite(xtest).all()):
            raise RuntimeError('Non-finite features after FP64 scaling')
        ytrain=labels[train].reshape(-1)
        readout=Ridge(alpha=alpha,fit_intercept=True).fit(xtrain,ytrain)
        values=readout.predict(xtest)
        if not np.isfinite(values).all():raise RuntimeError('Non-finite Ridge predictions')
        preds[test]=(values>=0.5).astype(np.int8).reshape(-1,5)
    return preds


def simulate_seed_batch(cfg: Config, p: Protocol, tokens: np.ndarray, out_start: int,
                        seeds: list[int], write_fraction: float):
    """Vectorize across independent masks; preserve 32-episode blocks per seed.

    Input, local balance, per-token update count, and pooled features match the
    verified pilot's simulate() operation exactly. Each seed is decoded alone.
    """
    b=len(seeds)
    if b<1:raise ValueError('Need at least one seed')
    n_ep=tokens.shape[1]
    sites=np.stack([fixed_sites(p,int(s),write_fraction) for s in seeds])
    masks=np.repeat(sites,n_ep,axis=0)
    x=np.zeros((b*n_ep,p.side,p.side),dtype=np.float64)
    pool_side=p.side//p.pooled_block
    width=pool_side*pool_side
    delayed=np.empty((b,n_ep,5,width),dtype=np.float32)
    immediate=np.empty_like(delayed)
    for t in range(tokens.shape[0]):
        tok=np.tile(tokens[t],(b,1))
        inject_overwrite(x,tok,masks)
        for _ in range(p.reservoir_updates_per_token):
            x=update(x,cfg)
        if t<5 or t>=out_start:
            k=p.pooled_block
            feat=x.reshape(b*n_ep,pool_side,k,pool_side,k).mean(axis=(2,4))
            feat=feat.reshape(b,n_ep,width)
            if t<5:immediate[:,:,t,:]=feat
            else:delayed[:,:,t-out_start,:]=feat
    if not (np.isfinite(delayed).all() and np.isfinite(immediate).all()):
        raise RuntimeError('Non-finite CA features')
    return delayed,immediate,sites


def open_db(path:Path):
    db=sqlite3.connect(str(path),timeout=120)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS evaluations (
       family TEXT NOT NULL, tuning_key TEXT NOT NULL, Ra INTEGER NOT NULL,
       Ri INTEGER NOT NULL, Wa_tenths INTEGER NOT NULL, Wi_tenths INTEGER NOT NULL,
       horizon INTEGER NOT NULL, write_percentage INTEGER NOT NULL,
       projection_seed INTEGER NOT NULL,
       delayed_correct INTEGER NOT NULL, immediate_correct INTEGER NOT NULL,
       total_bits INTEGER NOT NULL,
       delayed_prediction_bits BLOB NOT NULL,
       immediate_prediction_bits BLOB NOT NULL,
       origin TEXT NOT NULL, source_config TEXT,
       PRIMARY KEY (family,tuning_key,Ra,Ri,Wa_tenths,Wi_tenths,horizon,write_percentage,projection_seed)
    ) WITHOUT ROWID;
    ''')
    return db


def pack(pred):
    arr=np.asarray(pred,dtype=np.uint8).reshape(-1)
    if arr.size != TOTAL_BITS or not np.isin(arr,(0,1)).all():
        raise ValueError('Invalid binary prediction shape')
    return np.packbits(arr,bitorder='big').tobytes()


def unpack(blob):
    if len(blob)!=TOTAL_BITS//8:raise ValueError('Invalid prediction blob length')
    return np.unpackbits(np.frombuffer(blob,dtype=np.uint8),bitorder='big',count=TOTAL_BITS).reshape(32,5)


INSERT='''INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)'''


def done_seeds(db,group):
    fam,t,ra,ri,wa,wi,h,w=group
    rows=db.execute('''SELECT projection_seed FROM evaluations WHERE
         family=? AND tuning_key=? AND Ra=? AND Ri=? AND Wa_tenths=? AND Wi_tenths=?
         AND horizon=? AND write_percentage=?''',(fam,tuning_key(t),ra,ri,wa,wi,h,w))
    return {int(r[0]) for r in rows}


def make_manifest(g,grid_file,groups,source=None,limit=None):
    p=Protocol(memory_seeds=tuple(g['input_projection_seeds']))
    files=['fresh_xmem.py','figure6_pilot.py','figure6_exhaustive.py']
    main={'version':VERSION,'group_count':groups,'row_count':groups*10,
          'scope':'ENGINEERING_SUBSET' if limit is not None else 'FULL_DECLARED_GRID',
          'max_groups':limit,'full_grid':g,'core_protocol':asdict(p),
          'source_sha256':{name:sha256_file(BASE/name) for name in files},
          'grid_sha256':sha256_file(grid_file),'source_fp64':source,
          'interpretation':'Corrected five-bit held-out accuracy, NOT archival Wd; tuning lists declared but not verified as original launch ticks',
          'raw_data_policy':'Store per-bit predictions in SQLite; regenerate CA features using deterministic masks, frozen code and protocol',
          'software':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform()}}
    return json.loads(json.dumps(main))


def source_metadata(src:Path, p:Protocol):
    if not src.is_dir():raise FileNotFoundError(f'FP64 source directory not found: {src}')
    csv_path=src/'figure6_fp64_results.csv'
    manifest_path=src/'PROTOCOL_FP64.json'
    pass_path=src/'PASS_FP64.json'
    for q in (csv_path,manifest_path):
        if not q.exists():raise FileNotFoundError(f'Missing source file: {q}')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('version')!='FIGURE6-FULL-20261115-FP64-RECOVERY-v2':
        raise RuntimeError('Source must be previously verified FP64 corrected Figure 6 output')
    for name in ('fresh_xmem.py','figure6_pilot.py'):
        original_sha=manifest.get('source_v1_file_sha256',{}).get(name)
        if original_sha!=sha256_file(BASE/name):
            raise RuntimeError(f'Original CA/pilot source differs from FP64 recovery: {name}')
    pp=manifest['protocol']
    for name in ('side','reservoir_updates_per_token','pooled_block','alpha_ridge',
                 'input_mask_seed','fold_seed','cv_folds','input_bit_count'):
        if pp[name]!=getattr(p,name):raise RuntimeError(f'FP64 protocol mismatch: {name}')
    if list(pp['memory_seeds'])!=list(p.memory_seeds):
        raise RuntimeError('FP64 frozen seed list differs')
    csvsha=sha256_file(csv_path)
    if not pass_path.exists():
        raise RuntimeError('FP64 source needs its PASS_FP64.json verification receipt')
    receipt=json.loads(pass_path.read_text(encoding='utf-8'))
    if receipt.get('status')!='PASS_COMPLETE_FP64' or receipt.get('fp64_csv_sha256')!=csvsha:
        raise RuntimeError('Original FP64 source CSV checksum/status does not match PASS receipt')
    return {'path':str(src),'csv_sha256':csvsha,
            'protocol_sha256':sha256_file(manifest_path),'source_rows':manifest['n_jobs']}


def import_fp64(db,src:Path,g,geometries,p:Protocol,limit=None):
    """Only exact matching parameter/mask/task/readout records; verify raw NPZ."""
    allowed_groups=None if limit is None else set(
        list(job_groups(g,geometries))[:limit])
    allowed_geom=set(geometries)
    allowed_tuning={fam:{tuning_key(t) for t in vals} for fam,vals in g['family_tunings'].items()}
    allowed_seeds=set(g['input_projection_seeds'])
    fold=standard_folds(p)
    cache={h:make_schedule(h) for h in (20,60)}
    imported=0
    with (src/'figure6_fp64_results.csv').open(newline='',encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            fam=r['family'];t=tuning_key(r['tuning'])
            ra=int(r['Ra']);ri=int(r['Ri'])
            wa=int(round(float(r['Wa'])*10));wi=int(round(float(r['Wi'])*10))
            h=int(r['horizon']);w=int(round(float(r['write_fraction'])*100))
            seed=int(r['projection_seed'])
            if (ra,ri,wa,wi) not in allowed_geom or t not in allowed_tuning.get(fam,set()):continue
            if (h,w) not in {(20,30),(20,60),(60,30),(60,60)} or seed not in allowed_seeds:continue
            if allowed_groups is not None and (fam,float(t),ra,ri,wa,wi,h,w) not in allowed_groups:continue
            key=row_key(fam,t,ra,ri,wa,wi,h,w,seed)
            if db.execute('''SELECT 1 FROM evaluations WHERE family=? AND tuning_key=? AND Ra=? AND Ri=? AND
               Wa_tenths=? AND Wi_tenths=? AND horizon=? AND write_percentage=? AND projection_seed=?''',key).fetchone():continue
            raw=src/r['raw_file']
            if not raw.is_file():raise FileNotFoundError(f'Missing source raw NPZ {raw}')
            tokens,bits,_=cache[h]
            mask=fixed_sites(p,seed,w/100)
            with np.load(raw,allow_pickle=False) as a:
                pred=a['predictions'];probe=a['immediate_predictions']
                if not (np.array_equal(a['true_bits'],bits) and np.array_equal(a['folds'],fold)
                    and np.array_equal(a['tokens'],tokens) and np.array_equal(a['sites'],mask)):
                    raise RuntimeError(f'FP64 raw labels/folds/tokens/mask mismatch: {raw}')
                if int(a['seed'])!=seed or int(a['horizon'])!=h or abs(float(a['write_fraction'])-w/100)>1e-8:
                    raise RuntimeError('FP64 raw trial metadata mismatch')
                if str(a['configuration'])!=r['config_id']:
                    raise RuntimeError('FP64 raw configuration mismatch')
            nc=int(np.sum(pred==bits));ni=int(np.sum(probe==bits))
            if nc!=int(r['correct_bits']) or ni!=int(r['immediate_correct_bits']) or int(r['total_bits'])!=TOTAL_BITS:
                raise RuntimeError('FP64 raw prediction counts do not match CSV')
            db.execute(INSERT,key+(nc,ni,TOTAL_BITS,pack(pred),pack(probe),'imported_verified_fp64',r['config_id']))
            imported+=1
            if imported%100==0:db.commit()
    db.commit()
    return imported


def run_groups(db,p,g,geometries,limit,progress_every=250):
    folds=standard_folds(p)
    cache={h:make_schedule(h) for h in (20,60)}
    seeds=list(g['input_projection_seeds'])
    total_groups=(sum(len(x) for x in g['family_tunings'].values())*len(geometries)*4)
    if limit is not None: total_groups=min(total_groups,limit)
    done=int(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0])
    new=0;ng=0
    for ig,group in enumerate(job_groups(g,geometries)):
        if ig>=total_groups:break
        fam,t,ra,ri,wa,wi,h,w=group
        seen=done_seeds(db,group)
        missing=[s for s in seeds if s not in seen]
        if not missing:continue
        cfg=Config(f'{fam}_ra{ra}ri{ri}_wa{wa}wi{wi}_t{tuning_key(t)}',fam,t,
                  f'ra{ra}ri{ri}_wa{wa}wi{wi}',ra,ri,wa/10,wi/10)
        tokens,bits,out_start=cache[h]
        delayed,immediate,_=simulate_seed_batch(cfg,p,tokens,out_start,missing,w/100)
        rows=[]
        for j,seed in enumerate(missing):
            pred=predict_fp64(delayed[j],bits,folds,p.alpha_ridge)
            probe=predict_fp64(immediate[j],bits,folds,p.alpha_ridge)
            nc=int(np.sum(pred==bits)); ni=int(np.sum(probe==bits))
            key=row_key(fam,t,ra,ri,wa,wi,h,w,seed)
            rows.append(key+(nc,ni,TOTAL_BITS,pack(pred),pack(probe),'new_simulation_fp64',None))
        db.executemany(INSERT,rows)
        db.commit()  # durable after each at-most-ten-seed group
        new+=len(rows);done+=len(rows);ng+=1
        if ng==1 or ng%progress_every==0 or done==total_groups*len(seeds):
            print(f'COMMITTED {done:,}/{total_groups*len(seeds):,} | '
                  f'{fam} tuning={t:g} Ra={ra} Ri={ri} Wa={wa/10:.1f} Wi={wi/10:.1f} '
                  f'challenge={h}/{w} new={new:,}',flush=True)
    return int(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0]),new


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('FIGURE6_EXHAUSTIVE_DATA'))
    ap.add_argument('--grid',type=Path,default=BASE/'figure6_grid.json')
    ap.add_argument('--reuse-fp64',type=Path,default=None,help='Previously verified FIGURE6_FULL_DATA_FP64 folder (raw NPZ needed)')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--max-groups',type=int,default=None,help='Engineering test only; cannot publish this subset')
    ap.add_argument('--dry-run',action='store_true',help='Show complete frozen grid and exit without writing data')
    args=ap.parse_args()
    g,geoms=decode_grid(args.grid.resolve())
    groups=len(geoms)*4*sum(len(v) for v in g['family_tunings'].values())
    target_groups=min(groups,args.max_groups) if args.max_groups is not None else groups
    if args.max_groups is not None and args.max_groups<1:ap.error('--max-groups must be positive')
    print(f"FULL GEOMETRIES: {len(geoms)}; sigmoid tunings: {len(g['family_tunings']['sigmoid'])}; "
          f"step tunings: {len(g['family_tunings']['step'])}; all groups: {groups:,}; "
          f"all trials: {groups*10:,}; this execution: {target_groups*10:,}",flush=True)
    if args.dry_run:return
    out=args.out.resolve();grid_path=args.grid.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        ap.error(f'Output exists and is not empty: {out}; use --resume or a NEW folder')
    src=args.reuse_fp64.resolve() if args.reuse_fp64 else None
    p=Protocol(memory_seeds=tuple(g['input_projection_seeds']))
    src_meta=source_metadata(src,p) if src is not None else None
    m=make_manifest(g,grid_path,target_groups,source=src_meta,limit=args.max_groups)
    out.mkdir(parents=True,exist_ok=True)
    mpath=out/MANIFEST
    if mpath.exists():
        existing=json.loads(mpath.read_text(encoding='utf-8'))
        if existing!=m:raise RuntimeError('Frozen manifest/source hash differs. Refusing mixed resume; use original files or new output folder.')
    else:mpath.write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
    db=open_db(out/DATABASE)
    try:
        if src is not None:
            n=import_fp64(db,src,g,geoms,p,args.max_groups)
            print(f'Imported {n:,} matching verified FP64 cases (skipped prior duplicates)',flush=True)
        expected=target_groups*len(g['input_projection_seeds'])
        current=int(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0])
        if current>expected:
            raise RuntimeError(f'Too many rows for target design: {current}>{expected}')
        total,new=run_groups(db,p,g,geoms,args.max_groups)
        if total!=expected:raise RuntimeError(f'Incomplete run {total}/{expected}')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:db.close()
    completion={'status':'PASS_COMPLETE','version':VERSION,'rows':expected,
                'grid_sha256':sha256_file(grid_path),'db_sha256':sha256_file(out/DATABASE),
                'origin_note':'Per-bit predictions saved compactly; deep replay uses frozen original dynamics, masks, and FP64 readout'}
    (out/'PASS_EXHAUSTIVE.json').write_text(json.dumps(completion,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: {expected:,} finished; database {out/DATABASE}',flush=True)


if __name__=='__main__':main()
