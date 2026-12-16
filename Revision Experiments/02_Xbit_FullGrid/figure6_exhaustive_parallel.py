#!/usr/bin/env python3
"""Parallel Figure 6 exhaustive runner with unchanged CA/readout mathematics.

Install this file next to the ORIGINAL unmodified figure6_exhaustive.py,
fresh_xmem.py, figure6_pilot.py, and figure6_grid.json. Worker processes
compute independent groups; only the parent process writes checkpoints.

Source manifest is intentionally created by the frozen original helper and
records hashes of the original numerical routines. The companion runner
provenance hashes this file. Test exact per-bit parity before production.
"""
from __future__ import annotations

# Limit each parallel process's BLAS threads before NumPy/scikit-learn load.
# See test_parallel_equivalence.py: must preserve exact held-out predictions.
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import figure6_exhaustive as frozen
from fresh_xmem import Config, Protocol, standard_folds
from figure6_pilot import make_schedule

VERSION = 'FIGURE6-EXHAUSTIVE-PARALLEL-WRAPPER-v1'
CTX = {}


def init_worker(protocol: Protocol):
    CTX['protocol'] = protocol
    CTX['folds'] = standard_folds(protocol)
    CTX['schedules'] = {h: make_schedule(h) for h in (20, 60)}


def work_chunk(chunk):
    """Return frozen-format SQLite rows. No SQLite operations in workers."""
    p = CTX['protocol']
    folds = CTX['folds']
    cache = CTX['schedules']
    rows = []
    for group, missing in chunk:
        fam, tuning, ra, ri, wa, wi, horizon, pct = group
        cfg = Config(
            f'{fam}_ra{ra}ri{ri}_wa{wa}wi{wi}_t{frozen.tuning_key(tuning)}',
            fam, tuning, f'ra{ra}ri{ri}_wa{wa}wi{wi}', ra, ri, wa/10, wi/10
        )
        tokens, bits, out_start = cache[horizon]
        delayed, immediate, _ = frozen.simulate_seed_batch(cfg, p, tokens, out_start, missing, pct/100)
        for j, seed in enumerate(missing):
            pred = frozen.predict_fp64(delayed[j], bits, folds, p.alpha_ridge)
            probe = frozen.predict_fp64(immediate[j], bits, folds, p.alpha_ridge)
            key = frozen.row_key(fam, tuning, ra, ri, wa, wi, horizon, pct, seed)
            rows.append(key + (int(np.sum(pred == bits)), int(np.sum(probe == bits)),
                               frozen.TOTAL_BITS, frozen.pack(pred), frozen.pack(probe),
                               'new_simulation_fp64', None))
    return rows, len(chunk)


def batched_jobs(jobs, chunk_size):
    for start in range(0, len(jobs), chunk_size):
        yield jobs[start:start+chunk_size]


def run_parallel(db, protocol, grid, geoms, limit, workers, chunk_size, progress_every):
    seeds = list(grid['input_projection_seeds'])
    all_groups = sum(len(x) for x in grid['family_tunings'].values()) * len(geoms) * 4
    total_groups = min(limit, all_groups) if limit is not None else all_groups
    target = total_groups * len(seeds)
    done_before = int(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0])
    if done_before > target:
        raise RuntimeError(f'Unexpected rows in database: {done_before}>{target}')
    jobs = []
    for i, group in enumerate(frozen.job_groups(grid, geoms)):
        if i >= total_groups:
            break
        recorded = frozen.done_seeds(db, group)
        missing = [s for s in seeds if s not in recorded]
        if missing:
            jobs.append((group, missing))
    print(f'Existing rows: {done_before:,}; groups needing work: {len(jobs):,}; '
          f'workers={workers}; group chunk={chunk_size}', flush=True)
    if not jobs:
        return done_before, 0

    chunks = iter(batched_jobs(jobs, chunk_size))
    completed = 0
    new = 0
    next_report = progress_every
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(protocol,)) as pool:
        pending = {}
        for _ in range(2 * workers):
            try:
                chunk = next(chunks)
            except StopIteration:
                break
            pending[pool.submit(work_chunk, chunk)] = len(chunk)

        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                pending.pop(future)
                rows, group_count = future.result()
                if rows:
                    db.executemany(frozen.INSERT, rows)
                    db.commit()  # all-or-nothing for each completed chunk
                new += len(rows)
                completed += group_count
                if completed >= next_report or new == len(jobs)*10 or not pending:
                    elapsed = max(time.monotonic()-started, 0.001)
                    print(f'COMMITTED {done_before + new:,}/{target:,} | '
                          f'new={new:,} | {elapsed:.1f}s | '
                          f'{new/elapsed:.1f} trials/s', flush=True)
                    next_report = completed + progress_every
                try:
                    chunk = next(chunks)
                    pending[pool.submit(work_chunk, chunk)] = len(chunk)
                except StopIteration:
                    pass
    count = int(db.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0])
    return count, new


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('FIGURE6_EXHAUSTIVE_DATA'))
    ap.add_argument('--grid', type=Path, default=frozen.BASE/'figure6_grid.json')
    ap.add_argument('--reuse-fp64', type=Path, default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--max-groups', type=int, default=None,
                    help='Engineering smoke tests only; not for publication')
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument('--chunk-groups', type=int, default=12)
    ap.add_argument('--progress-every', type=int, default=240)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.workers < 1 or args.chunk_groups < 1 or args.progress_every < 1:
        ap.error('workers, chunk-groups and progress-every must be >=1')
    if args.max_groups is not None and args.max_groups < 1:
        ap.error('max-groups must be >=1')

    grid_path = args.grid.resolve()
    g, geoms = frozen.decode_grid(grid_path)
    groups = len(geoms) * 4 * sum(len(v) for v in g['family_tunings'].values())
    target_groups = min(groups, args.max_groups) if args.max_groups is not None else groups
    print(f'FULL GRID: {groups:,} groups, {groups * 10:,} trials; '
          f'this execution: {target_groups:,} groups, {target_groups * 10:,} trials', flush=True)
    if args.dry_run:
        return

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        ap.error(f'Output exists and is not empty: {out}; use --resume or new folder')
    source = args.reuse_fp64.resolve() if args.reuse_fp64 is not None else None
    p = Protocol(memory_seeds=tuple(g['input_projection_seeds']))
    source_meta = frozen.source_metadata(source, p) if source is not None else None
    manifest = frozen.make_manifest(g, grid_path, target_groups,
                                    source=source_meta, limit=args.max_groups)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out/frozen.MANIFEST
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old != manifest:
            raise RuntimeError('Frozen manifest mismatch. Do not mix data or code versions.')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')

    self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    provenance = out/'PARALLEL_RUN_PROVENANCE.json'
    if provenance.exists():
        prior = json.loads(provenance.read_text(encoding='utf-8'))
        if prior.get('parallel_script_sha256') != self_sha:
            raise RuntimeError('Parallel wrapper script has changed since previous run')
    else:
        provenance.write_text(json.dumps({'version': VERSION,
            'parallel_script_sha256': self_sha,
            'scientific_source_sha256': manifest['source_sha256'],
            'note':'Same numerical routines as frozen source; only independent groups scheduled in separate processes',
            'workers_initial':args.workers,'chunk_groups_initial':args.chunk_groups},indent=2)+'\n')

    db = frozen.open_db(out/frozen.DATABASE)
    try:
        if source is not None:
            n = frozen.import_fp64(db, source, g, geoms, p, args.max_groups)
            print(f'Imported {n:,} previously verified FP64 rows', flush=True)
        expected = target_groups * len(g['input_projection_seeds'])
        count, new = run_parallel(db, p, g, geoms, args.max_groups,
                                  args.workers, args.chunk_groups,
                                  args.progress_every)
        if count != expected:
            raise RuntimeError(f'Incomplete: {count}/{expected}')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    finally:
        db.close()

    receipt = {'status':'PASS_COMPLETE', 'version':frozen.VERSION, 'rows':expected,
        'grid_sha256': frozen.sha256_file(grid_path),
        'db_sha256': frozen.sha256_file(out/frozen.DATABASE),
        'origin_note':'Per-bit predictions saved compactly; frozen CA, masks, and FP64 readout'}
    (out/'PASS_EXHAUSTIVE.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(f'PASS: {expected:,} cases; SQLite {out/frozen.DATABASE}', flush=True)


if __name__ == '__main__':
    main()
