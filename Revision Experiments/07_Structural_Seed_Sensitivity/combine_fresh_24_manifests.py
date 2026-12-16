#!/usr/bin/env python3
"""Combine completed 5+5 and additional 3+11 fresh CA runs without copying states.

The output manifest contains relative paths pointing to original state files.
No original files or manifests are modified. All DPC histograms must be
recomputed by analyze_fresh_60.py on the combined 8+16-point manifest.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

EXPECT = {
    'sigmoid': (0.2, 0.7, 1.25, 1.5, 1.75, 2.5, 3.0, 4.0),
    'log': (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.35, 1.5, 1.62,
            1.7, 1.75, 1.8, 1.85, 1.9),
}
EXPECTED_FILES = {'sigmoid': 2048, 'log': 4096}
EXPECTED_CONFIGS = 64
EXPECTED_REPS = 4
ALLOWED_STATUS = {'completed', 'existing'}
REQUIRED_FIELDS = ('mode', 'grid', 'steps', 'probability', 'lambda_index',
                   'lambda_value', 'ra', 'ri', 'wa', 'wi', 'replicate', 'seed',
                   'source_sha256', 'output', 'status')


def identity(row):
    return (row['mode'], int(row['lambda_index']), float(row['lambda_value']),
            int(row['ra']), int(row['ri']), float(row['wa']), float(row['wi']),
            int(row['replicate']))


def config_key(row):
    return (int(row['ra']), int(row['ri']), float(row['wa']), float(row['wi']))


def inspect_source(name, folder):
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing original C++ source: {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_rows(root, expected_modes, out):
    file = root / 'replication_manifest.csv'
    if not file.is_file():
        raise FileNotFoundError(f'Missing simulation manifest: {file}')
    with file.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or any(k not in reader.fieldnames for k in REQUIRED_FIELDS):
            raise ValueError(f'Malformed simulation manifest: {file}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'Empty simulation manifest: {file}')
    observed = set(r['mode'] for r in rows)
    if observed != set(expected_modes):
        raise ValueError(f'{file}: expected only {expected_modes}, found {sorted(observed)}')
    for r in rows:
        if r['status'] not in ALLOWED_STATUS:
            raise ValueError(f'Incomplete/unexecuted job in {file}: {r["status"]}')
        if int(r['steps']) != 60 or int(r['grid']) != 80 or float(r['probability']) != 0.5:
            raise ValueError(f'Unexpected grid, step count, or probability in {file}')
        original = (root / r['output']).resolve()
        if not original.is_file() or original.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty state output: {original}')
        # Allow relocation of the whole set of sibling folders.
        r['output'] = os.path.relpath(str(original), str(out))
        r['status'] = 'existing'
    return rows


def validate(rows, sources):
    counts = Counter(r['mode'] for r in rows)
    if dict(counts) != EXPECTED_FILES:
        raise ValueError(f'Unexpected per-model file counts: {dict(counts)}')
    identities = [identity(r) for r in rows]
    if len(set(identities)) != len(rows):
        raise ValueError('Duplicate simulation identities across manifests')
    per_model = defaultdict(list)
    for r in rows:
        per_model[r['mode']].append(r)
        if r['source_sha256'] != sources[r['mode']]:
            raise ValueError(f'Source SHA-256 mismatch for {r["mode"]}')
    audit = {}
    for mode, items in per_model.items():
        tunings = sorted(set(float(r['lambda_value']) for r in items))
        expected = sorted(EXPECT[mode])
        if len(tunings) != len(expected) or any(abs(a-b) > 1e-7 for a,b in zip(tunings, expected)):
            raise ValueError(f'{mode}: wrong lambda grid: {tunings}')
        reps = sorted(set(int(r['replicate']) for r in items))
        if reps != list(range(EXPECTED_REPS)):
            raise ValueError(f'{mode}: expected replicates 0,1,2,3; found {reps}')
        configs = set(config_key(r) for r in items)
        if len(configs) != EXPECTED_CONFIGS:
            raise ValueError(f'{mode}: expected 64 configurations; found {len(configs)}')
        seed_by_config_rep = defaultdict(set)
        for r in items:
            seed_by_config_rep[config_key(r), int(r['replicate'])].add(int(r['seed']))
        for config in configs:
            vals = []
            for rep in reps:
                seeds = seed_by_config_rep[config, rep]
                if len(seeds) != 1:
                    raise ValueError(f'{mode}: changed seed across lambda at {config}, replicate {rep}')
                vals.append(next(iter(seeds)))
            if len(set(vals)) != len(reps):
                raise ValueError(f'{mode}: duplicate seeds across replicates for {config}')
        for lam in tunings:
            sub = [r for r in items if abs(float(r['lambda_value'])-lam) < 1e-7]
            combos = {(config_key(r), int(r['replicate'])) for r in sub}
            if len(combos) != EXPECTED_CONFIGS * EXPECTED_REPS:
                raise ValueError(f'{mode}: incomplete parameter set for lambda {lam}')
            if {config_key(r) for r in sub} != configs:
                raise ValueError(f'{mode}: configurations changed with lambda {lam}')
        audit[mode] = {'lambda_values': tunings,
                       'configurations': len(configs),
                       'independent_seed_ensembles': len(reps),
                       'simulations': len(items),
                       'source_sha256': sources[mode]}
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True, help='previous completed 5+5-point run')
    p.add_argument('--sigmoid-extra', type=Path, required=True, help='3 additional sigmoid values')
    p.add_argument('--log-extra', type=Path, required=True, help='11 additional logistic values')
    p.add_argument('--out-dir', type=Path, required=True, help='new combined analysis folder')
    args = p.parse_args()
    base, sig, log, out = [x.resolve() for x in (args.base, args.sigmoid_extra,
                                                 args.log_extra, args.out_dir)]
    roots = [base, sig, log]
    if len(set(roots + [out])) != 4:
        p.error('All three input folders and output folder must be distinct')
    for root in roots:
        if not root.is_dir():
            p.error(f'Missing input folder: {root}')
    # Original source files are in the same directory as this script, as for analyzer.
    script_dir = Path(__file__).resolve().parent
    sources = {
        'sigmoid': inspect_source('CASigmoidTuringPStatesCore.cpp', script_dir),
        'log': inspect_source('CALogTuringPStatesCore.cpp', script_dir),
    }
    rows = (source_rows(base, ('sigmoid', 'log'), out) +
            source_rows(sig, ('sigmoid',), out) +
            source_rows(log, ('log',), out))
    audit = validate(rows, sources)
    rows.sort(key=lambda r:(r['mode'], float(r['lambda_value']),
                            int(r['replicate']), int(r['ra']), int(r['ri']),
                            float(r['wa']),float(r['wi'])))
    # Refuse to change an existing consolidation manifest.
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'replication_manifest.csv'
    fields = list(REQUIRED_FIELDS)
    tmp = out / 'replication_manifest.tmp'
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    if manifest.exists():
        if manifest.read_bytes() != tmp.read_bytes():
            tmp.unlink()
            raise RuntimeError(f'{manifest} already exists and differs; refusing to overwrite')
        tmp.unlink()
    else:
        tmp.replace(manifest)
    audit['total_simulations'] = len(rows)
    audit['iterations'] = 60
    audit['grid'] = 80
    audit['occupancy_probability'] = 0.5
    audit['input_manifests'] = [str(x/'replication_manifest.csv') for x in roots]
    audit['metric_recomputation'] = 'Recompute global codec bounds, histogram bins and DPC from raw states across ALL 24 lambda points; do not concatenate previously computed DPC values.'
    (out / 'merge_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('PASS: validated combined 24-point 60-iteration experiment')
    for mode in ('sigmoid', 'log'):
        a = audit[mode]
        print(f'{mode}: {len(a["lambda_values"])} tunings x {a["configurations"]} configurations x {a["independent_seed_ensembles"]} seeds = {a["simulations"]} runs')
    print(f'Total: {len(rows)} run records; no state files copied or modified')
    print(f'Combined manifest: {manifest}')
    print(f'Next: python analyze_fresh_60.py --run-dir "{out}"')

if __name__ == '__main__':
    main()
