#!/usr/bin/env python3
"""FRESH, independent-seed replication at 60 iterations for BOTH original CA models.

Requires only Python 3 and g++/MinGW g++; no third-party Python packages.
The original C++ source files are included, not modified.
This creates raw final-state .txt files, NOT reconstructed DPC/DNOS metrics.
"""
import argparse
import csv
import hashlib
import itertools
import random
import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODE_FILES = {'sigmoid': 'CASigmoidTuringPStatesCore.cpp',
              'log': 'CALogTuringPStatesCore.cpp'}
WVALS = list(range(1, 11))


def extract_lambdas(cpp_path):
    s = cpp_path.read_text(encoding='utf-8')
    m = re.search(r'float\s+lbf\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;', s, re.S)
    if not m:
        raise RuntimeError('Could not find original lambda array in: ' + str(cpp_path))
    return [float(x.strip()) for x in m.group(1).split(',') if x.strip()]


def select_lambda(lambdas, requested):
    out = []
    for val in requested:
        matches = [(i, v) for i, v in enumerate(lambdas) if abs(v-val) < 1e-7]
        if len(matches) != 1:
            raise ValueError(f'Lambda {val} not uniquely present in original C++ lambda list')
        out.append(matches[0])
    if len(set(i for i, _ in out)) != len(out):
        raise ValueError('Repeated lambda values are not allowed')
    return out


def select_configs(mode, total_configs, design_seed):
    """Select exactly N fixed configurations; cover every original radius stratum.

    Sigmoid has 4*4=16 strata; logistic has 4*5=20 strata. Within
    each stratum, sample distinct (Wa, Wi) pairs from the original 10*10 grid.
    For N=64 this means 4 per sigmoid stratum, and 3 or 4 per log stratum.
    """
    ri_vals = range(2, 6) if mode == 'sigmoid' else range(1, 6)
    radius_pairs = list(itertools.product(range(1, 5), ri_vals))
    n_strata = len(radius_pairs)
    if not n_strata <= total_configs <= n_strata * 100:
        raise ValueError(f'{mode}: configurations must be in [{n_strata},{n_strata*100}]')
    rng = random.Random(design_seed + (100 if mode == 'sigmoid' else 200))
    base_count, extra_count = divmod(total_configs, n_strata)
    extra_strata = set(rng.sample(range(n_strata), extra_count))
    weights = list(itertools.product(WVALS, WVALS))
    configs = []
    for idx, (ra, ri) in enumerate(radius_pairs):
        n = base_count + (idx in extra_strata)
        chosen = sorted(rng.sample(weights, n))
        for iwa, iwi in chosen:
            configs.append((ra, ri, iwa, iwi))
    assert len(configs) == total_configs
    return configs


def unique_seed(base_seed, mode, ra, ri, iwa, iwi, replicate):
    # Seed remains identical across lambda values for the same configuration
    # and replicate, enabling paired initial-condition comparisons.
    s = f'{base_seed}|{mode}|{ra}|{ri}|{iwa}|{iwi}|{replicate}'
    return int.from_bytes(hashlib.sha256(s.encode('ascii')).digest()[:4], 'big')


def compile_runner(mode, source_dir, out_dir, compiler):
    exe = out_dir / ('ca_rep_' + mode + ('.exe' if sys.platform == 'win32' else ''))
    macro = 'CA_SIGMOID' if mode == 'sigmoid' else 'CA_LOG'
    cmd = [compiler, '-std=gnu++14', '-O2', '-D'+macro,
           '-I', str(source_dir), str(BASE / 'CAFigure2SeededRunner.cpp'), '-o', str(exe)]
    print('Compiling:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return exe


def text_valid(p, expected_cells):
    if not p.is_file():
        return False
    try:
        with p.open('r', encoding='utf-8') as f:
            return sum(len(line.split()) for line in f) == expected_cells
    except OSError:
        return False


def build_plan(args, source_dir, out_dir):
    plans = []
    modes = ['sigmoid','log'] if args.mode == 'both' else [args.mode]
    for mode in modes:
        src = source_dir / MODE_FILES[mode]
        if not src.is_file():
            raise FileNotFoundError('Expected original source beside runner: ' + str(src))
        steps = args.steps_sigmoid if mode == 'sigmoid' else args.steps_log
        if steps is None:
            raise ValueError('Specify --steps-sigmoid and/or --steps-log explicitly. '
                             'The log C++ example says 30 but its notebook directory says 60.')
        if steps != 60:
            raise ValueError('This fresh study requires exactly 60 iterations for both models.')
        requested = [float(x) for x in
                     (args.lambdas_sigmoid if mode=='sigmoid' else args.lambdas_log).split(',')]
        lambdas = select_lambda(extract_lambdas(src), requested)
        configs = select_configs(mode, args.configurations, args.design_seed)
        h = hashlib.sha256(src.read_bytes()).hexdigest()
        for ilb, lb in lambdas:
            for ra, ri, iwa, iwi in configs:
                for rep in range(args.replicates):
                    seed = unique_seed(args.seed_base, mode, ra, ri, iwa, iwi, rep)
                    # One directory per independent run; no filename collisions.
                    # Keep outputs from different probabilities, seed schemes or
                    # source versions separate; never silently reuse wrong data.
                    job_label = (f'g{args.grid}_t{steps}_p{args.prob:g}_'
                                 f'seed{args.seed_base}_src{h[:10]}')
                    output = out_dir / 'states' / mode / job_label \
                             / f'lambda_index_{ilb:03d}' / f'replicate_{rep:02d}' \
                             / f'output_{ra}_{ri}_{iwa/10:.1f}_{iwi/10:.1f}.txt'
                    plans.append(dict(mode=mode,grid=args.grid,steps=steps,
                                      probability=args.prob,lambda_index=ilb,lambda_value=lb,
                                      ra=ra,ri=ri,wa=iwa/10.0,wi=iwi/10.0,
                                      replicate=rep,seed=seed,
                                      source_sha256=h,
                                      output=str(output.relative_to(out_dir)),status='planned'))
    return plans


def main():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--source-dir', type=Path, default=BASE,
                   help='directory containing the two UNMODIFIED original .cpp files')
    p.add_argument('--out-dir', type=Path, default=BASE/'fresh_60step_runs',
                   help='new output directory; existing original data are never touched')
    p.add_argument('--mode', choices=['both','sigmoid','log'], default='both')
    p.add_argument('--grid', type=int, default=80)
    p.add_argument('--steps-sigmoid', type=int, default=60)
    p.add_argument('--steps-log', type=int, default=60)
    p.add_argument('--prob', type=float, default=0.5)
    p.add_argument('--lambdas-sigmoid', default='0.2,1.25,1.75,3.0,4.0')
    p.add_argument('--lambdas-log', default='0.1,0.5,0.9,1.62,1.9')
    p.add_argument('--configurations', type=int, default=64,
                   help='fixed, approximately evenly stratified configurations per tuning value')
    p.add_argument('--replicates', type=int, default=4)
    p.add_argument('--design-seed', type=int, default=2026112202,
                   help='seed controlling configuration subset selection')
    p.add_argument('--seed-base', type=int, default=2026112201,
                   help='seed namespace for independent initial states')
    p.add_argument('--compiler', default='g++')
    p.add_argument('--execute', action='store_true',
                   help='actually compile and simulate; otherwise write the plan only')
    args = p.parse_args()
    if args.steps_sigmoid != 60 or args.steps_log != 60:
        p.error('This clean-start package requires --steps-sigmoid 60 --steps-log 60.')
    if args.grid < 1 or args.grid > 4096 or not 0 <= args.prob <= 1 or args.replicates < 2:
        p.error('Require 1<=grid<=4096, 0<=prob<=1 and replicates>=2')
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir == source_dir:
        p.error('Choose a separate output directory; do not write among original files')
    plan = build_plan(args, source_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / 'replication_manifest.csv'
    if manifest.exists():
        with manifest.open('r', newline='', encoding='utf-8-sig') as f:
            previous = list(csv.DictReader(f))
        fingerprint_fields = ('mode','grid','steps','probability','lambda_index',
                              'lambda_value','ra','ri','wa','wi','replicate','seed',
                              'source_sha256','output')
        old_keys = [tuple(r.get(k, '') for k in fingerprint_fields) for r in previous]
        new_keys = [tuple(str(r[k]) for k in fingerprint_fields) for r in plan]
        if old_keys != new_keys:
            raise RuntimeError('Existing manifest represents a DIFFERENT experiment. '
                               'Choose a new --out-dir; nothing has been modified.')
    # Create the complete plan first. Re-run is safe: outputs with the correct
    # cell count will be skipped and recorded as existing.
    executables = {}
    if args.execute:
        for mode in sorted(set(x['mode'] for x in plan)):
            executables[mode] = compile_runner(mode, source_dir, out_dir, args.compiler)
    try:
        for idx, row in enumerate(plan):
            if not args.execute:
                continue
            output = out_dir / row['output']
            if text_valid(output, args.grid*args.grid):
                row['status'] = 'existing'
                continue
            if output.exists():
                raise RuntimeError('Existing output with wrong length, refusing overwrite: '+str(output))
            output.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(executables[row['mode']]), str(row['grid']), str(row['steps']),
                   str(row['probability']), str(row['lambda_value']), str(row['ra']),
                   str(row['ri']), str(row['wa']), str(row['wi']), str(row['seed']), str(output)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not text_valid(output, args.grid*args.grid):
                row['status'] = 'failed'
                raise RuntimeError('Failed on '+str(output)+'\n'+proc.stdout+'\n'+proc.stderr)
            row['status'] = 'completed'
            if (idx+1) % 25 == 0:
                print(f'Completed {idx+1}/{len(plan)}',flush=True)
    finally:
        with manifest.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=plan[0].keys())
            writer.writeheader(); writer.writerows(plan)
    print(f'Planned {len(plan)} runs. Manifest: {manifest}')
    print('Model counts:', {m:sum(x['mode']==m for x in plan)
                            for m in sorted(set(x['mode'] for x in plan))})
    print('Status counts:', {s:sum(x['status']==s for x in plan)
                            for s in sorted(set(x['status'] for x in plan))})
    if not args.execute:
        print('This was a DRY RUN. Add --execute to generate raw CA outputs.')
    print('NOTE: Both models use 60 iterations; original state precision and dynamics are retained.')
    print('Next: python analyze_fresh_60.py --run-dir '+str(out_dir))

if __name__ == '__main__':
    main()
