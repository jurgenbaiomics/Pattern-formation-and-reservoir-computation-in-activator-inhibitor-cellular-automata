#!/usr/bin/env python3
"""Independent-initialisation variability for the original two UCL Turing CA models.

Uses the original compression-ratio -> global normalisation -> 100-bin occupied
histogram (DPC) and distinct state count (DNOS) methods. Data are read from
plan_seeded_both.py's manifest, not the original manuscript folders.

One DPC/DNOS value is calculated per tuning value *seed-ensemble*: each of the
same fixed selected CA configurations is rerun independently. SD is across
seed-ensembles (not across distinct CA configurations).

Outputs are explicitly a supplementary subset study, not the full 1600/2000
configuration estimators used in the original manuscript plots.
"""
import argparse
import csv
import hashlib
import gzip
import io
import json
import lzma
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

CODECS = (('gzip', gzip), ('lzma', lzma), ('zlib', zlib))
DIGITISE_EDGES = np.arange(100, dtype=float) / 100.0
HISTOGRAM_EDGES = np.arange(100)
STATES_PRECISION = 5
FIGURE_IDS = {'sigmoid': 'S1', 'log': 'S2'}
MODEL_NAMES = {'sigmoid': 'Sigmoid Turing CA', 'log': 'Logistic activation CA'}


def normalized(values, low, high):
    values = np.asarray(values, dtype=float)
    if high <= low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def image_bytes(original_state, width):
    # Faithful to calculation notebook: matplotlib.image.imsave -> PIL RGB -> tobytes
    stream = io.BytesIO()
    plt.imsave(stream, original_state.reshape((width, width)), format='png')
    stream.seek(0)
    with Image.open(stream) as img:
        return img.convert('RGB').tobytes()


def field_key(row):
    config = (int(row['ra']), int(row['ri']), float(row['wa']), float(row['wi']))
    return (float(row['lambda_value']), int(row['replicate']), config)


def read_plan(root, mode):
    path = root / 'replication_manifest.csv'
    if not path.exists():
        raise FileNotFoundError('No replication_manifest.csv at '+str(path))
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['mode'] == mode]
    if not rows:
        raise ValueError(f'No {mode} records in {path}')
    settings = {(int(r['grid']), int(r['steps']), float(r['probability']),
                 r['source_sha256']) for r in rows}
    if len(settings) != 1:
        raise ValueError(f'{mode}: mixed source/grid/steps/probability within dataset')
    grid, steps, prob, code_hash = settings.pop()
    if steps != 60:
        raise ValueError(f'{mode}: found {steps} iterations, expected exactly 60')
    source_file = Path(__file__).resolve().parent / ('CASigmoidTuringPStatesCore.cpp' if mode == 'sigmoid' else 'CALogTuringPStatesCore.cpp')
    actual_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
    if code_hash != actual_hash:
        raise ValueError(f'{mode}: C++ source hash differs from simulation manifest; refusing to analyse')
    files = {}
    seeds = defaultdict(set)
    for r in rows:
        k = field_key(r)
        if k in files:
            raise ValueError(f'{mode}: duplicate tuple {k}')
        p = root / r['output']
        if not p.is_file():
            raise FileNotFoundError('Simulation output missing: '+str(p))
        files[k] = p
        seeds[(k[1], k[2])].add(int(r['seed']))
    lambdas = sorted({k[0] for k in files})
    repetitions = sorted({k[1] for k in files})
    configs = sorted({k[2] for k in files})
    if len(lambdas) < 2 or len(repetitions) < 3:
        raise ValueError(f'{mode}: need >=2 lambda values and >=3 seeds')
    if any(r['status'] not in ('completed','existing') for r in rows):
        raise ValueError(f'{mode}: simulations still incomplete according to manifest')
    if len(files) != len(lambdas) * len(repetitions) * len(configs):
        raise ValueError(f'{mode}: unequal or incomplete configuration/seed/lambda design')
    if any(len(values) != 1 for values in seeds.values()):
        raise ValueError(f'{mode}: configuration+replicate seed must match across lambdas')
    # Every configuration receives a different initial condition in each repeat.
    for config in configs:
        a = [next(iter(seeds[(rep, config)])) for rep in repetitions]
        if len(a) != len(set(a)):
            raise ValueError(f'{mode}: repeated initialisation seed for configuration {config}')
    return files, lambdas, repetitions, configs, grid, steps, prob, code_hash


def extract_metrics(root, mode):
    files, lambdas, repetitions, configs, grid, steps, prob, code_hash = read_plan(root, mode)
    shape = (len(lambdas), len(repetitions), len(configs))
    dn = np.empty(shape, dtype=float)
    ratios = np.empty(shape + (3,), dtype=float)
    for i, lam in enumerate(lambdas):
        for j, rep in enumerate(repetitions):
            for k, conf in enumerate(configs):
                path = files[(lam, rep, conf)]
                # C++ outputs whitespace-separated floating-point grid states.
                raw = np.fromstring(path.read_text(encoding='utf-8'), sep=' ', dtype=float)
                if raw.size != grid * grid or not np.isfinite(raw).all():
                    raise ValueError(f'Bad state array: {path} (size {raw.size})')
                # Original notebook GetStateDist(..., 5), preserving legacy text precision.
                dn[i, j, k] = np.unique(np.around((10**STATES_PRECISION) * raw,
                                                  STATES_PRECISION)).size
                img = image_bytes(raw, grid)
                for idx, (_, codec) in enumerate(CODECS):
                    ratios[i, j, k, idx] = len(codec.compress(img)) / len(img)
        print(f'  {mode}: completed measurement at theta={lam:g} ({len(repetitions) * len(configs)} files)', flush=True)

    dpc_occupied = np.empty((len(lambdas), len(repetitions), 3), dtype=float)
    codec_bounds = {}
    for idx, (codec_name, _) in enumerate(CODECS):
        # Same min-max normalisation as original across the entire sampled study,
        # shared between ALL seed ensembles, instead of normalising each seed.
        x = ratios[..., idx]
        low, high = float(np.min(x)), float(np.max(x))
        codec_bounds[codec_name] = {'min': low, 'max': high}
        digits = np.digitize(normalized(x, low, high), DIGITISE_EDGES, right=False)
        for i in range(len(lambdas)):
            for j in range(len(repetitions)):
                hist, _ = np.histogram(digits[i, j], bins=HISTOGRAM_EDGES)
                dpc_occupied[i, j, idx] = np.count_nonzero(hist)

    dn_raw = dn.mean(axis=2)  # one aggregate DNOS per seed-ensemble
    dpc_raw = dpc_occupied.mean(axis=2)  # average occupied-bin count over codecs

    # Notebook Figure 2: separately min-max normalise each codec's occupied-bin
    # curve, average the three, min-max normalise the DNOS mean state curve.
    # Freeze each anchor using the across-seed mean at each lambda, so every
    # seeded ensemble uses the SAME axis transformation.
    dpc_normal = np.empty_like(dpc_occupied)
    for idx in range(3):
        codec_means = dpc_occupied[:, :, idx].mean(axis=1)
        dpc_normal[:, :, idx] = normalized(dpc_occupied[:, :, idx],
                                           codec_means.min(), codec_means.max())
    dpc_norm = dpc_normal.mean(axis=2)
    dn_means = dn_raw.mean(axis=1)
    dn_norm = normalized(dn_raw, dn_means.min(), dn_means.max())

    return {
        'mode': mode, 'lambda': np.array(lambdas), 'reps': repetitions,
        'configs': configs, 'grid': grid, 'steps': steps, 'prob': prob,
        'source_hash': code_hash, 'codec_bounds': codec_bounds,
        'dpc_bins_by_codec': dpc_occupied,
        'dpc_raw': dpc_raw, 'dnos_raw': dn_raw,
        'dpc_norm': dpc_norm, 'dnos_norm': dn_norm
    }


def chart(m, output, normalized_values=True):
    mode = m['mode']
    fig_id = FIGURE_IDS[mode]
    model_name = MODEL_NAMES[mode]
    x = m['lambda']
    if normalized_values:
        dpc, dnos = m['dpc_norm'], m['dnos_norm']
        suffix = 'dpc_dnos_seed_sd'
        left_label = 'DPC (selected-subset normalisation)'
        right_label = 'DNOS (selected-subset normalisation)'
    else:
        dpc, dnos = m['dpc_raw'], m['dnos_raw']
        suffix = 'raw_metrics_seed_sd'
        left_label = 'DPC (occupied bins, mean over 3 compressors)'
        right_label = 'DNOS (mean distinct state count)'
    dpc_mean, dpc_sd = dpc.mean(axis=1), dpc.std(axis=1, ddof=1)
    dn_mean, dn_sd = dnos.mean(axis=1), dnos.std(axis=1, ddof=1)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax_r = ax.twinx()
    ax.set_facecolor('white')
    ax.grid(True, color='0.82', linewidth=0.8, linestyle='--')
    left = ax.errorbar(x, dpc_mean, yerr=dpc_sd, fmt='o-',
                       color='forestgreen', markersize=6, linewidth=2,
                       capsize=5, elinewidth=1.2, label='DPC (mean +/- SD)')
    right = ax_r.errorbar(x, dn_mean, yerr=dn_sd, fmt='s-',
                          color='royalblue', markersize=5.5, linewidth=2,
                          capsize=5, elinewidth=1.2, label='DNOS (mean +/- SD)')
    ax.set_xlabel(r'Tuning parameter $\Theta$ (original C++ scale)', fontsize=12)
    ax.set_ylabel(left_label, color='forestgreen', fontsize=11)
    ax_r.set_ylabel(right_label, color='royalblue', fontsize=11)
    ax.tick_params(axis='y', labelcolor='forestgreen')
    ax_r.tick_params(axis='y', labelcolor='royalblue')
    ax.set_xticks(x)
    ax.tick_params(axis='x', labelrotation=30)
    fig.suptitle(f'Supplementary Figure {fig_id}: {model_name} (60 iterations)', fontsize=14, y=0.985)
    fig.legend([left, right], ['DPC', 'DNOS'], loc='upper center',
               bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    fname = f'fig{fig_id}_{mode}_{suffix}.png'
    fig.savefig(output / fname, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fname


def save_outputs(m, output):
    mode = m['mode']
    fig_id = FIGURE_IDS[mode]
    summary = output / f'fig{fig_id}_{mode}_summary.csv'
    reps = output / f'fig{fig_id}_{mode}_replicates.csv'
    with summary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['theta_cpp','configurations','independent_seed_ensembles',
                         'DPC_normalised_mean','DPC_normalised_sample_SD',
                         'DNOS_normalised_mean','DNOS_normalised_sample_SD',
                         'DPC_raw_bins_mean','DPC_raw_bins_sample_SD',
                         'DNOS_raw_states_mean','DNOS_raw_states_sample_SD',
                         'gzip_bins_mean','lzma_bins_mean','zlib_bins_mean'])
        for i, theta in enumerate(m['lambda']):
            dpc, dn = m['dpc_norm'][i], m['dnos_norm'][i]
            raw_dpc, raw_dn = m['dpc_raw'][i], m['dnos_raw'][i]
            writer.writerow([theta, len(m['configs']),len(m['reps']),
                             dpc.mean(), dpc.std(ddof=1), dn.mean(), dn.std(ddof=1),
                             raw_dpc.mean(), raw_dpc.std(ddof=1),
                             raw_dn.mean(), raw_dn.std(ddof=1),
                             *m['dpc_bins_by_codec'][i].mean(axis=0)])
    with reps.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['theta_cpp','replicate','DPC_normalised','DNOS_normalised',
                         'DPC_raw_bins','DNOS_raw_states',
                         'gzip_occupied_bins','lzma_occupied_bins','zlib_occupied_bins'])
        for i, theta in enumerate(m['lambda']):
            for j, rep in enumerate(m['reps']):
                writer.writerow([theta,rep,m['dpc_norm'][i,j],m['dnos_norm'][i,j],
                                 m['dpc_raw'][i,j],m['dnos_raw'][i,j],
                                 *m['dpc_bins_by_codec'][i,j]])
    # Raw-metric plot first: its units and error bars are easiest to interpret.
    files = [chart(m, output, False), chart(m, output, True)]
    metadata = {key: m[key] for key in ('mode','grid','steps','prob','source_hash','codec_bounds')}
    metadata.update({'lambda_values':m['lambda'].tolist(),
                     'configurations':len(m['configs']),
                     'seed_ensembles':len(m['reps']),
                     'metric_details': 'Original notebook: PNG to RGB to gzip/lzma/zlib; 100-bin occupied-bin count; state precision 5',
                     'sd_definition': 'sample SD across seeded fixed-configuration ensembles, ddof=1',
                     'interpretation_limit': 'Selected subset is not original full-configuration curve.',
                     'fresh_data_only': True,
                     'original_cpp_sha256_verified': True,
                     'step_count_enforced_60': True})
    (output / f'fig{fig_id}_{mode}_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'  {mode}: saved figures {files} and metric tables to {output}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--mode',choices=('both','sigmoid','log'),default='both')
    p.add_argument('--out-dir',type=Path,default=None)
    args = p.parse_args()
    root = args.run_dir.resolve()
    if not root.is_dir():
        p.error('Run directory does not exist: '+str(root))
    output = args.out_dir.resolve() if args.out_dir else root / 'supplementary_figures'
    output.mkdir(parents=True,exist_ok=True)
    modes = ('sigmoid','log') if args.mode == 'both' else (args.mode,)
    for mode in modes:
        print('Analysing:',mode,flush=True)
        metrics = extract_metrics(root,mode)
        save_outputs(metrics,output)
    print('Complete. Both figures show sample SD across independently seeded ensembles.',flush=True)


if __name__ == '__main__':
    main()
