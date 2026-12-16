#!/usr/bin/env python3
"""XMEM-R1-04: preregistered independent-seed confirmation of XMEM-R1-03.

The XMEM-R1-03 experiment engine is copied UNCHANGED into frozen_core/.
Changing only autonomous RNG, input projection RNG and memory projection seed list;
all 96 configurations, task/rules, DNOS/DPC, folds, feature extraction and tests are frozen.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from frozen_core import fresh_xmem as old

FROZEN_SHA = '55e072328ab8c501a302e357b58eaae8b3cdfcd8b4f4fbab419d73373a3d2543'
NEW_MEMORY_SEEDS = (2201, 2203, 2207, 2213, 2221, 2237, 2243, 2251, 2267, 2281)
NEW_AUTONOMOUS_SEED = 940217
NEW_MASK_SEED = 830101
ALLOWED_CHANGED_FIELDS = frozenset(('memory_seeds','autonomous_seed','input_mask_seed'))

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'reference_R1_03'


def source_sha() -> str:
    return hashlib.sha256((ROOT/'frozen_core'/'fresh_xmem.py').read_bytes()).hexdigest()


def confirmation_protocol() -> old.Protocol:
    return replace(old.Protocol(), memory_seeds=NEW_MEMORY_SEEDS,
                   autonomous_seed=NEW_AUTONOMOUS_SEED,
                   input_mask_seed=NEW_MASK_SEED)


def core_frozen_checks() -> dict:
    if source_sha() != FROZEN_SHA:
        raise RuntimeError('Frozen R1-03 computational core SHA-256 does not match accepted version')
    oldp = old.Protocol()
    newp = confirmation_protocol()
    changed = {k for k in asdict(oldp) if asdict(oldp)[k] != asdict(newp)[k]}
    if changed != ALLOWED_CHANGED_FIELDS:
        raise RuntimeError(f'Unexpected frozen-protocol changes: {changed}')
    if set(newp.memory_seeds) & set(oldp.memory_seeds):
        raise RuntimeError('Overlapping memory seeds')
    if len(newp.memory_seeds) != len(set(newp.memory_seeds)):
        raise RuntimeError('Duplicate new projection seeds')
    if (oldp.autonomous_seed == newp.autonomous_seed or
        oldp.input_mask_seed == newp.input_mask_seed):
        raise RuntimeError('Autonomous or input mask seed not independently reseeded')
    if ({oldp.input_mask_seed + v for v in oldp.memory_seeds} &
        {newp.input_mask_seed + v for v in newp.memory_seeds}):
        raise RuntimeError('Actual mask RNG seed collision with reference')
    expected = [asdict(c) for c in old.configs()]
    ref = pd.read_csv(REFERENCE/'configuration_results.csv')
    if ref.shape[0] != len(expected) or not np.array_equal(ref['config_id'].to_numpy(),
                                                           np.asarray([c['config_id'] for c in expected])):
        raise RuntimeError('Reference config IDs/order differ from frozen 96 configurations')
    for field in ('family','tuning','geo_id','Ra','Ri','Wa','Wi'):
        aa = ref[field].to_numpy()
        bb = np.asarray([c[field] for c in expected])
        if field in ('tuning','Wa','Wi'):
            if not np.allclose(aa,bb,atol=1e-12,rtol=0):
                raise RuntimeError(f'Configuration grid differs in {field}')
        elif not np.array_equal(aa,bb):
            raise RuntimeError(f'Configuration grid differs in {field}')
    return {'status':'FROZEN_CHECKS_PASS', 'original_core_sha256':source_sha(),
            'old_memory_seeds':list(oldp.memory_seeds),
            'independent_new_memory_seeds':list(newp.memory_seeds),
            'changed_protocol_fields':sorted(changed),
            'number_configs':len(expected)}


def write_design(out:Path) -> dict:
    frozen=core_frozen_checks()
    p=confirmation_protocol()
    design = {
        'release':'XMEM-R1-04/1.0',
        'status':'PRESPECIFIED BEFORE R1-04 SIMULATION',
        'purpose':'Independent seed confirmation of R1-03 configuration-matched DNOS/DPC and X-bit recall association',
        'reference':'XMEM-R1-03 exploratory experiment',
        'frozen_design':{
            'n_configs':96, 'family_levels':['sigmoid','step'],
            'n_geometries_per_family':8,'n_tunings_per_family':6,
            'same_full_parameter_grid':True, 'readout_folds_same':True,
            'same_24_pattern_calibration_ensemble_size':True,
            'same_correction_to_input_injector':True,
            'same_4bit_token_timeline_and_readout':True,
            'same_primary_metric_definitions':True,
            'same_conditional_exact_test_and_holm_correction':True,
            'original_frozen_core_sha256':source_sha(),
            'protocol_fields_changed_only':sorted(ALLOWED_CHANGED_FIELDS),
            'full_parameters':asdict(p),
        },
        'prespecified_primary_analysis':{
            'outcome':'held-out delayed bit accuracy aggregated per complete configuration',
            'metrics':['DNOS_p7','DPC_three_codec'],
            'families':['sigmoid','step'],
            'primary_statistic':'Spearman rho on configuration-level arrays de-meaned within tuning',
            'null':'exact 8! permutations of whole geometry profiles, held fixed across six tuning values',
            'multiple_comparisons':'Holm adjustment across all four primary associations',
            'replication_decision':'Assess same direction as R1-03 on four metrics and consistency of 95% cluster-bootstrap intervals; do not require re-significance of weak logistic-step signals',
            'secondary_statistic':'Within spatial geometry, 6! exact whole-tuning-profile permutations',
            'replication_samples':'10 NEW write-mask seeds and 24 NEW autonomous pattern replicates per complete configuration',
            'uncertainty':'95% geometry-cluster bootstrap from unchanged code, plus exploratory 95% hierarchical geometry+mask-seed+pattern bootstrap and per-seed stability',
            'sensitivity_prespecified':['same RGB raster and gzip/lzma/zlib individually',
                'reference-R1-03 family-wide minmax bounds',
                'new cohort family-wide minmax bounds',
                'cross-family minmax bounds',
                'per-family 1st/99th percentile clipped bounds',
                'bin counts 50, 100, and 200',
                'one-channel uint8 raster and bz2 additional compressor'],
            'sensitivity_secondary_no_multiple_test_claim':True,
        },
        'limitations':['No independent new geometry draws: the 8 geometries and 6 tuning values are repeated',
                       'Same 32 unique five-bit sequences recur; only mask and autonomous random streams are new',
                       'Autonomous final-state DNOS/DPC and input-driven memory test different trajectories',
                       'All CA and readout mechanisms use frozen R1-03 engine, not historical X-bit implementation',
                       'Fixed-pool DPC estimates are sample and normalisation dependent'],
        'frozen_checks':frozen,
    }
    out.mkdir(parents=True,exist_ok=False)
    (out/'R1_04_PREDECLARED_DESIGN.json').write_text(json.dumps(design,indent=2)+'\n',encoding='utf-8')
    return design


def main() -> None:
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--out',type=Path,default=Path('RESULTS_CONFIRM'))
    pa.add_argument('--sources',type=Path,default=ROOT/'_original')
    pa.add_argument('--check-only',action='store_true',help='Check source, grid and seeds without simulating')
    a=pa.parse_args()
    checks=core_frozen_checks()
    print(json.dumps(checks,indent=2),flush=True)
    if a.check_only: return
    a.out=a.out.resolve()
    write_design(a.out)
    old.run(confirmation_protocol(),a.out,a.sources)
    print('R1-04 INDEPENDENT-SEED SIMULATION COMPLETE; run verify04.py and analyze04.py',flush=True)

if __name__=='__main__':main()
