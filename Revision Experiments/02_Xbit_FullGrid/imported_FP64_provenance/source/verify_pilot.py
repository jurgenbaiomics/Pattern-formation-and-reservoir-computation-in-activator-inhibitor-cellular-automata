#!/usr/bin/env python3
"""Check the stored Figure 6 engineering pilot, without rerunning the cellular automaton."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from figure6_pilot import predict_folds, PILOT_SEED, PILOT_SETTINGS, CHALLENGES, make_schedule, fixed_sites
from fresh_xmem import Protocol, standard_folds


def verify(out: Path) -> None:
    receipt = json.loads((out / 'PROTOCOL_PILOT.json').read_text())
    assert receipt['label'] == 'FIGURE6-PILOT-v1-NOT-FOR-PUBLICATION'
    with (out / 'pilot_results.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    p = Protocol(memory_seeds=(PILOT_SEED,))
    expected = {(cfg.family, h, int(fr * 100)) for cfg in PILOT_SETTINGS for h, fr in CHALLENGES}
    actual = set()
    for r in rows:
        fam, h, pct = r['family'], int(r['horizon']), round(float(r['write_fraction']) * 100)
        actual.add((fam, h, pct))
        fn = out / 'raw' / f'{fam}_G03_{h}_{pct}.npz'
        with np.load(fn, allow_pickle=False) as raw:
            b, pred, ipred = raw['true_bits'], raw['predictions'], raw['immediate_predictions']
            delay, imm = raw['delayed'], raw['immediate']
            folds, sites, tokens = raw['folds'], raw['sites'], raw['tokens']
            assert np.array_equal(folds, standard_folds(p))
            assert np.array_equal(sites, fixed_sites(p, PILOT_SEED, pct / 100))
            assert np.array_equal(tokens, make_schedule(h)[0])
            assert b.shape == pred.shape == ipred.shape == (32, 5)
            assert delay.shape == imm.shape == (32, 5, 64)
            assert np.isfinite(delay).all() and np.isfinite(imm).all()
            assert len(np.unique(sites)) == len(sites)
            assert np.array_equal(pred, predict_folds(delay, b, folds, p.alpha_ridge))
            assert np.array_equal(ipred, predict_folds(imm, b, folds, p.alpha_ridge))
            assert int(np.sum(pred == b)) == int(r['correct_bits'])
            assert abs(np.mean(pred == b) - float(r['delayed_accuracy'])) < 1e-12
            assert abs(np.mean(ipred == b) - float(r['immediate_accuracy'])) < 1e-12
            assert abs(np.mean(raw['null_predictions'] == b) - 0.5) < 1e-12
            assert abs(np.mean(raw['shuffled_predictions'] == raw['shuffled_bits']) -
                       float(r['shuffled_labels_accuracy'])) < 1e-12
    assert actual == expected
    print('PASS: 8 complete records; stored features, projections, 4-fold readouts and scores verified')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('PILOT_DATA'))
    verify(ap.parse_args().out)
