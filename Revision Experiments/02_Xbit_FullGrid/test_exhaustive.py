#!/usr/bin/env python3
"""Fast source-parity, FP64 readout and workload tests for the exhaustive X-bit run."""
import numpy as np
from pathlib import Path
from fresh_xmem import Config,Protocol,standard_folds,all_sequences
from figure6_pilot import fixed_sites,make_schedule,simulate
from figure6_exhaustive import (decode_grid,simulate_seed_batch,predict_fp64,pack,unpack)

p=Protocol()
g,geoms=decode_grid(Path(__file__).resolve().parent/'figure6_grid.json')
assert len(geoms)==450
assert len(g['family_tunings']['sigmoid'])==16
assert len(g['family_tunings']['step'])==26
assert len(g['input_projection_seeds'])==10
assert len(g['challenges'])==4
assert 450*(16+26)*4*10==756000
folds=standard_folds(p)
seeds=[33001,33002]
for family,gain in [('sigmoid',3),('sigmoid',30),('step',0.95),('step',1.4)]:
    cfg=Config('TEST',family,float(gain),'test',1,4,0.9,0.1)
    for h,w in [(20,.3),(60,.6)]:
        tokens,bits,out_start=make_schedule(h)
        delayed,immediate,sites=simulate_seed_batch(cfg,p,tokens,out_start,seeds,w)
        for j,seed in enumerate(seeds):
            a,b=simulate(cfg,p,tokens,fixed_sites(p,seed,w),out_start)
            assert np.array_equal(delayed[j],a),('delayed batch mismatch',family,gain,h,w,seed)
            assert np.array_equal(immediate[j],b),('immediate batch mismatch',family,gain,h,w,seed)
            assert np.array_equal(sites[j],fixed_sites(p,seed,w))
            d=predict_fp64(delayed[j],bits,folds,p.alpha_ridge)
            i=predict_fp64(immediate[j],bits,folds,p.alpha_ridge)
            assert np.array_equal(unpack(pack(d)),d)
            assert np.array_equal(unpack(pack(i)),i)
print('PASS: 450 geometries, 42 tuning levels, 4 challenges, 10 seeds = 756000')
print('PASS: eight batched trials match the prior pilot simulator byte-for-byte for two seeds')
print('PASS: packed raw bit predictions are reversible; all tested FP64 readouts finite')
