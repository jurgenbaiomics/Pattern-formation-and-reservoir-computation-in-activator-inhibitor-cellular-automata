"""Run: python -m unittest NUMERIC_RECOVERY_01/test_numeric_readout.py -v"""
import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from five_probe_xbit import readout_shared,readout_by_position,token_schedule,injection_site_prefix,response_features
from source.fresh_xmem import Protocol,Config,standard_folds
from wide_design import seed_id

class NumericalRescueTests(unittest.TestCase):
    def test_reproduce_ca_float32_subnormal_and_rescue(self):
        p=Protocol(side=24,input_bit_count=5,reservoir_updates_per_token=2,
          pooled_block=3,alpha_ridge=10,fold_seed=90311,cv_folds=4)
        toks,bits=token_schedule(59)
        sites=injection_site_prefix(24,.30,seed_id('tune',620001),15113)
        conf=Config('Ra4_Ri3_Q3','step',.60,'WIDE',4,3,.20,.60)
        delayed,immediate,_=response_features(conf,p,sites,toks)
        self.assertTrue(np.isfinite(delayed).all())
        self.assertTrue(np.any((np.abs(delayed)>0)&(np.abs(delayed)<np.finfo(np.float32).tiny)))
        folds=standard_folds(p)
        shared=readout_shared(delayed,bits,folds,10)
        position=readout_by_position(delayed,bits,folds,10)
        for pred in (shared,position):
            self.assertEqual(pred.shape,(32,5))
            self.assertTrue(np.isin(pred,[0,1]).all())
    def test_regular_data_keeps_original_behavior(self):
        rng=np.random.default_rng(1234)
        x=rng.normal(size=(32,5,64)).astype(np.float32)
        bits=rng.integers(0,2,(32,5),dtype=np.int8)
        folds=np.repeat(np.arange(4),8)
        # Original operations are unchanged for ordinary well-scaled features.
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        expected=np.empty_like(bits)
        for fold in range(4):
            tr=folds!=fold;te=~tr
            model=Ridge(alpha=10.0);scaler=StandardScaler()
            model.fit(scaler.fit_transform(x[tr].reshape(-1,64)),bits[tr].reshape(-1))
            expected[te]=(model.predict(scaler.transform(x[te].reshape(-1,64)))>=.5).astype(np.int8).reshape(-1,5)
        np.testing.assert_array_equal(expected,readout_shared(x,bits,folds,10))

if __name__=='__main__':unittest.main()
