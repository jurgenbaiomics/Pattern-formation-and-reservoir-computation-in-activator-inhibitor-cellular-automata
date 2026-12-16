import unittest,sys,tempfile,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wide_design import (SCREEN_CONFIGS,CONFIRM_CONFIGS,SCREEN_GEOMETRIES,CONFIRM_GEOMETRIES,
   SCREEN_GRID,DENSE_GRID,CONDITIONS,plan,lock_create,lock_read,check_assets)
from wide_selection import choose
from wide_compute import compute_xbit,make_splits
from five_probe_xbit import token_schedule,check_historical_tokens
from source.r105_core import Configuration

class WideTests(unittest.TestCase):
    def test_original_source_hashes(self):self.assertEqual(len(check_assets(ROOT)),3)
    def test_screen_24(self):
        self.assertEqual(len(SCREEN_CONFIGS),24)
        self.assertEqual(len({c['id'] for c in SCREEN_CONFIGS}),24)
    def test_confirm_12_new_geometries(self):
        self.assertEqual(len(CONFIRM_CONFIGS),12)
        self.assertTrue(set(SCREEN_GEOMETRIES).isdisjoint(CONFIRM_GEOMETRIES))
        self.assertTrue({x['id'] for x in SCREEN_CONFIGS}.isdisjoint({x['id'] for x in CONFIRM_CONFIGS}))
    def test_screen_and_dense_relaxation(self):
        self.assertEqual(len(SCREEN_GRID),9);self.assertEqual(len(DENSE_GRID),33)
        self.assertEqual(DENSE_GRID[0],.2);self.assertEqual(DENSE_GRID[-1],1.8)
        self.assertIn(.8,SCREEN_GRID);self.assertIn(.95,DENSE_GRID);self.assertIn(1.05,DENSE_GRID)
    def test_ratio_scale_equivalence(self):
        self.assertEqual([c['ratio'] for c in SCREEN_CONFIGS[:3]],[2.,3.,4.])
        x=np.array([.2,.7]);a=np.array([.5,1.8])
        for c in SCREEN_CONFIGS:
            self.assertTrue(np.array_equal((c['Wa']*a-c['Wi']*x)>0,
                   ((c['Wa']*2)*a-(c['Wi']*2)*x)>0))
    def test_four_historical_conditions(self):
        self.assertEqual([q[0] for q in CONDITIONS],['20/30','20/60','60/30','60/60'])
        for d in (19,59):self.assertTrue(check_historical_tokens(ROOT,d))
    def test_seeds_and_no_test_in_screen(self):
        d=plan()
        self.assertEqual(d['mnist']['final_train']+d['mnist']['final_val'],2000)
        self.assertEqual(d['mnist']['final_test'],2000)
        self.assertEqual(d['mnist']['screen_train']+d['mnist']['screen_val'],700)
        self.assertTrue(set(d['seeds']['screen']).isdisjoint(d['seeds']['tune']))
        self.assertTrue(set(d['seeds']['confirm']).isdisjoint(d['seeds']['tune']))
        self.assertIn('NO test',d['stage_policies']['screen'])
    def test_design_lock_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'run';d=plan(smoke=True,device='cpu')
            lock_create(p,ROOT,d)
            self.assertEqual(lock_read(p,ROOT),d)
            with self.assertRaises(RuntimeError):lock_create(p,ROOT,d)
    def test_smoke_grid_and_ratio_quota(self):
        d=plan(smoke=True,device='cpu')
        self.assertEqual(len(d['screen_configs']),6)
        self.assertEqual(d['ratio_target'],{'2.0':1,'3.0':1,'4.0':0})
        self.assertEqual(len(d['confirmation_configs']),2)
    def test_no_hidden_architecture_comparison(self):
        d=plan();self.assertNotIn('random_ca',str(d))
        self.assertTrue(all(c['Wa']>0 and c['Wi']>0 for c in SCREEN_CONFIGS))
    def test_staged_lambdas_all_lt2(self):
        self.assertTrue(all(0<lam<2 for lam in DENSE_GRID))
    def test_xbit_exact_token_content(self):
        for d in (19,59):
            tok,bits=token_schedule(d)
            self.assertEqual(len(tok),5+d+1+5)
            self.assertEqual(bits.shape,(32,5))
    def test_frozen_source_unchanged_during_test(self):
        c=Configuration('test',4,2,.3,.6,1.2)
        self.assertEqual(c.Ra,4);self.assertEqual(c.Wi,.6)

if __name__=='__main__':unittest.main()

class NumericalAgreementTests(unittest.TestCase):
    def test_two_task_updates_match_source_faithfully(self):
        import torch
        from source.r105_core import Configuration,advance
        from source.fresh_xmem import Config,update
        rng=np.random.default_rng(321)
        # No clipping, test both contractive and overshoot regimes.
        for lam in (0.4,0.8,1.0,1.2,1.8):
            arr=rng.uniform(-0.3,1.5,size=(2,24,24)).astype(np.float64)
            cc=Config('test','step',lam,'test',4,2,.3,.6)
            exact=update(arr,cc)
            t=torch.tensor(arr[:,None],dtype=torch.float64)
            a=torch.ones((1,1,9,9),dtype=torch.float64)
            i=torch.ones((1,1,5,5),dtype=torch.float64)
            got,_=advance(t,Configuration('test',4,2,.3,.6,lam),'ai',a,i)
            self.assertTrue(np.allclose(got.numpy()[:,0],exact,atol=1e-11,rtol=1e-11))
    def test_mathematical_nested_leak_only_nonnegative(self):
        from source.fresh_xmem import Config,update
        x=np.random.default_rng(19).random((2,24,24))
        for ra,ri in ((1,3),(2,2),(2,3)):
            for lam in (0.2,0.8,1.0):
                c=Config('nested','step',lam,'test',ra,ri,.3,.6)
                self.assertTrue(np.allclose(update(x,c),(1.-lam)*x,atol=1e-12))
