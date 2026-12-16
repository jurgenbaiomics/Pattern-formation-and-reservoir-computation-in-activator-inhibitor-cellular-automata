"""Unit tests for R1-05, deliberately do not download MNIST or train benchmarks."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from r105_core import (CONFIGS, CONFIG_BY_NAME, SOURCE_SHA256, MODELS,
  bitplanes, design_document, draw_splits, frozen_embed, advance, extract_features,
  stratified_choose, sort_select, synthetic_digit_data, json_digest, sha_file,
  make_random_kernel)
from r105_run import get_selected_test_plan, _clean_json

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_original_source_hash(self):
        p=Path(__file__).resolve().parents[1]/'original_source'/'mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py'
        self.assertEqual(sha_file(p),SOURCE_SHA256)

    def test_grid_frozen_eight_and_nested(self):
        self.assertEqual(len(CONFIGS),8)
        self.assertEqual(sum(c.nested for c in CONFIGS),2)
        self.assertTrue(all(1<=c.Ra<=4 and 2<=c.Ri<=5 for c in CONFIGS))
        self.assertTrue(all(.1<=c.Wa<=.3 and .6<=c.Wi<=1.0 for c in CONFIGS))

    def test_stratified_split_disjoint_official_test(self):
        y=np.tile(np.arange(10),140)
        d=draw_splits(y,1000,50,20,30,1409)
        self.assertEqual((len(d['train']),len(d['val']),len(d['test'])),(50,20,30))
        self.assertFalse(set(d['train'])&set(d['val']))
        self.assertTrue(all(z<1000 for z in d['train']))
        self.assertTrue(all(z>=1000 for z in d['test']))
        self.assertEqual(len(set(d['test'])),30)

    def test_msb_bitplane_roundtrip(self):
        img=np.zeros((1,28,28),dtype=np.uint8)
        img[0,0,0]=129
        b=bitplanes(img)
        self.assertEqual(tuple(b.shape),(1,8,28,28))
        self.assertEqual(b[0,:,0,0].tolist(),[1,0,0,0,0,0,0,1])

    def test_embedding_frozen(self):
        ims=np.arange(3*28*28,dtype=np.uint8).reshape(3,28,28)
        a=frozen_embed(ims,56,1,1999)
        b=frozen_embed(ims,56,1,1999)
        c=frozen_embed(ims,56,1,1001)
        self.assertTrue(np.array_equal(a,b))
        self.assertFalse(np.array_equal(a,c))
        self.assertEqual(a.shape,(3,8,56,56))

    def test_ai_matches_source_update_at_positive_and_negative_balance(self):
        c=CONFIG_BY_NAME['A2']
        k_a=torch.ones((1,1,2*c.Ra+1,2*c.Ra+1))
        k_i=torch.ones((1,1,2*c.Ri+1,2*c.Ri+1))
        x=torch.zeros((1,1,14,14));x[:,:,4:9,4:9]=1
        new,activity=advance(x,c,'ai',k_a,k_i)
        n_a=torch.nn.functional.conv2d(torch.nn.functional.pad(x,(c.Ra,)*4,mode='circular'),k_a)
        n_i=torch.nn.functional.conv2d(torch.nn.functional.pad(x,(c.Ri,)*4,mode='circular'),k_i)
        b=c.Wa*n_a-c.Wi*n_i
        exp=torch.where(b>0,x+c.lb*(1-x),x-c.lb*x)
        self.assertTrue(torch.equal(new,exp))
        self.assertAlmostEqual(activity,float((b>0).float().mean()))
        self.assertGreater(activity,0)

    def test_nested_ai_exactly_leak_for_nonnegative_lambda_under_one(self):
        c=CONFIG_BY_NAME['N2']
        x=torch.rand((2,1,15,15))
        k_a=torch.ones((1,1,2*c.Ra+1,2*c.Ra+1))
        k_i=torch.ones((1,1,2*c.Ri+1,2*c.Ri+1))
        z,frac=advance(x,c,'ai',k_a,k_i)
        self.assertEqual(frac,0.0)
        self.assertTrue(torch.allclose(z,(1-c.lb)*x,atol=1e-7,rtol=1e-6))

    def test_feature_dim_all_controls_identical(self):
        rng=np.random.default_rng(1)
        x0=rng.integers(0,2,size=(3,8,28,28)).astype(np.float32)
        shape=None
        for model in MODELS:
            ft,act=extract_features(x0,CONFIG_BY_NAME['A1'],model,iterations=2,
                pool=2,batch_size=2,device='cpu',random_seed=909)
            if shape is None: shape=ft.shape
            self.assertEqual(ft.shape,shape)
            self.assertEqual(ft.shape,(3,8*2*14*14))
            self.assertTrue(np.isfinite(ft).all())

    def test_nested_feature_identity_with_leak(self):
        rng=np.random.default_rng(1)
        x0=rng.integers(0,2,size=(3,8,28,28)).astype(np.float32)
        c=CONFIG_BY_NAME['N2']
        ai,_=extract_features(x0,c,'ai',2,2,2,'cpu',110)
        le,_=extract_features(x0,c,'leak',2,2,2,'cpu',110)
        self.assertTrue(np.allclose(ai,le,atol=1e-5,rtol=1e-5))

    def test_generic_random_rule_deterministic_and_nontrivial(self):
        x=np.random.default_rng(5).integers(0,2,(2,8,28,28)).astype(np.float32)
        c=CONFIG_BY_NAME['A1']
        a,_=extract_features(x,c,'random_ca',2,2,2,'cpu',444)
        b,_=extract_features(x,c,'random_ca',2,2,2,'cpu',444)
        self.assertTrue(np.array_equal(a,b))
        d,_=extract_features(x,c,'random_ca',2,2,2,'cpu',445)
        self.assertFalse(np.array_equal(a,d))

    def test_linear_control_superposition_without_pool(self):
        c=CONFIG_BY_NAME['A1']
        a=torch.rand((1,1,14,14));b=torch.rand((1,1,14,14))
        ka=torch.ones((1,1,2*c.Ra+1,2*c.Ra+1))
        ki=torch.ones((1,1,2*c.Ri+1,2*c.Ri+1))
        lhs,_=advance(a+b,c,'linear',ka,ki)
        x,_=advance(a,c,'linear',ka,ki)
        y,_=advance(b,c,'linear',ka,ki)
        self.assertTrue(torch.allclose(lhs,x+y,atol=1e-6))

    def test_selection_uses_only_val_scores(self):
        r=[{'group':'AI_NON_NESTED','model':'ai','config':'A1',
             'readout_param':10.0,'val_accuracy':0.8,'test_accuracy':0.99},
           {'group':'AI_NON_NESTED','model':'ai','config':'A2',
             'readout_param':0.1,'val_accuracy':0.91,'test_accuracy':0.05}]
        self.assertEqual(sort_select(r)['AI_NON_NESTED']['config'],'A2')

    def test_matched_controls_use_their_own_validation(self):
        ai={'group':'AI_NON_NESTED','model':'ai','config':'A2',
            'readout_param':0.1,'val_accuracy':0.91}
        v=[ai]+[{'group':n.upper(),'model':n,'config':'A2',
              'readout_param':0.1,'val_accuracy':s}
            for n,s in [('leak',0.55),('linear',0.56),('random_ca',0.57)]]
        plan=get_selected_test_plan([ai],v)
        m={r['model']:r for r in plan}
        self.assertAlmostEqual(m['leak']['val_accuracy'],.55)
        self.assertAlmostEqual(m['linear']['val_accuracy'],.56)
        self.assertEqual(m['leak']['purpose'],'prespecified_matched_control')

    def test_design_freeze_has_reproducible_hash(self):
        kw=dict(train_n=1000,val_n=300,test_n=500,runs=5,iterations=5,ld=28,
           rep=1,pool=2,readout='ridge',base_seed=31007,source_mode='mnist',
           include_mlp=False,include_cnn=False)
        a=design_document(**kw);b=design_document(**kw)
        self.assertEqual(json_digest(a),json_digest(b))
        kw['train_n']=500
        self.assertNotEqual(json_digest(a),json_digest(design_document(**kw)))

    def test_json_nan_clean(self):
        self.assertIsNone(_clean_json(float('nan')))
        self.assertEqual(_clean_json({'x':[np.float64(1.0)]}),{'x':[1.0]})

if __name__=='__main__':unittest.main()
