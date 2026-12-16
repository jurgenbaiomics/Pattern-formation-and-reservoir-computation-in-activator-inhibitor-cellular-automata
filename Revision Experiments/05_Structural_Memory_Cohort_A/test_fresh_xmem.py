"""Source-formula, input-protocol, and leakage-safety tests."""
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np

from fresh_xmem import (Protocol, Config, all_sequences, schedule, raw_task_file,
                        standard_folds, masks_for_seed, inject_overwrite, update,
                        analysis_state, observed_dnos, _occ_bins, _demean,
                        heldout_memory, memory_features, configs, autonomous_initial_states,
                        autonomous_final)

class XmemTest(unittest.TestCase):
    def setUp(self):
        self.p=Protocol()

    def test_task_all_32_sequences_balanced(self):
        tokens,bits=schedule()
        self.assertEqual(tokens.shape,(30,32,4))
        self.assertEqual(bits.shape,(32,5))
        self.assertEqual({tuple(x) for x in bits},
                         {tuple(x) for x in all_sequences()})
        self.assertTrue(np.all(bits.sum(axis=0)==16))
        self.assertTrue(np.all(tokens[24]==np.array([0,0,0,1])))
        self.assertTrue(np.all(tokens[5:24]==np.array([0,0,1,0])))
        self.assertTrue(np.all(tokens[25:30]==np.array([0,0,1,0])))

    def test_mask_multiplicity_and_replay(self):
        a=masks_for_seed(self.p,1101)
        b=masks_for_seed(self.p,1101)
        self.assertTrue(np.array_equal(a,b))
        self.assertEqual(a.shape[:2],(30,32))
        self.assertEqual(a.shape[-1]%4,0)
        self.assertEqual(len(np.unique(a[0,0])),a.shape[-1])
        self.assertFalse(np.array_equal(a,masks_for_seed(self.p,1103)))
        self.assertTrue(np.array_equal(a[0,0],a[25,31]))

    def test_inject_overwrite_binary_input_dependent(self):
        x=np.full((2,24,24),0.4)
        spots=masks_for_seed(self.p,1101)[0,:2]
        codes=np.array([[0,1,0,0],[1,0,0,0]],dtype=int)
        inject_overwrite(x,codes,spots)
        for e in (0,1):
            for i,idx in enumerate(spots[e]):
                self.assertEqual(x.reshape(2,-1)[e,idx],codes[e,i%4])
        self.assertGreater(np.mean(x[0]!=x[1]),0)

    def test_logistic_step_matches_direct_nested_sums(self):
        rng=np.random.default_rng(22)
        x=rng.uniform(size=(1,8,8))
        c=Config('t','step',0.8,'g',1,2,0.8,0.3)
        got=update(x,c)
        yy=np.zeros_like(got)
        for i in range(8):
            for j in range(8):
                sa=sum(x[0,(i+di)%8,(j+dj)%8] for di in range(-1,2) for dj in range(-1,2))
                si=sum(x[0,(i+di)%8,(j+dj)%8] for di in range(-2,3) for dj in range(-2,3))
                b=.8*sa-.3*si
                yy[0,i,j]=(1-.8)*x[0,i,j]+.8*float(b>0)
        np.testing.assert_allclose(got,yy,rtol=0,atol=1e-12)

    def test_sigmoid_matches_direct_nested_sums(self):
        rng=np.random.default_rng(19)
        x=rng.uniform(size=(1,8,8))
        c=Config('t','sigmoid',2.,'g',1,2,0.8,0.3)
        got=update(x,c)
        yy=np.zeros_like(got)
        for i in range(8):
            for j in range(8):
                sa=sum(x[0,(i+di)%8,(j+dj)%8] for di in range(-1,2) for dj in range(-1,2))
                si=sum(x[0,(i+di)%8,(j+dj)%8] for di in range(-2,3) for dj in range(-2,3))
                b=.8*sa-.3*si
                yy[0,i,j]=1/(1+np.exp(-2.*b))
        np.testing.assert_allclose(got,yy,rtol=0,atol=1e-12)

    def test_lambda_one_binary_without_injection(self):
        c=Config('t','step',1.,'g',1,2,0.9,0.2)
        x=np.random.default_rng(4).uniform(size=(7,24,24))
        y=update(x,c)
        self.assertTrue(np.all((y==0)|(y==1)))
        dn,db,*_=observed_dnos(y[0],self.p)
        self.assertLessEqual(dn,2)
        self.assertLessEqual(db,2)

    def test_dnos_definitions_differ_intentionally(self):
        x=np.array([[0.1000142,0.1000143],[0.21,0.31]])
        dn,b,*_=observed_dnos(x,self.p)
        self.assertEqual(dn,4)
        self.assertEqual(b,3)

    def test_dpc_global_bin_edges_and_constant(self):
        self.assertEqual(_occ_bins([.1,.1,.1],.1,.1,100),1)
        self.assertEqual(_occ_bins([0,1,.011,.989],0,1,100),4)
        self.assertEqual(_occ_bins([0,0,1],0,1,2),2)

    def test_fold_disjoint_four_eight(self):
        folds=standard_folds(self.p)
        self.assertEqual(set(folds),set(range(4)))
        self.assertTrue(all(np.sum(folds==k)==8 for k in range(4)))
        seq=all_sequences()
        for k in range(4):
            np.testing.assert_array_equal(seq[folds==k].sum(axis=0),[4]*5)

    def test_memory_no_learned_label_shortcut(self):
        p=replace(self.p,pooled_block=3)
        bits=all_sequences()
        features=np.zeros((32,5,64),dtype=np.float32)
        res=heldout_memory(features,bits,standard_folds(p),p)
        self.assertAlmostEqual(res['accuracy'],.5)
        self.assertEqual(res['bit_total'],160)

    def test_full_initial_state_and_autonomous(self):
        p=replace(self.p,autonomous_replicates=3)
        init=autonomous_initial_states(p)
        self.assertEqual(init.shape,(3,24,24))
        cf=Config('t','sigmoid',3.,'g',1,2,0.9,0.2)
        self.assertEqual(autonomous_final(cf,p,init).shape,(3,24,24))

    def test_demeaning(self):
        x=np.array([1.,2.,5.,7.]); group=np.array([0,0,1,1])
        np.testing.assert_allclose(_demean(x,group),[-.5,.5,-1,1])

    def test_original_task_file_bytes_semantically(self):
        archived=Path('/mnt/data/5_bit_20_dist_32')
        if not archived.exists():self.skipTest('archive input absent on local machine')
        data=archived.read_text().strip().split('\n\n')
        self.assertEqual(len(data),32)
        words=[]
        for episode in data:
            pairs=[tuple(line.split()) for line in episode.strip().splitlines()]
            self.assertEqual(len(pairs),30)
            words.append(tuple(0 if x[0]=='0100' else 1 for x in pairs[:5]))
            for t in range(5,24):self.assertEqual(pairs[t],('0010','001'))
            self.assertEqual(pairs[24],('0001','001'))
            for t in range(25,30):
                self.assertEqual(pairs[t][0],'0010')
        self.assertEqual(set(words),{tuple(x) for x in all_sequences()})

if __name__=='__main__':unittest.main(verbosity=2)
