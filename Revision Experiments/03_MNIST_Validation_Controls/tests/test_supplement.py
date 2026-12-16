"""Static scientific and portability checks; never downloads MNIST."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from r105_core import CONFIGS, SOURCE_SHA256, sha_file
from r105_supp_figures import (
    boot_mean_ci, compute_pairs, parameter_table, _selected_tests,
    load_verified, REQUIRED_GROUPS
)

ROOT=Path(__file__).resolve().parents[1]
FROZEN_HASHES={
    'r105_core.py': '12a67248c4d775081cee01504dd98a007c6a5368e14c09af00472641bc673040',
    'r105_run.py': 'e6bc75ff160d961573dedef77b1558ddb94be08a917a9e29143c264830a9862f',
    'r105_verify.py': '0296c7eed4fa257ea29edbec6d965ab5a4d01b0a5663cd489834656e225c60e1',
    'r105_plot.py': '1aee644d21348327cbc2cdce62b332c55e6711bbd52fe251ff116e70ad5319b2',
    'r105_multisize.py': '01f6875ec33126d3600cb0929796bc7d58974aab2c5276c980bcaaf9fd5424dd',
}


class SupplementTests(unittest.TestCase):
    def test_frozen_source_files_unchanged(self):
        for path,expected in FROZEN_HASHES.items():
            self.assertEqual(sha_file(ROOT/path),expected,path)

    def test_source_sha256_retained(self):
        src=ROOT/'original_source'/'mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py'
        self.assertEqual(sha_file(src),SOURCE_SHA256)

    def test_descriptive_bootstrap_interval(self):
        x=np.array([.5,.6,.7,.8,.9])
        m,lo,hi=boot_mean_ci(x,repeats=2500,seed=123)
        self.assertAlmostEqual(m,.7)
        self.assertLess(lo,m)
        self.assertGreater(hi,m)

    def test_one_run_has_no_interval(self):
        m,lo,hi=boot_mean_ci([0.9])
        self.assertEqual(m,.9)
        self.assertTrue(np.isnan(lo) and np.isnan(hi))

    def test_no_fake_confidence_from_missing(self):
        with self.assertRaises(ValueError):boot_mean_ci([float('nan'),.5])

    @staticmethod
    def two_run_test_table():
        rows=[]
        for run in (1,2):
            rows.append(dict(run=run,group='AI_NON_NESTED',config='A1',model='ai',
                  readout_param=.1,purpose='validation_selected',test_accuracy=.8+run*.01,
                  val_accuracy=.85,activity_fraction=.45,feature_dim=7840))
            for i,(key,model) in enumerate(zip(('LEAK_MATCHED','LINEAR_MATCHED','RANDOM_CA_MATCHED'),
                                                ('leak','linear','random_ca'))):
                rows.append(dict(run=run,group=key,config='A1',model=model,
                  readout_param=.1,purpose='prespecified_matched_control',test_accuracy=.7+run*.01-i*.05,
                  val_accuracy=.75,activity_fraction=float('nan'),feature_dim=7840))
            for group in ('AI_NESTED','RAW_LOGREG'):
                rows.append(dict(run=run,group=group,config='N1' if group=='AI_NESTED' else 'RAW',
                  model='ai' if group=='AI_NESTED' else 'raw_logreg',
                  readout_param=.1,purpose='validation_selected',test_accuracy=.70,
                  val_accuracy=.75,activity_fraction=0,feature_dim=7840))
        return pd.DataFrame(rows)

    def test_prespecified_pairs_and_directions(self):
        df=self.two_run_test_table()
        self.assertEqual(len(_selected_tests(df,2)),6)
        r=compute_pairs(df)
        self.assertEqual(len(r),6)
        leak=r[r.comparison=='LEAK_MATCHED'].sort_values('run')
        self.assertTrue(np.allclose(leak.delta_accuracy.values,[.1,.1]))
        self.assertTrue(all(r.feature_dim==7840))

    def test_mismatched_controls_are_refused(self):
        df=self.two_run_test_table()
        df.loc[(df.run==2)&(df.group=='LEAK_MATCHED'),'config']='A2'
        with self.assertRaisesRegex(ValueError,'unmatched config'):
            compute_pairs(df)

    def test_dimension_mismatch_is_refused(self):
        df=self.two_run_test_table()
        df.loc[(df.run==1)&(df.group=='RANDOM_CA_MATCHED'),'feature_dim']=8000
        with self.assertRaisesRegex(ValueError,'dimension mismatch'):
            compute_pairs(df)

    def test_selected_group_duplicate_is_refused(self):
        df=self.two_run_test_table()
        df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,'exactly one'):_selected_tests(df,2)

    def test_s3_parameter_table_uses_only_validation(self):
        rows=[]
        for run in (1,2):
            for c in CONFIGS:
                for alpha in (.1,10.):
                    rows.append({'run':run,'model':'ai','config':c.name,'readout_param':alpha,
                       'val_accuracy':.5+.01*run+.001*c.Ra+(0.02 if alpha==.1 else 0),
                       'activity_fraction':0.0 if c.nested else .4})
        doc={'val':pd.DataFrame(rows),'test':pd.DataFrame([{'test_accuracy':0.99}])}
        co,table,act=parameter_table(doc)
        self.assertEqual(table.shape,(8,2))
        self.assertEqual(len(co),16)
        self.assertTrue((act.loc[['N1','N2']]==0).all().all())
        self.assertTrue(float(table.max().max())<.6)

    def test_missing_verifier_input_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):load_verified(Path(td)/'missing')


if __name__=='__main__':unittest.main()
