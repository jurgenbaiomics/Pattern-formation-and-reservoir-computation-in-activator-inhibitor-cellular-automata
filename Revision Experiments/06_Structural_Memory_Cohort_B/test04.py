"""Tests of independent-seed freeze, design alignment and sensitivity computations."""
from __future__ import annotations
from dataclasses import asdict
import unittest
import numpy as np
from frozen_core import fresh_xmem as b
import run04

class ConfirmationTests(unittest.TestCase):
    def test_frozen_core_sha(self): self.assertEqual(run04.source_sha(),run04.FROZEN_SHA)
    def test_only_rng_fields_change(self):
        a=asdict(b.Protocol()); c=asdict(run04.confirmation_protocol())
        self.assertEqual({k for k in a if a[k]!=c[k]},run04.ALLOWED_CHANGED_FIELDS)
    def test_no_seed_overlap(self):
        a=b.Protocol();c=run04.confirmation_protocol()
        self.assertFalse(set(a.memory_seeds)&set(c.memory_seeds))
        self.assertFalse({a.input_mask_seed+s for s in a.memory_seeds}&
                         {c.input_mask_seed+s for s in c.memory_seeds})
        self.assertNotEqual(a.autonomous_seed,c.autonomous_seed)
    def test_design_grid(self): self.assertEqual(run04.core_frozen_checks()['number_configs'],96)
    def test_folds_same(self):
        a=b.standard_folds(b.Protocol()); c=b.standard_folds(run04.confirmation_protocol())
        self.assertTrue(np.array_equal(a,c))
    def test_masks_change_but_unchanged_within_seed(self):
        a=b.masks_for_seed(b.Protocol(),b.Protocol().memory_seeds[0])
        c=b.masks_for_seed(run04.confirmation_protocol(),run04.confirmation_protocol().memory_seeds[0])
        self.assertFalse(np.array_equal(a,c))
        self.assertTrue(np.array_equal(c[0,0],c[-1,-1]))
    def test_initial_conditions_independent(self):
        a=b.autonomous_initial_states(b.Protocol());c=b.autonomous_initial_states(run04.confirmation_protocol())
        self.assertEqual(a.shape,c.shape)
        self.assertFalse(np.array_equal(a,c))
    def test_full_grid_identical_to_reference(self):
        self.assertEqual([c.config_id for c in b.configs()],
                         list(__import__('pandas').read_csv(run04.REFERENCE/'configuration_results.csv').config_id))

if __name__=='__main__':unittest.main()
