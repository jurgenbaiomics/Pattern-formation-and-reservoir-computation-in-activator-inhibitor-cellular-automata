#!/usr/bin/env python3
"""Run the 13 UNMODIFIED frozen R1-03 tests from the R1-04 package root."""
import sys
import unittest
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'frozen_core'))
suite=unittest.defaultTestLoader.discover(str(root/'frozen_core'),pattern='test_fresh_xmem.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
