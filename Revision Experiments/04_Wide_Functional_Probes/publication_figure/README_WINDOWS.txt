Paper II - Section 3.3 main figure (NO PANEL TITLES)

This folder contains the COMPLETE standalone plotting code and its verified derived CSV input.
The plotting script uses no original simulation environment or API; it does NOT rerun the simulations.

Contents:
  plot_section33.py                 Complete Python plotting script
  DATA/PAIRED_WITHIN_TASK_DELTAS.csv   Derived results of verified stages B and C
  FIGURES/                          Output PDF, PNG and provenance JSON after running

Windows PowerShell instructions (run from this directory):
  conda activate ucl
  python plot_section33.py
  explorer.exe (Resolve-Path '.\FIGURES').Path

Requirements: numpy, pandas, matplotlib (installed in your existing ucl environment).

All four panel titles are removed. Panel A legend sits in the upper-left.
The code reproduces the published-data figure without altering numeric results.
