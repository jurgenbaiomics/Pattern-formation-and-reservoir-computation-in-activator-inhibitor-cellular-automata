FIGURE 2: FINAL 8 SIGMOID + 16 LOGISTIC TUNING VALUES
======================================================

This supplement adds only 3 sigmoid and 11 logistic tuning values to the
already-completed fresh 60-iteration study. It reuses the same original C++
model code, 64 selected configurations, 4 seed ensembles, grid 80 x 80 and
occupancy probability 0.5. Do not change --design-seed or --seed-base.

INSTALL:
Copy combine_fresh_24_manifests.py into the directory that already contains
plan_fresh_60.py, analyze_fresh_60.py, CASigmoidTuringPStatesCore.cpp, and
CALogTuringPStatesCore.cpp. (If extracting this ZIP, extract into that folder.)

From activated (ucl) PowerShell:

cd "C:\GitHub\UCL-Research\Paper 1\code\CA_Figure2_Fresh_60_60"

1. Additional SIGMOID ONLY (3 tuning values x 64 configs x 4 seeds = 768):
python plan_fresh_60.py --mode sigmoid --lambdas-sigmoid "0.7,1.5,2.5" --out-dir .\fresh_60_sigmoid_extra --execute

2. Additional LOGISTIC ONLY (11 tuning values x 64 configs x 4 seeds = 2816):
python plan_fresh_60.py --mode log --lambdas-log "0.2,0.3,0.4,0.7,1.1,1.35,1.5,1.7,1.75,1.8,1.85" --out-dir .\fresh_60_log_extra --execute

3. Merge the 3 completed manifests without copying state files:
python combine_fresh_24_manifests.py --base .\fresh_60step_runs --sigmoid-extra .\fresh_60_sigmoid_extra --log-extra .\fresh_60_log_extra --out-dir .\fresh_60_8_16_combined

4. Recompute metrics from all original + new raw final states:
python analyze_fresh_60.py --run-dir .\fresh_60_8_16_combined

EXPECTED: validated 2,048 sigmoid + 4,096 logistic = 6,144 runs, all at 60 steps.
Results: .\fresh_60_8_16_combined\supplementary_figures\
  figS1_sigmoid_raw_metrics_seed_sd.png
  figS2_log_raw_metrics_seed_sd.png
  figS1_sigmoid_summary.csv
  figS2_log_summary.csv

The merge script detects missing data and mismatches in model code, seed
mapping, selected configurations or tuning-parameter coverage. It does not
modify previous runs or copy raw state files. The analyzer MUST be rerun on
the combined manifest because DPC's compression-ratio bounds and histogram
binning must be recalculated consistently across all tuning values.

FINAL TUNING VALUES (original C++ scale):
Sigmoid: 0.2, 0.7, 1.25, 1.5, 1.75, 2.5, 3.0, 4.0
Logistic: 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 1.35, 1.5, 1.62,
          1.7, 1.75, 1.8, 1.85, 1.9

Scientific interpretation: selected-configuration, four-seed standard
deviations, NOT full 1,600-configuration/2,000-configuration sweep error bars.

Validation: merger tested using 6,144 synthetic manifest entries generated
from the unchanged planner, with exact source hashes and matched seeds. This
checks combination and compatibility, not the scientific output of the new
simulation runs (which must be generated locally).
