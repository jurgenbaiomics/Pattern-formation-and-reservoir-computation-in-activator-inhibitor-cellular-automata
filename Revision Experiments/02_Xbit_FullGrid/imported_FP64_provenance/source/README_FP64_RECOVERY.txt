FIGURE 6 FULL RUN — RECOVER FROM FLOAT32 SCALER OVERFLOW
15 November 2026

WHAT HAPPENED
- The original Figure 6 run stopped around job 2461/3840.
- CA state features are finite, but one StandardScaler training-fold scale is
  about 5.1e-46 and becomes zero when converted to float32; the held-out
  matrix then contains infinity/NaN after standardisation.
- Reproduced failure at: step family, lambda=0.65, G06, 60/30, seed 33010.
- This is a NUMERICAL READOUT ISSUE, not evidence of unbounded CA evolution.

SHORTEST SAFE FIX: TWO NEW FILES, ONE COMMAND

1. Keep your existing FIGURE6_FULL_DATA directory exactly as it is.
   Do NOT use the old 'figure6_full.py --resume' after starting this repair.

2. Extract these TWO Python files into the existing Figure 6 code folder,
   alongside 'figure6_full.py', 'figure6_pilot.py', and 'fresh_xmem.py':
   - figure6_continue_fp64.py
   - verify_fp64.py

3. In PowerShell from that folder, with your 'ucl' Conda environment active:

   python figure6_continue_fp64.py --source FIGURE6_FULL_DATA --out FIGURE6_FULL_DATA_FP64

   The recovery script checks the original PROTOCOL_FULL.json and SHA256 hashes,
   rescoring all previously committed evaluations from their saved .npz arrays.
   It does NOT regenerate those reservoir simulations. Only the missing jobs
   require fresh simulation. All 3840 rows use identical float64 preprocessing.

4. If interrupted, run:

   python figure6_continue_fp64.py --source FIGURE6_FULL_DATA --out FIGURE6_FULL_DATA_FP64 --resume

5. After completion, check:

   python verify_fp64.py --out FIGURE6_FULL_DATA_FP64
   python verify_fp64.py --out FIGURE6_FULL_DATA_FP64 --deep

6. Send the following when it says PASS:
   - FIGURE6_FULL_DATA_FP64/figure6_fp64_results.csv
   - FIGURE6_FULL_DATA_FP64/PROTOCOL_FP64.json
   - FIGURE6_FULL_DATA_FP64/PASS_FP64.json
   - verification terminal output

IMPORTANT SCIENTIFIC LIMITATION
- This changes the *numerical precision of the readout preprocessing*, not
  CA dynamics, seed masks, challenge definitions, held-out folds, or Ridge alpha.
- StandardScaler/Ridge both operate in float64; original float32 feature
  arrays remain the same. This is a numerical correction, not a new fitted
  hyperparameter or a redefinition of the CA simulation.
- Some original scores/predictions can change. The new CSV explicitly records
  whether a row was rescored or newly simulated, and how many old bit
  predictions changed. Do NOT combine v1 and FP64 scores in one figure.
- Very small feature variance can still produce extreme OUT-OF-SAMPLE
  standardised test values even in float64; before publication, audit the
  scale sensitivity of such pathological configurations. FP64 prevents the
  numerical crash but is not itself a scientific stability guarantee.
- Historical Figure 6 W_d and original scorer remain distinct. This is the
  corrected held-out bitwise-accuracy experiment, not a reproduction of W_d.

ENGINEERING VERIFICATION ALREADY COMPLETED HERE
- Original overflow reproduced in a failing fold.
- FP64 replacement produces finite readout predictions on that exact case.
- Recovery from two committed rows + one missing job: PASS.
- Deep verification of all three reconstructed records: PASS.
- Repeat with --resume: PASS; no duplicates.

NOTE ABOUT DIR PATHS
- Both --source and --out paths are relative to your current PowerShell folder.
- They MUST point to different folders. Neither should point to SMOKE_FULL.
