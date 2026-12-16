# Figure 6 corrected full-run package

Your uploaded Windows `pilot_results(1).csv` was compared to the initial reference pilot on 15 November 2026: **all eight rows match byte-for-byte**.

## 1. Tiny smoke test (checks new runner)

Open PowerShell in this extracted ZIP folder:

```powershell
conda activate ucl
python -m pip install -r requirements.txt
python figure6_full.py --out SMOKE_FULL --seeds 1 --max-evals 2
python verify_full.py --out SMOKE_FULL --deep
```

The smoke test contains only TWO records and is never publication evidence.

## 2. Full data generation: one command + resumability

```powershell
python figure6_full.py --out FIGURE6_FULL_DATA
```

If interrupted, **run exactly**:

```powershell
python figure6_full.py --out FIGURE6_FULL_DATA --resume
```

On completion, verify:

```powershell
python verify_full.py --out FIGURE6_FULL_DATA
python verify_full.py --out FIGURE6_FULL_DATA --deep
```

There must be **3,840 rows**: 2 families x 6 tunings x 8 geometries x 4 challenges x 10 distinct mask seeds. The same seed is paired across geometry, tuning, and challenge, not an independent unit each time. Records and raw bit predictions are flushed to disk after each evaluation; the restart skips committed cases. Source hashes and the complete protocol are frozen in `PROTOCOL_FULL.json`.

## 3. What to send for the next analysis

After the run, upload `FIGURE6_FULL_DATA/figure6_full_results.csv`, `PROTOCOL_FULL.json`, `PASS_FULL.json`, and the terminal output of `verify_full.py`. The individual raw `.npz` files can remain on your machine unless a deep audit requires a sample.

## Protocol and statistics

- CA updates and original XMEM-R1-03 held-out readout are **unchanged** from the validated pilot.
- Historical Figure 6 challenges: 20/30, 20/60, 60/30, 60/60; 19 or 59 distractors and 30% or 60% injection.
- Fixed grid: 8 geometries; sigmoid Theta = 0.5, 1.5, 3, 5.5, 10, 15; step lambda = 0.35, 0.65, 0.8, 1, 1.25, 1.6.
- 10 deterministic independent mask seeds 33001–33010; four balanced, held-out word-folds per seed; 32 five-bit words; 160 test-bit decisions per evaluation. Two CA updates per input token. No validation/test parameter-selection or posthoc tuning of this grid.
- Primary outcome is held-out delayed **bitwise accuracy**, chance 0.5. This is a **corrected experiment**, not the missing historical W_d scorer. Pilot was selected on a previously responsive G03 and must not be used for inferential claims.
- Future interval calculation must resample **complete geometry response profiles**, and seed masks nested or paired within those profiles, preserving their repeated measures across tuning and task conditions. Do not treat the 160 bits per record or the 3,840 records as IID.
- The original historical scores remain exploratory; Figure 7 will need the same corrected outcome or transparent historical distinction.

## Safety and data integrity

Do not change the protocol or source files halfway through a run; the resume guard rejects mismatched hashes. Do not run the full experiment into `SMOKE_FULL` and do not manually edit the CSV. The raw npz files include features, true bits, readout predictions, deterministic input masks, tokens, and folds.
