# Figure 6: low-risk CPU parallel acceleration

This patch adds **only two Python files** to the existing `Figure6_Exhaustive_Sweep_20261115` folder. It uses the original, unchanged `figure6_exhaustive.py`, `fresh_xmem.py`, `figure6_pilot.py`, and `figure6_grid.json`. **No CA update, five-bit input protocol, FP64 scaling, Ridge regression, grid setting, or stored bit-prediction format is modified.**

The new launcher computes independent groups on multiple CPU processes and sends finished binary predictions to **one parent SQLite writer**. It preserves the exact existing manifest and transactional checkpoint scheme, making it possible to resume a verified run made with the previous sequential script. A supplementary provenance receipt records the parallel launcher hash. The output is compatible with the existing `verify_exhaustive.py` and `export_exhaustive.py` scripts.

## Installation

Extract the two Python files from the ZIP into:

`C:\GitHub\UCL-Research\Paper 2\code\Figure6_Exhaustive_Sweep_20261115`

Do **not** replace any existing Python files, protocol JSON, or results. In PowerShell from that folder:

```powershell
conda activate ucl
python test_parallel_equivalence.py
```

**Do not launch the full sweep unless this prints `PASS: 160/160 rows EXACT` and `PASS: repeat parallel resume unchanged` on your own Windows system.** This tests the same 160 records in the sequential and parallel runners, including the packed per-bit predictions for both sigmoid and logistic-step families, short and long tasks, low/high family tuning, and immediate and delayed readouts. If your local NumPy/SciPy/scikit-learn versions give different bit predictions, **do not mix results**. Report that output so we can diagnose it.

## Run complete grid (if the full sweep has not started)

```powershell
python figure6_exhaustive_parallel.py --dry-run
python figure6_exhaustive_parallel.py --out FIGURE6_WIDE_DATA --workers 4 --chunk-groups 12 --reuse-fp64 "..\Figure6_Full_Run_20261115\FIGURE6_FULL_DATA_FP64"
```

The source directory must contain the complete original FP64 dataset, including the raw NPZ files, to reuse 3,200 verified trials. If you do not have those source files, omit `--reuse-fp64` and regenerate all trials. The 3,200 reused trials are the exact-compatible subset; 640 earlier trials lie outside the reconstructed tuning grid.

Do **not** use the engineering-only `SPEED_TEST` directory as the destination of a full run, because its frozen manifest specifies a limited group count. Use the full-run destination above or another new empty folder.

## Resume a previously started complete run

If you already started `FIGURE6_WIDE_DATA` using the original sequential script, stop that script gracefully before using this parallel launcher; **never run both against the same database concurrently**. Then:

```powershell
python figure6_exhaustive_parallel.py --out FIGURE6_WIDE_DATA --workers 4 --chunk-groups 12 --reuse-fp64 "..\Figure6_Full_Run_20261115\FIGURE6_FULL_DATA_FP64" --resume
```

To resume the parallel launcher after an interruption, run exactly the same command again with `--resume`. Keep the source Python files and grid JSON unchanged throughout. Source and protocol manifest mismatches are rejected automatically.

You can initially use `--workers 2` for a conservative memory footprint, or `--workers 4` on a workstation with at least four available CPU cores. Individual workers use a single BLAS thread to avoid resource oversubscription. Before increasing worker count, watch CPU and RAM use in Task Manager; performance is not guaranteed to scale linearly.

## Finish and verify

```powershell
python verify_exhaustive.py --out FIGURE6_WIDE_DATA --deep-sample 40
python export_exhaustive.py --out FIGURE6_WIDE_DATA
```

Only after full verification should the 756,000-trial results be used to regenerate Figure 6. The reconstructed tuning grid is not a verified recovery of the original historical launch increments, and the outcome is corrected held-out bitwise accuracy, not the historical `Wd` scorer.

## Local engineering validation (Linux; not a guarantee of Windows performance)

* Sequential full scientific routines: **19.10 seconds** for 40 groups (400 seeded trials).
* Four-process launcher with those **same routines and same 400 trials**: **7.31 seconds**, **2.61x faster** in this sample.
* All **400/400** final SQLite records matched byte-for-byte, including every immediate and delayed bit prediction.
* Independent deep replay sampled **15/15** records: PASS.
* Additional original-to-parallel resume with 300 previously completed and 100 missing records: **400/400 byte-identical** and deep replay PASS.
* Separate mixed-family 160-trial comparison: **160/160 byte-identical**, and no-duplicate resume PASS.

The user's original 100-group timing projected 19.9 hours, but it sampled the early part of the grid. Later radius/weight/tuning groups may have different costs. The roughly 2.6x speed improvement is a local short benchmark and may differ on Windows hardware. Do not assume a precise total runtime.
