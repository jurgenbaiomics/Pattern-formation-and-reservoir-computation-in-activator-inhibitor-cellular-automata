# XMEM-R1-04 | Independent-seed confirmation of DNOS/DPC–memory relationships

**Status:** New independently seeded numerical experiment completed and verified in the reference environment. This package is for **Reviewer 1, Point 2**, and preserves the existing Paper 2 manuscript's Figures 6/7 untouched.

## Scope and what is genuinely new

XMEM-R1-03 identified positive configuration-matched DNOS/DPC–X-bit associations using a corrected, fixed-projection version of the memory task. This confirmation uses the **identical frozen R1-03 computation engine** and the **same 96 configurations**, changing only three randomisation fields: (1) autonomous initial-state RNG; (2) mask-projection base RNG; (3) ten non-overlapping memory-seed IDs instead of five. The reference core source is checksum-locked at SHA256 `55e072328ab8c501a302e357b58eaae8b3cdfcd8b4f4fbab419d73373a3d2543`.

All parameter keys `(family, tuning, Ra, Ri, Wa, Wi)`, update equations, corrected input-writing rule, fixed 32-sequence X-bit schedule, 24×24 lattice, 19 distractors, fixed-per-seed input projection, input/readout protocol, 4 disjoint held-out folds, DNOS, DPC primary definition and tests are unchanged. **No new spatial geometries are sampled**, and it is not a historical Figures 6/7 replication.

## Scientific outputs

- 96 configurations × 24 **new** autonomous final-state calibration patterns = **2,304 patterns**; the same 24 initial-state draws are paired across configurations.
- 96 configurations × 10 **new** independent input-mask seeds = **960 held-out memory evaluations**. The underlying 32 five-bit sequences and readout folds are intentionally unchanged.
- Primary measurement: independent-seed reproduction of within-tuning Spearman rho for DNOS_p7 and DPC_three_codec within each family, **four prespecified comparisons**, with 8! exact whole-geometry-profile permutation tests and Holm adjustment.
- Uncertainty: 95% geometry-cluster bootstrap as in R1-03 and a separately labelled hierarchical geometry/memory-seed/autonomous-pattern resampling sensitivity interval. Seed-specific correlation distributions are **descriptive**, not confidence intervals.
- DPC sensitivity: gzip/lzma/zlib individually, optional fourth codec bz2, primary RGB vs grayscale raster, minmax normalisation pooled per family, pooled across both families, bounds from the **independent R1-03 reference**, percentile-trimmed per family, and 50 vs 100 vs 200 bins.

## Folder layout

- `run04.py` — freezes design, asserts *only* RNG inputs changed, invokes the unchanged core; writes a **new** results folder.
- `frozen_core/fresh_xmem.py` — **untouched XMEM-R1-03** source for the simulator, readout and primary statistics.
- `run_core_tests.py` — executes 13 unchanged original core tests (one optional archive test may skip on Windows).
- `test04.py` — eight additional source/checksum/seed/grid tests.
- `verify04.py` — independently reconstructs all 2,304 pattern statistics, 960 held-out readouts, and primary correlations from saved raw arrays; **does not rerun the CA**.
- `analyze04.py` — seed stability, hierarchical uncertainty, DPC definition sensitivities and comparison figures; **does not rerun the CA**.
- `R1_04_RESULTS_NOTEBOOK.ipynb` — optional interactive review.
- `RESULTS_CONFIRM/` — finished and verified reference run, including **raw** `.npz` states/readouts and CSV/PDF/PNG reports; preserved read-only by convention.
- `reference_R1_03/` — original 96-point result tables and compression-pool reference; all used explicitly for comparison.
- `_original/` — historically supplied C++ source files for provenance only, not executed.

## Run on Windows using installed `ucl` environment (no installation)

Download `XMEM_R1_04_CONFIRMATION_FULL.zip` to Downloads. Extract to a *new* folder, e.g. `C:\GitHub\UCL-Research\Paper 2\code\XMEM_R1_04_RUN`; do not extract to the old `XMEM_R1_FRESH_EXP` folder, which previously held unrelated B2 audit files. The ZIP has one top-level folder `XMEM_R1_04_CONFIRMATION`.

Open PowerShell:

```powershell
conda activate ucl
cd "C:\GitHub\UCL-Research\Paper 2\code\XMEM_R1_04_RUN\XMEM_R1_04_CONFIRMATION"
python run04.py --check-only
python run_core_tests.py
python -m unittest -v test04.py
python run04.py --out RESULTS_PC --sources _original
python verify04.py --out RESULTS_PC
python analyze04.py --out RESULTS_PC --bootstraps 1200
```

**Or** after activating `ucl`, run `& .\RUN_WINDOWS.ps1` from the extracted folder to execute the above in a fail-fast order. No `pip install` is included. `RESULTS_PC` must not already exist: `run04.py` fails rather than silently overwriting previous results.

Afterwards, inspect:

```powershell
Get-Content RESULTS_PC\R1_04_VERIFY_RECEIPT.json
Get-Content RESULTS_PC\R1_04_ANALYSIS_RECEIPT.json
Import-Csv RESULTS_PC\R1_04_PRIMARY_COMPARISON.csv | Format-Table -AutoSize
```

For cross-machine review, send the **two receipts** and `R1_04_PRIMARY_COMPARISON.csv`, `R1_04_DPC_SENSITIVITY.csv` and `R1_04_RESULTS_REPORT.md`.

### Automated extraction from Downloads (if no folder exists yet)

```powershell
conda activate ucl
$zip = Get-ChildItem "$env:USERPROFILE\Downloads" -Filter "XMEM_R1_04_CONFIRMATION_FULL*.zip" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) { throw 'XMEM_R1_04 ZIP not found in Downloads' }
$dest = "C:\GitHub\UCL-Research\Paper 2\code\XMEM_R1_04_RUN"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Expand-Archive -LiteralPath $zip.FullName -DestinationPath $dest
$script = Get-ChildItem $dest -Filter 'run04.py' -Recurse -File | Select-Object -First 1
if (-not $script) { throw 'run04.py missing from extracted archive' }
Set-Location $script.DirectoryName
& .\RUN_WINDOWS.ps1
```

## Interpretation safeguards

- Data confirm **within this numerical protocol** reproducibility of observed associations, not that DNOS or DPC universally or causally determine computational ability.
- Geometry-controlled and tuning-controlled effects are distinct. In logistic–step, positive within-tuning correlations do not establish that changing λ within one geometry improves recall through greater complexity.
- DPC remains ensemble/pool-dependent; variants are sensitivity tests, not post-hoc replacement primary measurements.
- The new corrected input protocol does **not** retrospectively validate historical Figures 6/7 or resolve all other reviewer objections (MNIST validation and matched dynamics controls remain separate).
- Exact p-values require whole-profile exchangeability assumptions across eight chosen geometries. Cluster/bootstrap intervals are descriptive and limited by a small, prespecified geometry set.
