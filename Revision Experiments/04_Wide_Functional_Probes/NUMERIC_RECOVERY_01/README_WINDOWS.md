# Wide Parameter Five-Probe: Numerical Recovery R1

## Diagnosis
At the first failing Stage B unit, the original X-bit position-aware decoder passes finite but sometimes subnormal `float32` features to `StandardScaler`. On Windows this can overflow in scaling. This is **not** nonfinite CA evolution. It leaves Stage B incomplete and correctly blocks Stage C and plotting.

## Scope of the patch
- No change to the original activator-inhibitor evolution, parameter configurations, seeds, data partitions, task files, experiment design, or regularisation.
- The original `float32` standardization/prediction path is retained where numerically valid.
- **Only on a numerical scaling failure**, a decoder fold is retried using `float64` and a guard on near-zero subnormal feature scales. The guard avoids artificially amplifying `float32` subnormal roundoff.
- The original source code, existing saved unit data, and the frozen design SHA-256 are preserved. A separately backed-up `DESIGN_LOCK.json` has **only the changed readout-code SHA-256** updated, with a hash-recorded recovery receipt.
- The installer checks every previously committed X-bit prediction against the patched code; any discrepancy triggers automatic rollback. There are no silent overwrites or score repairs.

## Windows PowerShell steps
From `C:\GitHub\UCL-Research\Paper 2\code\PAPER2_WIDE_PROBE_RUN\PAPER2_WIDE_PARAMETER_PROBE`:

```powershell
conda activate ucl
$zip = Get-ChildItem "$env:USERPROFILE\Downloads" -Filter "PAPER2_WIDE_NUMERIC_RECOVERY_R1*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) { throw "Patch ZIP not found in Downloads." }
Expand-Archive -LiteralPath $zip.FullName -DestinationPath "." -Force
python NUMERIC_RECOVERY_01/apply_numeric_recovery.py --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Recovery refused or rolled back; do not resume" }
python -m unittest NUMERIC_RECOVERY_01/test_numeric_readout.py -v
if ($LASTEXITCODE -ne 0) { throw "Numerical regression tests failed; do not resume" }
python wide_probe.py tune --out RESULTS_WIDE_PC --resume
if ($LASTEXITCODE -ne 0) { throw "Stage B continuation failed" }
python wide_probe.py verify --stage tune --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Stage B verification failed" }
python wide_probe.py confirm --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Stage C failed" }
python wide_probe.py verify --stage confirm --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Stage C verification failed" }
python wide_probe.py plot --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Plotting failed" }
Invoke-Item ".\RESULTS_WIDE_PC\FIGURES"
```

**Important:** Stage B has six completed saved units. They are NOT deleted or re-run; they must be independently replay-identical before recovery is accepted. The verification of Stage B is expected to fail until the remaining units are computed. Do not issue Stage C or plot before it passes.

Review `RESULTS_WIDE_PC/NUMERIC_RECOVERY_01/PASS.json` for the exact old/new code hashes and the number of preserved units and predictions replayed. If the installer stops because the code has a different hash, **do not** force the patch: compare your installed code with the frozen release.
