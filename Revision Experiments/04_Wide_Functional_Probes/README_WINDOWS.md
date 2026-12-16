# Windows (PowerShell): Paper II wide five-probe survey

The experiment is an *extension of the supplied five-probe code*, not a new CA architecture. It retains the corrected four original X-bit condition definitions and source-faithful logistic-step update. The current Section 3.3 figure was a **single configuration pilot**; this workflow tests parameter and geometry robustness before replacing its evidence.

## 0. Download and extract

Download `PAPER2_WIDE_PARAMETER_FIVE_PROBE_WINDOWS.zip` into your browser Downloads folder. Then:

```powershell
conda activate ucl

$zip = Get-ChildItem "$env:USERPROFILE\Downloads" `
    -Filter "PAPER2_WIDE_PARAMETER_FIVE_PROBE_WINDOWS*.zip" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) { throw "Experiment ZIP not found in Downloads" }

$dest = "C:\GitHub\UCL-Research\Paper 2\code\PAPER2_WIDE_PROBE_RUN"
if (Test-Path $dest) { throw "Destination already exists. Choose a new directory." }
New-Item -ItemType Directory -Path $dest | Out-Null
Expand-Archive -LiteralPath $zip.FullName -DestinationPath $dest
$entry = Get-ChildItem $dest -Filter wide_probe.py -Recurse -File | Select-Object -First 1
if (-not $entry) { throw "wide_probe.py missing from extracted ZIP" }
Set-Location $entry.DirectoryName

python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed" }
python wide_probe.py preflight --device cuda
if ($LASTEXITCODE -ne 0) { throw "Preflight failed" }
```

**No pip install** is needed in the existing `ucl` environment if numpy, scipy, pandas, scikit-learn, torch and matplotlib are already available. Preflight prints whether CUDA is available; change `--device cpu` when necessary.

## 1. Synthetic end-to-end software test (strongly recommended)

```powershell
python wide_probe.py smoke --out SMOKE_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Software QA failed" }
Invoke-Item ".\SMOKE_WIDE_PC\FIGURES"
```

All plots from `SMOKE_WIDE_PC` are watermarked **SYNTHETIC QA - NOT FOR PUBLICATION**. It checks code/seed/grid integrity, selection, replay and plotting. You can omit this step if the short unit tests pass and you have already performed the local full QA, but it is recommended.

## 2. Freeze the full real-data study

```powershell
python wide_probe.py prepare --out RESULTS_WIDE_PC --device cuda
if ($LASTEXITCODE -ne 0) { throw "Design freeze failed" }
```

By default the runner loads scikit-learn's `mnist_784` OpenML version 1. If the machine is offline and you already have the **full 70,000 images in original official order**, provide an `.npz` containing `images` and `labels` (or `X` and `y`):

```powershell
python wide_probe.py prepare --out RESULTS_WIDE_OFFLINE_PC `
    --device cuda --mnist-npz "C:\path\to\official_mnist_70k.npz"
```

Choose one fresh output directory. Do not alter its design or sources after preparation. Every stage refuses silent overwrites.

## 3. Stage A: 24 configurations, 9 relaxation points, validation only

```powershell
python wide_probe.py screen --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Screen not completed" }
python wide_probe.py verify --stage screen --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Screen verification failed" }
```

This stage uses 500 MNIST train + 200 validation, 2 seeds. It **does not create official MNIST test predictions**. The four X-bit challenges retain four balanced episode folds.

## 4. Freeze the eight representative configurations

```powershell
python wide_probe.py select --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Validation-only selection failed" }
Get-Content ".\RESULTS_WIDE_PC\SELECTION_LOCK.json" -Raw -Encoding UTF8
```

One profile-medoid per radius geometry is selected, with the predetermined 3/3/2 ratio quotas and mandatory `(Ra,Ri,ratio)=(4,2,2)` anchor. This does **not** choose the configuration with highest test accuracy.

## 5. Stage B: dense sweep, five NEW seeds

```powershell
python wide_probe.py tune --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Dense tune failed" }
python wide_probe.py verify --stage tune --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Dense tune verification failed" }
```

Eight configs x 33 lambda values x 5 seeds; **1,600 training + 400 validation** and **2,000 untouched official test** images per seeded run. All 33 lambda test results are reported, not used to select a winner.

## 6. Stage C: independent seeds AND new geometries

```powershell
python wide_probe.py confirm --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Independent geometry check failed" }
python wide_probe.py verify --stage confirm --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Independent verification failed" }
```

Twelve configurations from four entirely unseen radius pairs, nine lambda values, five new seed IDs, the same held-out MNIST protocol. It does not take any test-based decisions from Stage B.

## 7. Plot the comprehensive figure

```powershell
python wide_probe.py plot --out RESULTS_WIDE_PC
if ($LASTEXITCODE -ne 0) { throw "Plotting refused unverified output" }
Invoke-Item ".\RESULTS_WIDE_PC\FIGURES"
```

Generated outputs:

- `FIGURES/Figure_Wide_Five_Probe_Parameter_Survey.pdf` and PNG: multi-configuration X-bit response, MNIST median/IQR, across-geometry profile heatmap, unseen-geometry confirmation.
- `FIGURES/Figure_StageA_Validation_Screen.pdf` and PNG: Stage A validation-only survey (24 configs).
- `FIGURES/PAIRED_WITHIN_TASK_DELTAS.csv`: config/seed paired changes relative to lambda=0.8; separate units for X-bit and MNIST.
- `FIGURES/PLOTTING_PROVENANCE.json` and `stages/*/VERIFY_PASS.json` receipts.

## Safely resume after an interruption

If a stage stops after committing complete config/seed units, repeat *that stage* with `--resume`:

```powershell
python wide_probe.py tune --out RESULTS_WIDE_PC --resume
```

The code retains prior complete units, but **will stop** if a unit has only partially written files without a valid score receipt. Inspect the named directory manually. Never blindly erase original data or edit files inside an already locked run.

## Important limits

- This is not intended to reproduce historical Figures 6-9 exactly. The X-bit injection is fixed and episode-reset; old executable provenance remains open.
- The 24+12 configurations are a *stratified* parameter grid, not a probability sample of all cells. Do not assert universal behaviour.
- The readout procedure is identical at every setting, but each setting trains its own coefficients. This measures how **decodable** states are under each probe, not a fixed calibrated early-warning sensor.
- Stage B and C use independent seed IDs, but official MNIST test images can overlap across seeded draws. Report descriptive uncertainty at config/seed level, not artificially narrow image-level intervals.
- The dense scan followed prior single-configuration exploration. Stage C improves generality but does not turn the study into an independently registered confirmatory trial.
