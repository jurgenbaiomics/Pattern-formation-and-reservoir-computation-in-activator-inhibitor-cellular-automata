# Paper II / Reviewer 1 - new MNIST Supplementary Figures S1, S2 and S3

This is a **self-contained, source-frozen copy of the MNIST-R1-05 study**, with an additional plotting program, `r105_supp_figures.py`. It does NOT edit or replace historical manuscript Figures 8 or 9, and it does NOT modify the source-faithful CA dynamics. All plots are produced from independently verified, validation-selected experiments.

**Scientific state at delivery:** 26 unit tests and a synthetic end-to-end QA run passed. Real official-MNIST outcomes are **not** supplied or assumed. Synthetic QA plots are visibly watermarked and cannot be used in the manuscript.

## 0. Extract into a new location (PowerShell, Windows)

First download `MNIST_SUPP_S1_S3_WINDOWS.zip` from the chat into Downloads.

```powershell
conda activate ucl

$zip = Get-ChildItem "$env:USERPROFILE\Downloads" -Filter "MNIST_SUPP_S1_S3_WINDOWS*.zip" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) { throw "MNIST supplement ZIP not found in Downloads" }

$destination = "C:\GitHub\UCL-Research\Paper 2\code\MNIST_S1_S3_RUN"
if (Test-Path $destination) { throw "Destination already exists; choose a NEW location to avoid overwriting data" }
New-Item -ItemType Directory -Path $destination | Out-Null
Expand-Archive -LiteralPath $zip.FullName -DestinationPath $destination

$script = Get-ChildItem $destination -Recurse -File -Filter "r105_supp_figures.py" |
    Select-Object -First 1
if (-not $script) { throw "r105_supp_figures.py missing from extracted package" }
Set-Location $script.DirectoryName
Write-Host "Experiment directory: $(Get-Location)"
```

## 1. Tests and preflight (no MNIST download)

```powershell
python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed: stop" }
python r105_run.py preflight --device cuda --include-mlp --include-cnn --train-n 1000 --val-n 300 --test-n 500 --runs 5
if ($LASTEXITCODE -ne 0) { throw "Preflight failed: stop" }
```

Expect **26 tests OK**. `preflight` reports `PREFLIGHT_PASS` and whether CUDA is available. CPU is supported but more computationally intensive. The required libraries are already expected in your `ucl` Conda environment; no package installations are included.

## 2. Synthetic software smoke test (NOT MNIST evidence)

```powershell
python r105_run.py smoke --out SMOKE_PC
if ($LASTEXITCODE -ne 0) { throw "Smoke simulation failed" }
python r105_run.py verify --out SMOKE_PC
if ($LASTEXITCODE -ne 0) { throw "Smoke verification failed" }
python r105_supp_figures.py --primary SMOKE_PC --out SMOKE_SUPPLEMENT_PC --allow-synthetic
if ($LASTEXITCODE -ne 0) { throw "Figure software check failed" }
```

This creates S1-S3 PDF/PNG figures as SOFTWARE QA ONLY. They are watermarked and explicitly marked `publication_eligible: false`.

## 3. Frozen real-MNIST experiment (five independent seeded runs)

The primary study is 1,000 training / 300 validation / 500 held-out official-test images per run. The same split and embedded image set are used across all candidate CA models and matched controls within each run. Hyperparameters, including readout regularisation, are selected from validation results; test predictions are generated only after the selection has been written and SHA-locked.

```powershell
python r105_run.py run --out RESULTS_MNIST_1000 --device cuda --train-n 1000 --val-n 300 --test-n 500 --runs 5 --include-mlp --include-cnn
if ($LASTEXITCODE -ne 0) { throw "MNIST study incomplete; do not create publication figures" }
```

Official MNIST is loaded as `fetch_openml('mnist_784', version=1)`, preserving 60,000 official training images and 10,000 official test images. If OpenML is uncached and offline, run with `--mnist-npz "C:\path\to\official_70000.npz"` containing the original ordered 70,000 images, with arrays `images` and `labels`. Do not substitute the smaller sklearn `load_digits` dataset.

If stopped mid-run, do not delete output or change frozen experimental flags. Use `--resume-incomplete` on the otherwise identical command to archive the incomplete run and deterministically restart that seed.

## 4. Verify and produce S1, S2, S3 from real MNIST

```powershell
python r105_run.py verify --out RESULTS_MNIST_1000
if ($LASTEXITCODE -ne 0) { throw "Verification failed; no publication plots" }

python r105_supp_figures.py --primary RESULTS_MNIST_1000 --out SUPPLEMENT_S1_S3_PC
if ($LASTEXITCODE -ne 0) { throw "Supplementary figure generation refused; inspect the error" }
```

The generator refuses synthetic data without the explicit QA flag and refuses real-MNIST results with fewer than five seeded runs. It replays the previous study's independent verifier and checks that the frozen source hashes match the actual program files. It rejects missing groups, mismatched control feature dimensions, and a control using a different geometry or readout penalty.

**Expected outputs in `SUPPLEMENT_S1_S3_PC`:**

- `Figure_S1_validation_selected_accuracy.pdf` / `.png` - held-out model-family accuracy, seeded runs and descriptive 95% intervals; validation-test comparison for non-nested AI.
- `Figure_S2_matched_mechanistic_controls.pdf` / `.png` - within-run held-out AI minus matched-control effects and measured training branch activity.
- `Figure_S3_validation_robustness_and_activity.pdf` / `.png` - predeclared validation parameter landscape and CA positive-branch fraction.
- `S1_VALIDATION_SELECTED_ACCURACY.csv`, `S2_PAIRED_CONTROL_EFFECTS.csv`, `S3_VALIDATION_AND_ACTIVITY.csv`.
- `SUPPLEMENT_FIGURE_PROVENANCE.json` - input hashes, frozen design hash, official-MNIST flag, plot script digest and reporting qualifications.

The 95% percentile bootstrap intervals resample seeded runs, not independent test images. With five seeded runs, uncertainty intervals are descriptive and can be imprecise. Do not automatically claim significance or superiority merely because a sample mean differs.

## 5. Optional: original training-sample-size profile

Only if the referee requires a full analogue of the original sample-size sweep, freeze these additional studies and run them with the **same** CA and control protocol. Each size has an independently validation-selected configuration; the cross-size points are not paired.

```powershell
python r105_run.py run --out RESULTS_MNIST_200 --device cuda --train-n 200 --val-n 100 --test-n 500 --runs 5 --include-mlp --include-cnn
python r105_run.py run --out RESULTS_MNIST_500 --device cuda --train-n 500 --val-n 200 --test-n 500 --runs 5 --include-mlp --include-cnn
python r105_run.py run --out RESULTS_MNIST_2000 --device cuda --train-n 2000 --val-n 400 --test-n 500 --runs 5 --include-mlp --include-cnn

python r105_supp_figures.py --primary RESULTS_MNIST_1000 --additional-sizes RESULTS_MNIST_200 RESULTS_MNIST_500 RESULTS_MNIST_2000 --out SUPPLEMENT_S1_S3_WITH_SIZE_PROFILE
```

This additionally produces `Figure_S1b_optional_training_sample_sizes.pdf` / `.png`, and a sample-size summary CSV. Existing S1-S3 are not replaced.

## Interpretation guardrails

- Historical Figures 8 and 9 remain historical figures. The new Supplementary S1-S3 are not retroactive validations of those curves.
- For `Ri>=Ra` and `0<lambda<=1`, the original all-ones convolution rule is guaranteed leak-only on nonnegative states; positive-branch activity must not be attributed to these configurations.
- Linear-state dynamics retain the same **nonlinear max-pooling observation**, so the comparator is a linear **state evolution** rather than a fully linear end-to-end architecture.
- Generic nonlinear CA is a strong functional comparator but not an exact architecture-matched parameter-count control.
- Actual positive-branch activity does not by itself demonstrate superior computational performance; S2 is the direct paired outcome.
- Make any revised manuscript claim conditional on the real official-MNIST results, not on the synthetic smoke figures.

## Files to share after the run

`RESULTS_MNIST_1000/VERIFICATION_RECEIPT.json`, `RESULTS_MNIST_1000/SCIENTIFIC_SUMMARY.json`, and all three `Figure_S*.pdf` or their PNGs, plus `SUPPLEMENT_S1_S3_PC/SUPPLEMENT_FIGURE_PROVENANCE.json` and `S2_PAIRED_CONTROL_EFFECTS.csv`. Retain all `RESULTS_MNIST_1000` raw arrays and frozen locks for reproducibility.
