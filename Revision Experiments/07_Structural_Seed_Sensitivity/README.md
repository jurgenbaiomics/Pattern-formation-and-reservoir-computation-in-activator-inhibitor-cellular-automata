# Fresh, independent 60-iteration CA reproducibility experiment

This package generates **entirely new final-state CA data** for both original C++ models, then produces supplementary DPC and DNOS figures with genuine **between-initialisation-ensemble sample-standard-deviation error bars**.

It does **not** load, require, or modify any historical CA results, partial lambda sweeps, previous 30-step logistic runs, or old figures. Both CA models run for **exactly 60 iterations**, enforced by the runner and again by the analysis script. Fresh runs use a new configuration-selection seed and a new initialisation seed namespace, independent of the preceding 2026-11-22 study.

## Sources, copied byte-for-byte from the two attached original files

- `CASigmoidTuringPStatesCore.cpp` — SHA-256 `026f1edb012185352f593a4342dd9df32c10656243c281f2280f429d8e524f44`
- `CALogTuringPStatesCore.cpp` — SHA-256 `1b0df8f7af657e5432ef3bf9c66026c9bfd43b75e4dacbaad549f8ae59309554`

`CAFigure2SeededRunner.cpp` includes one of these **unchanged** source files when compiled. The runner calls the original `randomGridUniform()` and `cellular_automata()` functions. It does not reimplement either model's update rule, neighbourhoods, floating-point intermediates or output quantisation. The only experimental addition is a recorded `srand(seed)` before each newly generated initial condition.

The original C++ logistic file contains an example command with **30** steps. This package deliberately overrides that sample invocation by calling the original update function **60** times; it never invokes the original historical sweep `main()`.

## Scientific design (both models)

| Property | Value |
| --- | --- |
| Grid | 80 x 80 |
| Iterations | **60** |
| Initial occupancy probability | 0.5 |
| Tunings per model | 5 |
| Fixed CA configurations per tuning | 64 |
| Initialisation ensembles | 4 |
| New runs per model | 5 x 64 x 4 = 1,280 |
| Total new runs | **2,560** |

Sigmoid lambda values in original C++ units: `0.2, 1.25, 1.75, 3.0, 4.0`.

Logistic lambda values in original C++ units: `0.1, 0.5, 0.9, 1.62, 1.9`.

Every selected lambda is verified against its model's original C++ `lbf[]` list. The 64 configurations are independently selected for each model by stratified sampling across all original `(Ra, Ri)` radius pairs. The same selected configuration set is used at every lambda, and four independent seeds are applied to each selected configuration. For a given configuration and replicate index, the seed is reused **across lambda values** to allow matched initial-condition comparisons. Distinct replicate indices use different seeds. All job parameters, output paths, source checksums and seeds are recorded in `replication_manifest.csv`.

Sigmoid's original parameter grid has 1,600 combinations (Ra 1–4; Ri 2–5; Wa and Wi 0.1–1.0). Logistic's has 2,000 (Ra 1–4; Ri 1–5; the same weight grid). The new figures are a reproducibility test on **selected subsets**, not a new full sweep of either model.

## Requirements

On Windows, use your already working `(ucl)` Conda environment with:

- `python`, `numpy`, `matplotlib`, `Pillow`
- `g++` (the same MinGW/GCC compiler you used for the previous successful runner)

No new Conda installation is needed. Python `ffmpeg` is **not** required by these GZIP/LZMA/ZLIB calculations.

## Run from Windows PowerShell

1. Extract the ZIP into a **new** folder, for example:

       C:\GitHub\UCL-Research\Paper 1\code\CA_Figure2_Fresh_60_60

2. Open PowerShell with `(ucl)` active and change into that folder:

       cd "C:\GitHub\UCL-Research\Paper 1\code\CA_Figure2_Fresh_60_60"

3. (Optional) Dry-run the complete plan without generating CA files:

       python plan_fresh_60.py --out-dir .\fresh_60step_runs

4. Generate **fresh** state data for BOTH CA models, each with 60 iterations:

       python plan_fresh_60.py --out-dir .\fresh_60step_runs --execute

5. Calculate DPC/DNOS and generate both supplementary figures:

       python analyze_fresh_60.py --run-dir .\fresh_60step_runs

For convenience, step 4 and 5 can instead be run with ` .\RUN_FRESH_60_STEPS.cmd ` in an activated `(ucl)` PowerShell session.

**Use a new output folder.** The supplied default `fresh_60step_runs` is distinct from the previous `new_seeded_runs` folder. The runner refuses to combine an existing manifest with a different simulation plan. If a run is interrupted, repeating the **identical** command safely skips existing state files with the expected cell count. For a genuinely different experiment (changed seeds or parameters), use another output folder.

The completed command should report:

       Planned 2560 runs.
       Model counts: {'log': 1280, 'sigmoid': 1280}
       Status counts: {'completed': 2560}

A resumed run may show a combination of `completed` and `existing`; both represent valid recorded files. The analysis also checks that every run is present, the source file checksums match, and both models have 60 steps.

## Outputs

In `fresh_60step_runs\supplementary_figures`:

- `figS1_sigmoid_raw_metrics_seed_sd.png` — **preferred** sigmoid supplementary plot (raw metric units)
- `figS2_log_raw_metrics_seed_sd.png` — **preferred** logistic supplementary plot (raw metric units)
- `figS1_sigmoid_dpc_dnos_seed_sd.png`, `figS2_log_dpc_dnos_seed_sd.png` — selected-subset normalised views
- `figS1_sigmoid_summary.csv`, `figS2_log_summary.csv` — means and sample SDs
- `figS1_sigmoid_replicates.csv`, `figS2_log_replicates.csv` — four ensemble measurements per tuning
- `figS1_sigmoid_metadata.json`, `figS2_log_metadata.json` — step counts, source SHA-256, fixed compressor bounds and processing metadata

Raw final-state arrays for all independent runs are stored beneath `fresh_60step_runs\states`. The two programs do not touch your historical CA output directories.

## Metric calculations and error-bar interpretation

DNOS follows the historical notebook's distinct-state quantisation at precision 5, averaged over the 64 fixed configurations. DPC follows the historical notebook's PNG -> RGB conversion, compressed RGB-byte ratios with GZIP, LZMA and ZLIB, **100-bin occupied-bin count**, averaged across the three compressors. The codec-specific min/max anchors are **frozen over the entire new 5-lambda x 4-seed x 64-configuration experiment**, so the same bin boundaries are used for every repeat. Normalised secondary plots use shared fixed scale anchors rather than independently normalising each replicate.

One DPC and DNOS aggregate is computed for each `(lambda, independent seed ensemble)`. Plotted error bars are **sample standard deviations (ddof=1) across four seeded ensembles**. They are not error estimates across the 64 heterogeneous model configurations. The original raw-state text precision is preserved when reading outputs.

**Critical limitation for the referee**: DPC counts occupied bins across an ensemble and therefore depends strongly on the number of configurations; DPC from 64 configs is not directly comparable to DPC from the historical full 1,600/2,000 configurations. These supplementary figures report the *sensitivity of selected parameter subsets to random initialisation*. They do not retrospectively provide error bars for every point of the historical full-sweep Figure 2.

Four seeds are a modest replication count. Report the sample SD as an exploratory reproducibility check and avoid treating it as a precise confidence interval.

## Recommended caption templates (edit after the full run)

**Supplementary Figure S1 | Sigmoid Turing cellular automaton (60 iterations).** Independent-initialisation sensitivity of diversity of pattern complexity (DPC, green) and diversity of number of states (DNOS, blue) for five representative tuning parameters. At each parameter, 64 fixed configurations were stratified over the original radius-pair grid and each was simulated from four independently seeded initial conditions on an 80 x 80 grid for 60 iterations. Each plotted value is the mean of the four ensemble-level measurements; error bars represent their sample standard deviation. The subset results are distinct from the full historical parameter sweep.

**Supplementary Figure S2 | Logistic activation cellular automaton (60 iterations).** Identical reproducibility analysis for the original logistic activation model, evaluated at five representative tuning parameters using 64 fixed configurations, four independent initialisations per configuration and 60 iterations on an 80 x 80 grid. Curves show ensemble means; error bars are sample standard deviations over four independently seeded initialisation ensembles. The results quantify sensitivity within the selected subset rather than full-sweep uncertainty.

## Verification status

This package was tested in an isolated **reduced-grid software smoke test**, covering 320 independently seeded simulations (160 per model), each with 60 iterations. Both compiled C++ programs, source checksum checks, CSV summaries and all four plots worked. Those smoke-test simulation outputs are deliberately **not included** in the package. They are not paper results. The full 2,560-run 80 x 80 study must be executed locally before reporting any empirical values.
