# Paper II: stratified five-probe parameter survey (v1.0)

**Scientific purpose.** Use reservoir-style tasks to *interrogate* the same activator-inhibitor CA family. Do not optimise it to beat other classifiers. All comparisons are task-specific response profiles, not directly comparable capacity scores or evidence of a biological phase transition.

## Identical microscopic update in both code paths

The X-bit implementation uses the frozen `source/fresh_xmem.py` and MNIST uses `source/r105_core.py`. The original sources are included with frozen SHA-256 hashes, with a numerical equality test (including lambda > 1). Both compute unnormalised periodic square-neighbourhood sums and

`B = Wa*sum_square(Ra) - Wi*sum_square(Ri)`

`X_next = (1-lambda)*X + lambda*(B>0)`.

All configurations use the same CA *family*, though the radii and the ratio of inhibition to activation vary. There are no random-CA controls and no attempts to maximise MNIST scores. No artificial clipping is performed for lambda > 1. Values beyond range or nonfinite states cause a failure rather than silent repair.

**Weight-scale degeneracy.** Because the update uses only the sign of B, multiplying Wa and Wi by the same positive constant gives the same exact update in mathematical arithmetic. Consequently sample the ratio Wi/Wa rather than redundant absolute weights. The three frozen pairs are `(Wa,Wi)=(0.30,0.60)` ratio 2, `(0.20,0.60)` ratio 3 and `(0.20,0.80)` ratio 4.

## Fixed experimental domain

### Stage A: exploratory screen, *no MNIST test*

Eight radius pairs, each crossed with three weight ratios (24 configurations): `(1,3), (2,2), (2,3), (3,2), (3,4), (4,2), (4,3), (4,4)`.

Nine frozen lambda values `0.2,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8`, two projection/data-split seeds, all four X-bit conditions, 500 MNIST train and 200 MNIST validation images. The software does *not* extract, classify, save or evaluate any official MNIST test image in this stage. The same train/val split and embedded bitplanes are shared across configurations within each seeded run. X-bit uses four balanced held-out folds, not an external unseen bit-sequence sample.

### Frozen representative selection

Exactly one ratio per screened radius pair, eight configurations total. The selection is a constrained medoid: it minimises dimensionless squared distances of the screening validation-profile vectors from their within-geometry medians, with three fixed coverage quotas: three ratio-2 configs, three ratio-3 configs, two ratio-4 configs, and mandatory anchor `(Ra,Ri,Wi/Wa)=(4,2,2)`. The profile includes nine MNIST validation accuracies, 4 x 9 X-bit crossvalidated readouts, and nine positive-balance update fractions. Three blocks are scaled by fixed 0.10, 0.05, and 0.25 factors, respectively, then equally averaged. This deliberately chooses *typical*, not maximum-accuracy, profiles. Selection does not read any MNIST test data.

### Stage B: dense relaxation tuning

Eight preselected configurations, 33 frozen lambda values `0.20, 0.25, ..., 1.80` and **five new data/embedding seeds**, with 1,600 MNIST training + 400 validation images per run plus a **separate 2,000-image official test draw**. Full profiles are evaluated and reported, and the test does not select a best lambda or geometry. Readout architecture and ridge alpha are fixed; readout coefficients are refitted for each configuration and lambda.

### Stage C: unseen-geometry confirmation

Four entirely *unscreened* radius pairs `(2,5),(5,2),(5,4),(5,5)` crossed with the three weight ratios (12 configurations), nine lambda values as Stage A, **five new nonoverlapping seed IDs**, the same final 1600+400 development plus separate 2000 official MNIST test protocol as Stage B. No configuration in this stage was present in Stage A or selected for B. Radii up to 5 intentionally extend beyond the earlier limited Ra<=4 sweep, and must be identified as new geometries, not claimed replicas of the original figure grid.

Across the three stages there are 24x9x2=432, 8x33x5=1,320, and 12x9x5=540 model-configuration-seed-lambda evaluations of MNIST, respectively. X-bit repeats each configuration/seed/lambda under four conditions. The real full survey is computationally substantial; execute the smoke test first and use the verified per-unit checkpoint/resume mechanism.

## Functional probes

**X-bit:** Nominal horizons 20/60 correspond to 19/59 distractors between five signal bits and cue, with 30% or 60% nominal overwrite density. All 32 five-bit words, five response positions, two CA updates per token and 24x24 torus. Four balanced crossvalidation folds and fixed Ridge alpha=10. Main outcome is held-out bit accuracy (chance 50%). A position-aware readout (five separate linear models), immediate-bit control and exact-word accuracy are explicitly secondary diagnostics. The original archived C++ source had an injection assignment defect; this new experiment uses correct overwrite and episode reset, **not** the original historical weighted Wd or original Figure 6/7 raw executable.

**MNIST:** Eight bitplanes per 28x28 image, five CA iterations, 2x2 max pooling after each update, 7,840 concatenated features. RidgeClassifier alpha=10 after StandardScaler fit only to train features. All lambda/parameter settings share each seeded input split and feature encoding. Official test partition is distinct from 60k development partition. Run-level test images can overlap between seeds, so intervals must not assume independence of all predictions.

## Inferential boundaries

- The parameter sampling is **stratified and intentionally diverse, not uniformly random** over all possible radii and weights. Do not claim universal cellular-system performance or a probability-based population prevalence.
- Stage B parameter representatives are *selected from Stage A* using only validation/X-bit crossvalidation profiles. They are not an independently random sample; Stage C is the independent-geometry check, although it reuses the same underlying dataset source.
- The scans were planned after earlier single-configuration exploration, so this is an exploratory follow-up with an independent configuration/seed verification, not a registered blind experiment.
- Show the median/IQR of complete parameter profiles, individual curves for holdout geometries, and within-task paired changes relative to lambda=0.8. These are descriptive across sampled configurations/seeds.
- X-bit at its 50% decoding floor **does not prove the absence of intrinsic information**; position-aware and immediate controls constrain the interpretation. A 60% five-bit score need not mean recovery of an ordered five-bit sequence.
- 50%-chance binary recall and 10%-chance ten-class classification cannot be compared as absolute capacity units. No model-comparison leaderboard is used.
- Functional changes under parameter tuning are **not** proof of a mathematical bifurcation, a universal critical point, prephenotypic detection, or a biological result. The readout procedure is fixed but weights are re-trained at each setting; this is not one frozen sensor applied longitudinally.
- Source-hash and prediction replay checks do not prove that the historical original compiled executable generated old figures.

## Data integrity

`DESIGN_LOCK.json` freezes source and runner SHA256, input partitions, parameter grid, stage-specific seed families and all hypotheses. Each `stages/<stage>/units/<config>/...` has separately checkpointed raw saved features/predictions with per-file hashes, and a last-written score receipt. The `VERIFY_PASS.json` receipt checks complete grid, no duplicated units, exact four-fold X-bit readout replay, MNIST accuracy reconstruction, official train/test separation and shared per-run indices/projections. Stage A verification refuses any test-prediction key. Selection is locked with SHA256 checks of screening CSVs; no later edits are silently accepted. Plotting and verification execute in separate processes to avoid Windows OpenMP-library conflicts.

The preflight and smoke test run without internet access. The real study uses an official ordered MNIST source via scikit-learn OpenML or a locally supplied 70k-image `.npz`, whose original official order the user must guarantee.
