# XMEM / MNIST R1-05 — Frozen validation-and-controls protocol

**Release:** `MNIST-R1-05/1.0`. **Scope:** Reviewer 1 Points 3 and 4. **Data status at delivery:** source-faithful unit tests and a synthetic end-to-end smoke test have passed. No real MNIST experiment has been run in this environment; no synthetic result is publication evidence.

## Why a new study is necessary

The supplied source `mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py` builds unnormalised all-ones Moore kernels and uses

`B = Wa * Na - Wi * Ni`, `X_next = where(B > 0, X + lambda*(1-X), X - lambda*X)`.

For nonnegative initial states, printed weights `Wa<=0.3`, `Wi>=0.6`, and nested radii `Ri>=Ra`, we have `Na<=Ni` and hence `B<=0`. For `0<lambda<=1`, these source configurations are exactly `X_next=(1-lambda)X`. They are *analytical leak-only controls*, not evidence of active activator-inhibitor information processing. The original source also draws a fresh sample and split for each parameter configuration (and randomly embeds input separately in each feature extraction). These choices cannot isolate model effects.

R1-05 makes one *new, explicitly versioned* study. It does not relabel the historical Figure 8/9 accuracy figures as unbiased.

## Primary objective and estimand

For a single prespecified group of non-nested configurations selected **solely by validation accuracy**, evaluate the held-out paired accuracy difference relative to the same-parameter leak-only control, with the same embedded inputs, observation schedule, feature dimensionality, pooling, linear readout family and readout penalty. Use the per-run paired differences as the unit for descriptive uncertainty.

Secondary paired comparisons: linear-state evolution under identical preprocessing, and a generic thresholded random-convolution CA with comparable receptive field. Additional comparisons: best validation-selected model within each family; an identity/repeated-input control; nested original-CA versus an exact matched leak-only control; raw-pixel logistic regression; optionally raw-pixel MLP and LeNet-style CNN.

## Frozen candidate grid (not exhaustive)

| ID | Ra | Ri | Wa | Wi | lambda | Classification |
|---|---:|---:|---:|---:|---:|---|
| N1 | 1 | 3 | 0.2 | 0.8 | 0.40 | nested / guaranteed leak-only for lambda<=1 |
| N2 | 1 | 3 | 0.2 | 0.8 | 0.80 | nested / guaranteed leak-only for lambda<=1 |
| A1 | 4 | 2 | 0.3 | 0.6 | 0.40 | non-nested / can activate |
| A2 | 4 | 2 | 0.3 | 0.6 | 0.80 | non-nested / can activate |
| A3 | 4 | 2 | 0.3 | 0.6 | 1.00 | non-nested / can activate |
| A4 | 4 | 2 | 0.3 | 0.6 | 1.20 | non-nested / can activate; overshoot possible |
| A5 | 3 | 2 | 0.3 | 0.6 | 0.80 | non-nested / can activate |
| A6 | 4 | 3 | 0.3 | 0.6 | 0.80 | non-nested / can activate |

Classification as non-nested does not guarantee actual nonlinear activity. The code logs the empirical fraction of local balances `B > 0` for each model/configuration on the *training* trajectories. No `B > 0` measurements from test data enter configuration selection.

## Training, validation and test

MNIST OpenML version 1 (70,000 images). Preserve official data order: first 60,000 training images form the train+validation pool, last 10,000 form the final test pool. Each frozen run samples disjoint, approximately class-balanced `train_n` and `val_n` from the former and `test_n` from the latter. The default study uses 1,000 training, 300 validation and 500 test images, across five independently seeded data-sampling runs (with embedding offsets varying only where the lattice geometry permits them). All reservoir candidates and baselines share those same splits per run.

The 8 bit-plane decomposition is high-to-low (MSB to LSB). The random spatial projection is generated once per run, per split, and then reused unchanged for every candidate and control. It never depends on image labels or the reservoir hyperparameters. Default: `Ld=28`, `rep=1` (no insertion offsets possible); larger `Ld` may be set only **before** the real experiment begins.

The original observation schedule is retained: five CA iterations; 2x2 max pooling after each; all eight bitplanes and all temporal observations concatenated. Identical feature width for AI, identity, leak, linear and random nonlinear CA: `8*T*(Ld/pool)^2`, or 7,840 features at the defaults.

The readout is a standardised linear model: primary uses `RidgeClassifier`, validation-selecting alpha from `[0.1, 10]` for all reservoir candidates/controls. A higher-cost multinomial logistic-regression linear readout is available via `--readout logreg` with `C in [0.1, 1.0]` and must use its own new output directory. All normalisation is **fit on the training partition only**. Raw-pixel logistic regression (`C in [0.1, 1.0]`) is an always-on baseline; optional sklearn MLP (1024,512,128) and PyTorch LeNet-style CNN are validation-selected under the same train/validation/test split.

The validation grid is written before any test representations are generated. The selected hyperparameters and an explicit test-evaluation plan are saved and hashed; only then are test predictions produced. Figure F1 uses validation scores only; Figures F2–F3 use one held-out accuracy per prespecified selection/paired comparator per run. The test set is never used to choose the winner or adjust the configurations.

## Controls

- **Identity:** `X(t+1)=X(t)`; the same temporal feature slots and max-pooling are retained.
- **Leak-only:** `X(t+1)=(1-lambda)X(t)`; the exact input-retention mechanism.
- **Linear-state spatial control:** `X(t+1)=(1-lambda)X(t)+lambda*(Wa*Na-Wi*Ni)/(Wa*area_a+Wi*area_i)`; the state update is linear, while downstream max pooling is intentionally identical across models.
- **Generic nonlinear CA:** a fixed seeded, zero-mean signed random circular-convolution stencil with radius `max(Ra,Ri)`, thresholded and relaxed with the original lambda. Random kernels are fixed across train/validation/test, not selected for test performance.
- **Original AI:** source-faithful unnormalised nested Moore sums and strict threshold `(B>0)`.

The generic nonlinear CA does not perfectly match every structural degree of freedom of the AI stencil; it is a mechanistic comparator rather than a proof of universal architecture superiority.

## Primary statistical reporting

Across five separately sampled runs, report the paired difference in test accuracy between validation-selected *non-nested* AI and each **same-configuration, same-readout-penalty** control; alongside the mean and run-resampling bootstrap 95% interval. Also report each validation-selected model family's held-out accuracy, the complete validation landscape and the measured nonlinear-branch activity fraction. Error intervals are over runs/splits/projections; the image pools may overlap across runs, so they are not independent-image confidence intervals. Five runs give limited precision; any effect with an interval spanning zero must remain inconclusive.

Scientific outcomes are **not predetermined**. If AI does not exceed matched controls, this is valid evidence that preprocessing, retention or a generic nonlinear transformation explains the observed task performance. Do not hide a negative result, search the test set for better settings, or interpret branch activity alone as a computational advantage.

## Outputs and integrity

`DESIGN_LOCK.json` (protocol, code SHA); `DATASET_LOCK.json` (data hashes); per-run `SPLIT_LOCK.json`, `split_indices.npz`, `validation_grid.csv`, `SELECTION_LOCK.json`, `TEST_PLAN_LOCK.json`, `test_scores.csv`, `test_predictions.npz`, and `TEST_COMPLETE.json`. `r105_verify.py` independently recomputes every saved test score from predictions and checks the selection/plan hashes; `r105_plot.py` generates PDF/PNG figures and CSV summaries after verification. Interrupted runs are never overwritten silently; `--resume-incomplete` archives the partial folder before a frozen deterministic replay.

The optional multi-sample-size figure is generated **only from separately completed, verified, real-MNIST runs**. Do not use the synthetic smoke results for manuscript figures, parameter selection or scientific claims.
