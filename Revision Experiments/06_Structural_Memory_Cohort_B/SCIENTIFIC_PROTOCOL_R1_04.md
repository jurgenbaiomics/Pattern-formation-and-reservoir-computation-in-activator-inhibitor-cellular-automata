# XMEM-R1-04 — Frozen independent-seed confirmation protocol

## Scientific question

Do the configuration-matched associations found in XMEM-R1-03 between (i) precision-resolved lattice state-value diversity (DNOS), (ii) ensemble compression-bin diversity (DPC), and (iii) out-of-fold X-bit delayed recall remain detectable under independent initial-pattern and input-projection random streams?

This is a **new independent-seed confirmation** of the corrected R1-03 task, **not a reproduction** of historical Figure 6 or Figure 7, and not a causal identification study.

## Locked design (before the new simulator was run)

- Exactly **96** configurations: 8 prespecified `(Ra,Ri,Wa,Wi)` geometries × 6 prespecified tuning values × 2 activation families. All IDs, numerical parameters and ordering are asserted identical to R1-03.
- Freeze SHA256 of computational core: `55e072328ab8c501a302e357b58eaae8b3cdfcd8b4f4fbab419d73373a3d2543`.
- Only three fields changed relative to the old `Protocol` dataclass: independent `autonomous_seed=940217`, independent `input_mask_seed=830101`, and ten **nonoverlapping** memory-seed IDs `(2201,2203,2207,2213,2221,2237,2243,2251,2267,2281)`.
- Existing memory seed IDs were `(1101,1103,1109,1117,1123)`.
- Same 24 new autonomous final-state patterns per configuration; initial patterns paired across configs. Same 32 five-bit sequences and four disjoint held-out readout folds for all configurations. Different mask random streams, but fixed mask within each seed across tokens and episodes.
- Same `DNOS_p7`, plus `DNOS_bin100` secondary; same three-codec `DPC_three_codec` defined as the mean of 100-bin occupied compression-ratio counts for gzip/lzma/zlib, with each codec globally normalised **within the relevant activation family**.
- Same 24×24 lattice, 2 updates per token, exact overwrite input correction, 40% selected sites, 3×3 spatial mean pooling to 64 features, ridge alpha=10, 19 distractors, separate held-out readout.
- Numerical engine uses SciPy periodic spatial sums and float64; this is mathematically equivalent to the original CA equations but not bitwise C++ float32 reproduction.

## Prespecified confirmatory tests

Four primary tests (two metrics × two families): configuration-level Spearman correlations with both outcome and metric **de-meaned within each tuning value**. The exact two-sided null permutes whole spatial-geometry profiles identically across all six tuning values (`8! = 40320` assignments). Four p-values adjusted with Holm's method, preserving the previously frozen approach. Primary replication checks direction and geometry-cluster intervals; do not select whichever endpoint becomes significant.

The *distinct* within-geometry tuning association is secondary and uses `6! = 720` exact permutations of whole tuning profiles across all eight spatial geometries. Significance in one analysis does not imply significance in the other.

### Uncertainty

- **Primary**: unchanged R1-03 2,000-draw geometry-cluster bootstrap, resampling the eight complete geometry profiles.
- **Complementary sensitivity**: 1,200 hierarchical draws, resampling (i) eight geometry profiles, (ii) the ten **shared** projection-seed IDs, and (iii) the 24 **shared** autonomous initial-condition replicate IDs. DPC min/max normalisation bounds remain **fixed** at the observed new cohort values.
- **Per-seed sensitivity**: one correlation per independent mask seed and metric. The seed distribution is **not** a confidence interval over spatial geometries.

All intervals are conditional on the narrow prespecified geometry design and the chosen measurement protocol.

### DPC sensitivity, descriptive only

Without changing the primary outcome/statistic, compare:

1. Each of gzip, lzma and zlib individually; their frozen three-codec average; optional fourth `bz2`.
2. Family-wide min/max, entire two-family min/max, independent R1-03 reference-family min/max, 1st–99th percentile-trimmed family ranges.
3. Uniform 50, 100 and 200 bins.
4. Three-channel uint8 raster vs single-channel uint8 grayscale raster.

Compute descriptive effect sizes for each variant. Do not treat alternatives as additional confirmatory significance tests or choose the strongest post hoc. Absolute DPC values remain normalisation- and codec-dependent.

## Potential threats to inference

- R1-04 changes only random streams, not the finite eight-geometry design; it **does not independently sample a new population of geometries**.
- DNOS and DPC come from independent **autonomous terminal-state ensembles** rather than from the same input-driven trajectories used to train the recall readouts. Matching is at the *complete parameter key*, not the individual trajectory.
- The same 32 task bit patterns are used across runs, so the new independent samples concern spatial input projections and initial states rather than new target sequences.
- The block-permutation tests assume whole geometry profiles are exchangeable under the chosen null. Geometry-cluster bootstrap with just eight units has limited finite-sample coverage.
- Correlation does not establish DNOS/DPC causing task performance or prove a dynamical critical regime.
- The new corrected fixed-projection X-bit task does not retroactively validate original Figure 6/7 scores, whose historical injector still requires separate provenance assessment.
- MNIST held-out validation and mechanistic control comparisons are separate Reviewer 1 deliverables.

## Verification

1. `run04.py --check-only`: identical complete configurations, frozen original core checksum, and exactly three changed randomness fields.
2. `run_core_tests.py` and `test04.py`: original formula, task and protocol tests + new seed and freeze tests.
3. `run04.py --out RESULTS_PC`: 96 configs, 2,304 raw final states, 960 readout feature sets.
4. `verify04.py --out RESULTS_PC`: reproduce every DNOS, every codec value, every held-out bit accuracy, every ensemble DPC value and every primary correlation from saved raw arrays, without CA simulation.
5. `analyze04.py --out RESULTS_PC`: frozen vs new effect sizes, cluster + hierarchical intervals, 10-seed stability, DPC sensitivities and paper-ready figures.

The run's `R1_04_PREDECLARED_DESIGN.json` is written **before** simulation; the immutable source hash is asserted at start and verification. All outputs and checksums are preserved in the complete ZIP.
