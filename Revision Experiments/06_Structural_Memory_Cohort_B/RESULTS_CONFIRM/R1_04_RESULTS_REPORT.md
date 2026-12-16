# XMEM-R1-04 — independent-seed confirmation of configuration-matched complexity and memory

**Status: completed fresh simulation; no changes to the frozen R1-03 mathematical or measurement engine.**

## Frozen design and actual samples

- Exactly 96 prespecified configurations: two families × six tuning values × eight spatial geometries.
- **Only three randomness fields changed:** 10 new input-mask seeds; an independent input-projection base seed; an independent autonomous initial-pattern seed.
- Twenty-four new autonomous calibration lattices per configuration (2,304 total) and ten new memory-projection seeds per configuration (960 evaluations).
- The exact same 32 five-bit sequences, four held-out folds, ridge readout, feature dimension, CA rules, spatial weights, precision-based DNOS and three-codec DPC definition are retained.
- Results are aggregated at **full configuration** level; DPC ensemble counts are NOT duplicated as independent episode-level observations.

## Primary confirmation (prespecified four tests)

| Family | Measure | R1-03 rho | R1-04 rho | R1-04 geom.-cluster 95% CI | R1-04 joint-resampling 95% interval | R1-04 exact 8! p | R1-04 Holm (4) p |
|---|---|---:|---:|---|---|---:|---:|
| sigmoid | DNOS_p7 | +0.831 | +0.806 | [+0.331, +0.952] | [+0.246, +0.940] | 0.00387 | 0.01161 |
| sigmoid | DPC_three_codec | +0.767 | +0.861 | [+0.433, +0.953] | [+0.413, +0.951] | 0.00060 | 0.00238 |
| step | DNOS_p7 | +0.512 | +0.552 | [-0.163, +0.746] | [-0.252, +0.762] | 0.01399 | 0.02798 |
| step | DPC_three_codec | +0.603 | +0.609 | [+0.026, +0.704] | [+0.074, +0.747] | 0.02163 | 0.02798 |

The same-positive-sign criterion is met for all four comparisons. Statistical significance is described rather than used to selectively exclude discordant effects.

## Within-geometry changes across tuning

| Family | Metric | R1-03 within-geometry rho | R1-04 within-geometry rho | R1-04 exact 6! p |
|---|---|---:|---:|---:|
| sigmoid | DNOS_p7 | +0.559 | +0.559 | 0.01250 |
| sigmoid | DPC_three_codec | +0.540 | +0.628 | 0.00139 |
| step | DNOS_p7 | +0.024 | +0.131 | 0.71250 |
| step | DPC_three_codec | -0.258 | -0.314 | 0.32083 |

## Seed-to-seed stability of the config-level associations

Each seed-specific association uses one measured memory score per configuration; the structural calibration ensemble is kept at configuration level.

| Family | Metric | 10-seed median rho | Min..max rho | 2.5..97.5% seed quantiles (descriptive, NOT CI) |
|---|---|---:|---|---|
| sigmoid | DNOS_p7 | +0.756 | [+0.681, +0.833] | [+0.682, +0.818] |
| sigmoid | DPC_three_codec | +0.793 | [+0.673, +0.883] | [+0.688, +0.880] |
| step | DNOS_p7 | +0.532 | [+0.328, +0.707] | [+0.336, +0.689] |
| step | DPC_three_codec | +0.566 | [+0.370, +0.731] | [+0.390, +0.724] |

## DPC definition sensitivity

The primary analysis **retains** family-wide min/max normalisation, 100 occupied bins, 24 calibration patterns and the mean of gzip, lzma and zlib, applied to a three-channel uint8 raster. Alternatives only test robustness; they are not used to choose a stronger primary result.

| Variant | Sigmoid rho | Step rho |
|---|---:|---:|
| rgb_three_family_b100 | +0.861 | +0.609 |
| rgb_gzip_family_b100 | +0.872 | +0.605 |
| rgb_lzma_family_b100 | +0.834 | +0.601 |
| rgb_zlib_family_b100 | +0.855 | +0.618 |
| rgb_three_family_b50 | +0.853 | +0.589 |
| rgb_three_family_b200 | +0.855 | +0.651 |
| rgb_three_combined_b100 | +0.861 | +0.596 |
| rgb_three_ref_R1_03_b100 | +0.848 | +0.605 |
| rgb_three_trim_1_99_b100 | +0.846 | +0.666 |
| grayscale_three_family_b100 | +0.849 | +0.614 |
| rgb_four_codec_family_b100 | +0.864 | +0.616 |

## Interpretation and limits

1. The analysis is a **fresh independent-random-stream confirmation** of R1-03 and not a reconstruction of original X-bit Figures 6 and 7.
2. The same 96 design points and 32 input sequences are shared with R1-03. Replication of random conditions does not independently sample an entirely new geometry population, nor establish a causal complexity-to-memory mechanism.
3. The main 95% intervals resample geometry profiles (8 clusters); additional intervals jointly perturb all eight geometry profiles, memory-seed streams and 24 autonomous pattern indices, while fixing DPC normalisation ranges to the new cohort.
4. DPC is pool-sensitive. Moving from family-specific to pooled or reference-derived bounds can alter occupied-bin counts. The sensitivity table explicitly discloses whether associations remain in the same direction and approximate magnitude.
5. Sigmoid gain and logistic–step relaxation are different interventions. Within-geometry tuning effects should be interpreted separately from differences across geometries at fixed tuning.
6. Successful raw-array verification is a computational reproducibility check, not a mathematical theorem about complex-state computational capacity or edge of chaos.
7. The same fixed-projection, exact-overwrite task correction and 24×24 lattice introduced by R1-03 are retained; neither study validates the historical injector.

## Data outputs

- `R1_04_PREDECLARED_DESIGN.json`: frozen plan and source checksum, created before simulator invocation.
- `PROTOCOL.json` and `raw_*.npz`: complete original-mechanism R1-03 engine records for new streams.
- `R1_04_VERIFY_RECEIPT.json`: independent raw-array arithmetic replay and checksum receipt.
- `R1_04_PRIMARY_COMPARISON.csv`: replication versus reference statistics.
- `R1_04_SEED_STABILITY.csv`: distribution across 10 independent mask seeds.
- `R1_04_HIERARCHICAL_INTERVALS.csv`: geometry + seed + calibration-pattern resampling intervals.
- `R1_04_DPC_SENSITIVITY.csv` and `R1_04_ADDITIONAL_COMPRESSION.csv`: descriptive codec/pooling/binning stress tests.

## Manuscript use

Report the replicated configuration-level association with its family-specific distinctions. Do not treat DPC as an intrinsic system-independent scalar or a direct formal capacity estimate, and do not claim equivalence to the original X-bit experiment.
