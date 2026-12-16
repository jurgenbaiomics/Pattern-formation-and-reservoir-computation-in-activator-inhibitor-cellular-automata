# XMEM-R1-03 — New paired complexity–memory experiment

**Status: FRESH EXPERIMENT, not a recreation of original Figures 6–7.**

## What was run
- 96 complete `(family, tuning, Ra, Ri, Wa, Wi)` configurations: {'sigmoid': 48, 'step': 48}
- 24 independent seeded, autonomous final-state patterns per configuration (sigmoid 60 steps; logistic–step 30), as the structural calibration ensemble.
- 10 independent **write-mask** seeds, all 32 authentic 5-bit input sequences and 4 disjoint sequence folds per configuration.
- Lattice 24×24, 2 CA updates per token, 0.4 injection fraction, fixed seeded spatial projection and exact binary input overwriting; spatial mean pool to 64 dimensions; fixed ridge α=10.
- The original 4-bit tokens and timeline (5 signal, 19 distractor, cue, 5 recall) are preserved. Episodes reset between sequences; historical stream processing did not reset.
- `DNOS_p7` uses the original calculation notebook's round(10^7 * normalised_state, 7); `DNOS_bin100` is a *different* 100-bin discretisation sensitivity.
- `DPC_three_codec`: mean occupied-bin counts for gzip, lzma and zlib (each globally normalised over all config×replicate compression ratios **within its own family**; 100 bins). The quantised 8-bit RGB byte representation is explicitly standardised; it is **not** the exact historical image-rendering path.
- Total across all configurations: 88,614/153,600 held-out bit predictions correct (this pooled total has correlated inputs and is not an independent-trial confidence interval).
- Runtime (including analysis): 42.1 seconds.

## Primary matched, configuration-level associations

The following Spearman associations are exploratory. The conditional tests de-mean both variables within tuning values (or, separately, within geometries). The four prespecified primary metric × family tests are Holm-adjusted jointly. The preferred exact test permutes whole geometry profiles consistently across all six tuning values (8! assignments), respecting shared geometry identities. The complementary exact test permutes whole tuning profiles consistently across all eight geometries (6! assignments). This is not an intervention or proof of DNOS/DPC causally determining recall.

| Family | Metric | Marginal rho | Within-tuning rho | 95% cluster bootstrap CI | Exact geom.-cluster p | Holm 4-test p | Within-geometry rho | Exact tuning-cluster p |
|:--|:--|--:|--:|:--|--:|--:|--:|--:|
| sigmoid | DNOS_p7 | 0.881 | 0.806 | [0.331, 0.952] | 0.004 | 0.012 | 0.559 | 0.013 |
| sigmoid | DPC_three_codec | 0.913 | 0.861 | [0.433, 0.953] | 0.001 | 0.002 | 0.628 | 0.001 |
| step | DNOS_p7 | 0.539 | 0.552 | [-0.163, 0.746] | 0.014 | 0.028 | 0.131 | 0.713 |
| step | DPC_three_codec | 0.569 | 0.609 | [0.026, 0.704] | 0.022 | 0.028 | -0.314 | 0.321 |

## Immediate-bit decoding (positive control)

The same independently held-out readout protocol is applied immediately after each of the five signal-bit injections. This is NOT a memory test and is not used to select configurations. It checks whether the encoding/readout pipeline can decode recently written bits before 19 distractors intervene.

| Family | Mean immediate accuracy | Mean delayed accuracy |
|:--|--:|--:|
| sigmoid | 0.918 | 0.580 |
| step | 0.971 | 0.573 |

## Descriptive memory ranges by family

| Family | Lowest configuration accuracy | Median configuration accuracy | Highest configuration accuracy |
|:--|--:|--:|--:|
| sigmoid | 0.500 | 0.618 | 0.680 |
| step | 0.486 | 0.585 | 0.668 |

## Interpretive safeguards

1. These are **fresh corrected-injection results**. They do not validate, overwrite, or explain away the historical X-bit injection defect or the published curves.
2. DNOS and DPC come from independent *autonomous* terminal states; memory is evaluated with input-driven trajectories. Full nominal parameter configurations are identical, but the trajectories and observation protocols necessarily differ. This is a deliberate test of cross-protocol predictive usefulness, not a claim they measure the same trajectory.
3. DPC is a **configuration-level ensemble metric**. Replicating it down rows and correlating it against per-episode memory would produce pseudoreplication; this study aggregates memory to the configuration level before correlating.
4. The same 32 binary sequences recur across seeds, while injection masks change; seed-to-seed differences measure mask sensitivity, not independent draws from all possible tasks. Four-fold held-out evaluation separates sequences in every readout fit.
5. This parameter grid is prespecified and finite; it supports exploratory association in this new benchmark, **not** a universal monotonic law or an experimentally established edge of chaos.
6. C++ uses sequential float accumulators; the SciPy engine uses float64 uniform sums. The lattice update and periodic geometry are mathematically the same, but floating-point trajectories are not bitwise identical near threshold decisions.
7. The measured DPC depends on the frozen cross-configuration compression pool, the observation rasterisation and bin count. Values are not inherently substrate-independent.
8. Unlike the historical C++ random_shuffle on every write, this NEW benchmark holds one seeded input-to-site projection fixed across tokens and episodes. Without a stable projection, '0100' and '1000' have exchangeable random spatial encodings and even immediate decoding can fail. This is a deliberate causal identifiability repair, NOT a historical replication.
9. The 24×24 lattice, exact-overwrite injection, fixed projection, 2 updates per input, pooled features, episode reset and ridge readout are declared new experimental settings; they do not replicate historical procedural choices.

## Provenance and raw outputs

`PROTOCOL.json` is a fixed design declaration; `raw_autonomous_states.npz` stores all final lattices; `raw_memory_features.npz` stores all readout observations and fold labels. `compression_per_pattern.csv` stores every unnormalised compressor ratio and state-occupancy measurement. `configuration_results.csv` has exactly one row per configuration with paired memory and complexity results. `memory_per_seed.csv` retains the independent write-mask seed dimension. `correlation_results.csv` includes marginal and conditional associations.

## Recommended manuscript use

Report the observed direction, magnitude and uncertainty of the fresh associations **only after** separately reviewing code and design choices. No claim that more complex patterns necessarily produce better memory is justified unless supported by these measured pairings. If no robust association is found, report that result and retain DNOS/DPC as *descriptive* diagnostics rather than validated memory predictors.
