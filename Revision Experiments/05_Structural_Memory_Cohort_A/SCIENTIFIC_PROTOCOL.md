# XMEM–R1–03 scientific protocol and interpretation contract

## Definitions and independence of measurements

A `configuration` is the complete tuple
`(family, family-specific gain/rate, Ra, Ri, Wa, Wi)`. The experiment uses eight spatial
configurations crossed with six tuning settings in each family, yielding **48 full
configurations per family (96 total)**. The geometry and tuning values are frozen in
`fresh_xmem.py` and serialized in `RESULTS_FULL/PROTOCOL.json`.

1. **Independent autonomous calibration ensemble:** For each configuration, start from
   the same 24 seeded random 24×24 patterns (site activation probability 0.5 and,
   conditional on activation, amplitude uniform in [0,1]); evolve 60 iterations
   for sigmoid, 30 for logistic–step, using the original update formula.
   Record final states. The initial states are paired across configurations but
   final states are distinct. No supervised label information enters the calibration.
2. **DNOS:** For each final pattern, normalise to [0,1] only if states fall outside
   [0,1], as in the manuscript's pattern-complexity notebook. The primary source
   calculation is `len(unique(around(10**7*state, 7)))`, and the reported
   configuration-level value is the mean over 24 patterns. A distinct sensitivity
   reports occupied bins among 100 uniform intervals after the same normalisation.
   These are *not* interchangeable definitions.
3. **DPC:** Normalise the same final patterns, encode as UINT8 grayscale repeated
   into RGB bytes; compute compression ratio `compressed byte length/uncompressed
   byte length` separately for gzip (fixed mtime), lzma, zlib. For each family and
   codec, compute min/max over **all 48 configurations × 24 replicates** to define
   one frozen normalisation pool. Bin each configuration's 24 ratios into 100 bins,
   counting occupied bins. Average the three integer counts (no extra per-setting
   normalization) to form `DPC_three_codec`.
4. **Memory:** Independently generate each of the 32 five-bit input sequences;
   use the archive's four-bit signal/distractor/cue tokens and 30-token timing:
   five signal writes, 19 distractor writes, one cue, five response writes.
   The spatial input projection is **one fixed permutation per seed**, shared
   across training/test sequences, steps and configurations. Exactly overwrite
   selected sites by the code bit at each write. This intentionally changes the
   original C++ behavior. Reset the entire lattice before each episode. Evolve
   the appropriate cellular automaton for two steps after every write. Use the
   64-dimension spatially mean-pooled states after response writes. Train one
   fixed ridge readout per held-out fold (alpha = 10) using only the other 24
   sequences, standardising on the training fold only. Evaluate the 8 held-out
   sequences. Four balanced folds ensure each sequence is assessed exactly once
   per seed; the same 5 seeds are paired across all configurations. Report raw
   bit accuracy, not the archive's historically baseline-adjusted `Wd` score.
5. **Positive control:** From the same trajectories, retain states immediately
   after each of the five original signal writes. Train/evaluate a separate
   readout with the identical folds to determine whether recently written bits
   are decodable before distraction. The positive control is not used to select
   hyperparameters or to reinterpret the long-delay performance target.

The autonomous calibration patterns and input-driven memory trajectories are
**not the same time series**. This is intentional and scientifically informative:
it tests whether the structural diagnostics of an unforced pattern-forming system
are associated with the computational performance of that *same parameterised
substrate* on a separate driven task. An additional input-driven complexity
measurement could test a different question; it is not silently substituted here.

## Statistical units and analysis

- DNOS is a within-pattern metric, aggregated to ONE configuration-level predictor.
- DPC is an ensemble-level metric with ONE value per configuration.
- Memory is averaged over FIVE independent input-projection seeds and FOUR
  held-out folds, giving ONE configuration-level response.
- **Never** replicate the ensemble-level DPC number 24× or 5× and claim those
  duplicates are independent samples.
- Report within-family Spearman ranks across 48 configurations and within-tuning
  de-meaned Spearman, as well as within-geometry de-meaned Spearman.
- Main conditional significance test: **exact geometry-profile permutation**.
  The same permutation of the eight geometry labels is applied at all six tuning
  levels (8! = 40,320 possibilities). This retains both tuning and repeated
  geometry structure. Four primary tests (DNOS, DPC × two families) are
  corrected together by Holm's step-down procedure. Inferences are conditional
  on exchangeability of the geometry profiles under the null.
- Secondary exact tuning-profile permutation (6! = 720) asks whether an
  association persists across tuning *within* geometry. Do not conflate it with
  the geometry-profile test.
- Exploratory 95% cluster-bootstrap intervals resample eight geometry profiles,
  carrying all six tuning conditions together. Eight clusters limit the precision
  and generality of such intervals. Neither test proves causation or predicts
  behaviour on entirely different geometry families.

## Pilot disclosure and prospectivity

A development smoke test initially inherited the historical freshly shuffled
write-mask behaviour, which made even immediate-bit decoding approximately
chance: the signals `0100` and `1000` then have exchangeable spatial
placements. **Before producing the full reported dataset**, we repaired this
identifiability problem by fixing the input map within each seeded run; the
positive control passed. We also made the exact hierarchical permutation test
more conservative than the initial within-row shuffle. The full results are thus
**fresh, reproducible exploratory evidence**, not a preregistered confirmatory
experiment and not an independent replication of historical X-bit scores.

The memory test deliberately uses the same five-bit sequences as the archive,
so test outcomes are held out at the *sequence level* within folds, while
five seeds vary the spatial input projection. The five seed scores do not
constitute five independent sets of unknown unseen binary tasks. The full
32-word universe is small and limits generalisation claims.

## Interpretation boundaries

The observations may support the proposition that DNOS and DPC are useful
**structural descriptors** when investigating memory operating regimes. They do
**not** establish that more complexity universally improves memory, that the
measures are calibrated across substrates, or that a formal edge-of-chaos
boundary was found. The original C++ injector defect and the biased historical
MNIST parameter selection are separate validation matters.

Particularly important: the logistic–step associations are largely **between
spatial geometries at fixed lambda**; within a fixed geometry, traversing lambda
does not show a robust comparable correlation. The sigmoid relation is more
stable across both conditional comparisons. Manuscript claims should reflect
this asymmetry.

**Reproduction caution:** On a different OS/NumPy/SciPy/compression-library
version, float summation near threshold and compressed byte lengths may differ
slightly. All raw arrays and a numeric replay script are included; CSV
round-trip float parsing is required for exact DPC bin-edge reconstruction.
