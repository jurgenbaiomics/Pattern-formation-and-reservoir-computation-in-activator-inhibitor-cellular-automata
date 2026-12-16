# XMEM–R1–03 — Fresh, matched DNOS/DPC versus X-bit memory experiment

## Purpose

A genuinely new dataset that pairs the **same complete model configuration**
`(activation family, tuning, Ra, Ri, Wa, Wi)` with:

1. **DNOS** on 24 independent autonomous final-state lattices per configuration;
2. **DPC** on that same ensemble, with a single frozen normalization pool per
   activation family and compressor; and
3. **Held-out five-bit memory accuracy** from five independent spatial-projection seeds
   per configuration. Every one of the 32 five-bit sequences is assessed on a held-out
   fold once per seed. A separate immediate-decoding probe checks input decodability.

Unlike the original exploratory sweep, these observables are **actually joined on
complete parameter keys** and the DPC ensemble is correctly treated as a single
configuration-level measurement. The script does not manufacture one independent DPC
observation per episode.

**Important:** This is a NEW corrected experimental protocol and is **not** a rerun of
Figures 6 or 7. In particular, the supplied historical X-bit C++ files contain an
input-write defect; the new experiment uses an explicit bit overwrite and a fixed
input-to-site projection per seed (as is usual for a reservoir's input weights).
The historical C++ used a newly shuffled projection at each write. See
`SCIENTIFIC_PROTOCOL.md` for why this change was needed.

## Files

- `fresh_xmem.py` — generate both activation families, compute calibration
  complexity and cross-validated memory, correlations and plots.
- `verify_results.py` — recompute **every** DNOS, compression ratio, memory
  readout and correlation from saved raw arrays; does not simulate the CA.
- `test_fresh_xmem.py` — 13 source/formula, encoding, precision and split tests.
- `XMEM_R1_03_RESULTS_NOTEBOOK.ipynb` — inspect and plot packaged results interactively.
- `RUN_WINDOWS.ps1` — Windows PowerShell commands with non-destructive output directory.
- `SCIENTIFIC_PROTOCOL.md` — scientific design and limits.
- `REVIEWER1_POINT2_PROPOSED_TEXT.md` — optional cautious response wording.
- `_original/` — original supplied C++ source files for source audit (not executed by this package).
- `RESULTS_FULL/` — **actual fresh results** generated in this environment:
  - `PROTOCOL.json` — fixed parameter design, environment and original C++ hashes;
  - `fresh_5_bit_20_dist_32.txt` — regenerated authentic-format X-bit tokens;
  - `raw_autonomous_states.npz` — ALL 2,304 final pattern states;
  - `raw_memory_features.npz` — ALL 480 seeded feature arrays for delayed and immediate tasks;
  - `configuration_results.csv` — exactly **96 paired configuration rows**;
  - `compression_per_pattern.csv` — **2,304** calibrated pattern rows;
  - `memory_per_seed.csv` — **480** independent projection-seed rows;
  - `correlation_results.csv` — conditional, exact-profile permutation and bootstrap statistics;
  - `VERIFY_RECEIPT.json` — complete raw-data replay PASS;
  - `RESULTS_REPORT.md` and plots as PNG/vector PDF.

## Run on your Windows/Conda workstation

Extract the ZIP anywhere, open **PowerShell** in the extracted folder:

```powershell
conda activate ucl
python -m pip install -r requirements.txt
python -m unittest -v test_fresh_xmem.py
python fresh_xmem.py --out RESULTS_WINDOWS --sources _original
python verify_results.py --out RESULTS_WINDOWS
jupyter lab XMEM_R1_03_RESULTS_NOTEBOOK.ipynb
```

This writes only to `RESULTS_WINDOWS`, leaving the distributed `RESULTS_FULL` and all
existing Paper 2 code/data untouched. The notebook has a single path cell to set
`RESULTS_FULL` versus `RESULTS_WINDOWS`.

To **audit the packaged data without running a simulation**, use:

```powershell
python verify_results.py --out RESULTS_FULL
```

The result replayer uses `pandas.read_csv(float_precision="round_trip")` because a
normal CSV float-parser can change a compression ratio by one ULP; a value sitting
exactly on a DPC bin boundary would otherwise be assigned to the wrong bin.

## Results summary (fresh protocol)

| Family | DNOS within-tuning Spearman | DPC within-tuning Spearman | Holm-adjusted exact geometry-profile p (DNOS; DPC) |
|---|---:|---:|---:|
| Sigmoid | +0.831 | +0.767 | 0.0149; 0.0149 |
| Logistic–step | +0.512 | +0.603 | 0.0333; 0.0333 |

The null model permutes entire **geometry profiles** consistently across all six tuning
levels (8! = 40,320 exact permutations), not individual pseudo-independent rows.
The four primary tests (two metrics × two activation families) are Holm adjusted.
Cluster bootstrap intervals and the distinct within-geometry tests are in `RESULTS_REPORT.md`.

Mean held-out long-delay bit accuracy across the 48 configurations per family:
**sigmoid 0.582; logistic–step 0.568** (balanced chance = 0.500).
The independent immediate-bit input-decoding control averaged **0.918; 0.970**.

These are **exploratory, not causal or universally transferable results**. In particular,
for logistic–step, within-geometry evidence across tuning values is weak; the positive
conditional association is primarily between spatial geometries. Both DNOS and DPC depend
on frozen observational conventions and the measured system; neither is a direct formal
information-processing-capacity estimate.

## Original source correspondence and intentional deviations

- C++ `cellular_automata` equations are implemented mathematically as nested periodic
  square Moore-neighbourhood sums (including central cell). Sigmoid uses
  `expit(Theta*(Wa*Sa-Wi*Si))`, logistic–step uses
  `(1-lambda)*x + lambda * 1[Wa*Sa-Wi*Si > 0]`.
- Historic task tokens follow `5_bit_20_dist_32`, with **19** distractor rows before
  cue (the archive's *20* name counts its convention, not literal pre-cue rows).
- New memory test: 24×24 lattice, two autonomous updates after each token,
  exact binary overwriting, **one fixed seeded input projection**, episode reset,
  64-dimension mean pooled states and fixed Ridge(alpha=10.0).
- Autonomous DNOS uses original calculation notebook's `p=7` exact expression,
  *not* the 100-bin definition in some figure captions; a 100-bin sensitivity is reported.
- DPC uses the original compressor set (gzip, lzma, zlib) but a **standardised 8-bit
  grayscale RGB raster**, not the original Matplotlib PNG color-mapping. Compression
  comparisons are therefore meaningful *within this fresh protocol* and are not numerical
  reproductions of the original DPC values.
- The spatial sums are float64 SciPy `uniform_filter` results times window area;
  the historical C++ accumulates some intermediate sums as float32. Threshold ties can
  differ at machine precision; the equations and periodic geometry have unit tests.

**Review scope:** This answers the *feasibility of directly pairing complexity with
memory* and supplies a fully reproducible new finite experiment. It neither repairs the
historical figures nor resolves Reviewer 1's separate MNIST-validation and matched-control
requests.
