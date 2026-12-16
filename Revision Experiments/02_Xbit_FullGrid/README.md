# Figure 6 - exhaustive documented parameter-domain rerun

## Scope and provenance

This is a **new corrected X-bit experiment**, deliberately larger than the earlier 8-geometry sample. It is NOT the historical `Wd` scorer. The historical C++ simulator's assignment-in-conditional writing defect has been corrected by importing the independently verified `fresh_xmem.py` and `figure6_pilot.py`. The new outcome is fourfold held-out **delayed five-bit accuracy**, with 50% chance. Do not replace manuscript Figures 6/7 until the full results and their interpretation have been audited.

The documented historical X-bit domain supports `Ra=1..4`, `Ri=2..5`, `Ra<Ri`, and the full tenths coupling grid `Wa,Wi=0.1..1.0`, `Wa>Wi`: **10 radius pairs x 45 weight pairs = 450 geometries**. The original launcher with the exact sigmoid-gain and logistic-relaxation tick lists has **not** been recovered. The `figure6_grid.json` file freezes a dense, explicit reconstruction covering the documented approximate historical tuning ranges and all Fig. 7 slice values. Thus the domain is fully swept, but no claim is made of exact historical tuning-point identity. The archived sigmoid C++ source also contains an unrestricted `if (1==1)` execution guard, so its accepted command-line configurations cannot be inferred from that source alone; the documented common restrictions are used here.

### Design

| Dimension | Count / convention |
|---|---|
| Spatial/weight configurations per family | 450 |
| Sigmoid gain values | 16 from 0.75 through 30 (listed in JSON) |
| Logistic-step relaxation values | 26 from 0.1 through 1.4, finer near 0.8-1.05 (listed in JSON) |
| Historical challenges | 20/30, 20/60, 60/30, 60/60 |
| Frozen independent projection seeds | 10: 33001..33010 |
| Full row count | **756,000 evaluations** |
| Pattern/label structure | All 32 five-bit words, 4-bit tokens, 4 balanced held-out folds |
| CA implementation | Original activator-inhibitor equations, periodic Moore sums |
| CA time step protocol | 2 CA updates per token; 30/70 tokens per episode |
| Input projector | Exact four-bit overwrites, fixed seed-specific spatial mask |
| Lattice | 24x24, average-pool 3x3 -> 64 features (kept from corrected XMEM protocol) |
| Scorer | train-fold StandardScaler(float64) and Ridge(alpha=10), five held-out bit predictions per episode |
| Storage | SQLite transactions per 10-seed group; packed per-bit predictions and checksum receipt |

This matches the **documented sweep domain**, not the original experimental execution in every respect. The original unknown scorer, input-randomization flaw, uncertain actual lattice size and unavailable original launch ticks cannot be silently represented as reproduced.

## Fast Windows sequence

Extract this ZIP into a new folder alongside your previous `Figure6_Full_Run_20261115` directory, e.g.

`C:\GitHub\UCL-Research\Paper 2\code\Figure6_Exhaustive_Sweep_20261115`

Open **PowerShell** in that new folder and run:

```powershell
conda activate ucl
python -m pip install -r requirements.txt
python test_exhaustive.py
python figure6_exhaustive.py --dry-run
python figure6_exhaustive.py --out SMOKE_WIDE --max-groups 2
python verify_exhaustive.py --out SMOKE_WIDE --deep-sample 20
```

The smoke directory is **engineering-only**, with 20 evaluations. Never resume a full run into the smoke directory.

### Start the complete 756,000-trial grid, reusing prior verified data

```powershell
python figure6_exhaustive.py --out FIGURE6_WIDE_DATA --reuse-fp64 "..\Figure6_Full_Run_20261115\FIGURE6_FULL_DATA_FP64"
```

This requires the **full original FP64 result directory**, including `raw/*.npz`, `PROTOCOL_FP64.json`, `figure6_fp64_results.csv` and `PASS_FP64.json`. The lightweight ZIP you shared in chat containing only the CSV and JSON is not sufficient for verified per-bit reuse. Our audit found **3,200 exactly compatible rows** among the old 3,840. Each imported trial is checked against its original input tokens, seed mask, held-out folds and bit predictions. You can omit `--reuse-fp64` to recompute everything, but using verified data is scientifically identical and more efficient.

This new runner writes `FIGURE6_WIDE_DATA/PROTOCOL_EXHAUSTIVE.json` and `FIGURE6_WIDE_DATA/figure6_exhaustive.sqlite3` in its own directory. It does **not** write into or alter the original FP64 folder.

### Resume after interruption

```powershell
python figure6_exhaustive.py --out FIGURE6_WIDE_DATA --reuse-fp64 "..\Figure6_Full_Run_20261115\FIGURE6_FULL_DATA_FP64" --resume
```

SQLite records are committed after each at-most-10-seed group. The manifest refuses a source-code, grid, protocol or reused-source checksum change in the same output folder. Keep the source directory in place throughout the run.

### After the full sweep completes

```powershell
python verify_exhaustive.py --out FIGURE6_WIDE_DATA --deep-sample 40
python export_exhaustive.py --out FIGURE6_WIDE_DATA
```

Verify the final receipt says `PASS_COMPLETE: 756,000/756,000` with no invalid rows and that the sampled independent replays pass. The export creates:

- `figure6_exhaustive_tuning_means.csv`: small descriptive table (2 families x tuning x 4 challenges)
- `figure6_exhaustive_results.csv`: all 756,000 seeded evaluations, suitable for cluster-aware bootstrap analysis

For the first analysis here, upload the tuning means CSV, `PROTOCOL_EXHAUSTIVE.json`, `PASS_EXHAUSTIVE.json`, and the terminal output of `verify_exhaustive.py`. You can subsequently provide the full result CSV as a ZIP for independent analysis. The SQLite database itself is not needed for an initial summary.

## Interpretation rules for future Figure 6

- The 450 spatial/weight configurations form a **specified complete grid**, not 450 IID population draws.
- Repeated seeds with the same geometry/tuning/challenge share task structure and should not be treated as independent random CA universes.
- For uncertainty, use geometry-profile bootstrap or a paired geometry/seed hierarchical sensitivity analysis, with CIs described as **design-conditional**.
- Across tuning, compute means over the **same 450 geometries and the same ten projection seeds**, with four challenge conditions kept separate.
- Show 50% bitwise-chance reference, distinguish immediate from delayed accuracy, and explicitly report the horizon/write convention.
- No result here establishes a dynamical critical point without an independent order parameter.
- Figure 7's historical `Wd` maps must either be reanalysed on corrected bitwise accuracy or retained as explicitly archival and exploratory.

## Verification performed before packaging

1. Exact pooled-feature parity to `figure6_pilot.simulate` for both CA families, multiple tuning values, 20/60 horizons and both writes (including lambda=1.4, Theta=30).
2. `test_exhaustive.py` passes (450 geometries and 756,000 planned trials).
3. SQLite two-group smoke: 20/20 passes, with complete prediction-replay audit.
4. Restart smoke: no duplicate rows; 20/20 remains verified.
5. FP64 import smoke: imported an existing complete FP64 result and generated nine missing seeds, 10/10 verified without mixing scoring conventions.
6. Compact CSV export tested on the smoke dataset; no simulation of the **756,000-row** experiment was performed in this chat.
