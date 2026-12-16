# Paper II — full-grid corrected X-bit Figure 6 analysis (2026-11-16)

This package analyses the user-supplied `Figure6_WIDE_Analysis.zip` from the completed Windows experiment.

## Main outputs
- `output/Figure6_Wide_FP64_Main.pdf` and `.png`: suggested replacement Figure 6.
- `output/Figure6_Wide_Geometry_Heterogeneity.pdf` and `.png`: companion geometry-distribution diagnostic.
- `output/Figure6_Wide_Analysis_Report.md`: scientific results and limitations.
- `output/Figure6_Wide_Manuscript_Insert.tex`: standalone suggested Figure 6 caption, Results paragraph, and Methods paragraph (the original main paper is not modified).
- `output/Response_to_Reviewer2_Figure6_Wide.md`: draft reviewer response restricted to Figure 6.
- `output/Figure6_Wide_Conditions_with_Uncertainty.csv`: 168 conditions with geometry-profile and seed-only bootstrap ranges and SD/quantiles.
- `output/Figure6_Wide_Geometry_Profiles.csv`: all 900 family-specific profiles.
- `output/Figure6_Wide_Seed_Means.csv`: per-seed means for all 168 conditions.
- `output/Figure6_Wide_Analysis_Summary.json`: machine-readable audit/provenance summary.

## Reproduce analysis

```bash
python -m pip install numpy pandas matplotlib
OPENBLAS_NUM_THREADS=1 python analyze_figure6_wide.py
```

The analysis reads `input/figure6_exhaustive_results.csv`, verifies exactly 756,000 complete records and matches all 168 provided tuning means; it does not rerun any CA simulation. Bootstrap resampling is deterministic (seed 20261116, 6,000 resamples).

This is a complete **documented admissible spatial/weight survey** with a *reconstructed* family-specific tuning grid and corrected input/scoring. It is **not** an exact replay of the historical downstream `W_d` scorer. Figure 7 of the manuscript still uses `W_d` and needs explicit historical labelling or consistent regeneration. Figure 2 uncertainty remains a separate issue.

The ZIP does not contain the Windows SQLite database with packed predictions; hence independent per-bit replay cannot be performed from it. The exported scores, grid hash and source hashes were checked.
