# Independent engineering validation

The serial and parallel executables were evaluated against the same frozen input and grid using the same version of `fresh_xmem.py`, `figure6_pilot.py`, and `figure6_exhaustive.py`. The parallel wrapper imports these methods rather than changing their mathematical implementation.

| Check | Result |
|---|---|
| Serial 40 groups, 400 trials | 19.10 seconds wall time |
| Parallel 4-worker 40 groups, 400 trials | 7.31 seconds wall time |
| Short-run observed speedup | 2.61x |
| Byte-for-byte record comparison | 400/400 equal |
| Prediction-level replay | 15/15 PASS |
| Cross-run sequential -> parallel resume | 100 missing + 300 present -> 400/400 byte-identical |
| Mixed-family test (2 sigmoid, 2 step tunings) | 160/160 byte-identical |
| Parallel no-op resume | PASS without duplicates |

**Caveat:** this does not prove bitwise equivalence on all 756,000 cases, across every operating system and BLAS build. Run `test_parallel_equivalence.py` on the user's Windows environment first, then use the project's deep verification to sample after completion. Report any mismatch rather than mixing potentially divergent outputs.
