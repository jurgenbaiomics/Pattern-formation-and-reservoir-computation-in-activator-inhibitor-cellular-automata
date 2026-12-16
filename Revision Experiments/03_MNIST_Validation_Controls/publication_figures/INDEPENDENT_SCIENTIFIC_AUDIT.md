# MNIST-R1-05 — independent scientific audit of uploaded evidence

Date: 13 November 2026. Evidence: `R105_OFFICIAL_MNIST_EVIDENCE.zip`.

## Scope and result

**240 archive-level checks passed; zero discrepancies.** The independent checks recomputed means, standard deviations, paired differences and the precise 8,000-resample supplementary control intervals from the five run-level test-score CSVs, matched validation-selected entries to the selection locks, confirmed all five recorded validation maxima, checked that the primary matched controls use the selected activator-inhibitor geometry, ridge penalty and feature dimension, checked the S3 validation/activity table and verified the 15 exported source-input SHA-256 hashes.

The separately supplied verifier reported `PASS`, `OFFICIAL_MNIST`, five independent runs, 360 validation-grid entries, 65 selected or prespecified test evaluations, and full reconstruction of those scores from stored predictions. **The compact upload itself omits the raw predictions, the original dataset and the full frozen source code.** Consequently our archive audit confirms the internal consistency of the exported records and checks the verifier's receipts, but does *not* independently reconstruct prediction metrics, establish the original MNIST provenance without trusting the saved verifier, rerun training, or independently reimplement the algorithm.

## Frozen experimental protocol

- 5 seeded runs; each used 1,000 official training-pool images, 300 training-pool validation images, 500 official-test-pool images.
- 28 × 28 CA lattice, eight MSB-to-LSB bit-planes, single embedding (`rep=1`), five CA iterations and 2 × 2 pooling; 7,840 readout features.
- Two nested and six non-nested prespecified CA configurations; ridge readout penalty selected on validation from {0.1, 10}.
- Per-run validation-only selection frozen in `SELECTION_LOCK.json`. Test scores are restricted to nine selected method families and four prespecified controls, giving 13 per run and 65 in total.
- Non-nested CA selected A5, A5, A6, A6, A6 across the five runs; nested CA showed zero training-trajectory positive-branch events.
- Caution: with lattice side equal to input side (28), the possibility of nontrivial spatial translations must be verified in the complete frozen implementation; do not assert variable embedding offsets solely from the design note.

## Independently recomputed selected-family test accuracies

| Method | Mean accuracy (%) | Descriptive 95% interval (%) |
|---|---:|---:|
| Non-nested activator-inhibitor CA | 85.32 | 84.00–86.64 |
| Generic nonlinear CA, validation selected | 86.96 | 84.16–89.52 |
| Linear-state evolution + pooling, validation selected | 81.84 | 79.96–83.24 |
| Leak-only, validation selected | 70.24 | 69.12–71.92 |
| Nested activator-inhibitor CA | 49.88 | 48.12–51.80 |
| Raw-pixel logistic regression | 87.72 | 86.64–88.76 |
| Raw-pixel MLP | 89.80 | 88.64–90.88 |
| LeNet-style CNN | 92.96 | 92.32–93.64 |

These independently selected model-family scores are distinct from *paired same-configuration mechanistic effects*. For instance, the selected leak-only mean (70.24%) must not be compared to the selected AI as though it were the matched control at the AI geometry; that matched leak-only score is 43.12%.

## Independently recomputed matched effects

| Selected CA minus prespecified matched control | CA mean (%) | Control mean (%) | Paired difference (pp) | Descriptive 95% interval (pp) |
|---|---:|---:|---:|---:|
| Leak-only (primary) | 85.32 | 43.12 | +42.20 | +36.00 to +48.20 |
| Linear-state evolution, retains nonlinear pooling (secondary) | 85.32 | 69.36 | +15.96 | +14.36 to +17.36 |
| Generic nonlinear CA (secondary) | 85.32 | 84.36 | +0.96 | −1.92 to +3.84 |

The first two differences are substantial within this frozen benchmark. The last difference is small, with a descriptive interval crossing zero: the evidence does not establish that the specific activator-inhibitor mechanism outperforms a different nonlinear CA.

## Claims that are supported

1. Historical Figures 8–9 contain test-selected performance envelopes and require explicit exploratory qualification.
2. R1-05 is a separately frozen official-MNIST evaluation, as documented by the stored verifier and selection locks, with validation-based model selection and no test-set winner search recorded.
3. At fixed geometry, readout penalty, feature width and observation schedule, the selected non-nested activator-inhibitor CA exceeds leak-only and the specified linear-state spatial evolution on average.
4. A generic nonlinear CA is a strong comparator; any distinctive advantage of the specific activator-inhibitor rule is unresolved.
5. Conventional raw-pixel MLP and CNN achieve higher mean accuracy. The contribution is functional readout and the role of spatial nonlinear updating, not a leading image-classification benchmark.

## Remaining qualifications for submission

- Five seeded-run percentile intervals are descriptive and have limited precision; do not convert them into claims of robust population significance.
- The archive-level auditor used stored CSVs and hashes; it did not independently rerun the original predictor on raw MNIST arrays. The source verifier's full reconstruction claim is reported, not externally reproduced here.
- Model families can share the official test pool across runs; the run-bootstrap intervals are not 2,500 independent-image confidence intervals.
- The linear control retains nonlinear max-pooling and is not a completely linear network; the random nonlinear CA is not an exact parameter-count match.
- Verify the possible input-placement-offset degeneracy at Ld=28 before making a substantive randomness claim.
- Current public DOI 10.5281/zenodo.19458106 was previously documented for historical data. It should not be described as containing R1-03, R1-04 or R1-05 unless the new release is actually deposited.
- The main LaTeX PDF builds in this package with undefined literature citations because `mybibliography.bib` was not included. It is a *layout proof*, not a submission-ready PDF.

## Deliverables

- Integrated main `.tex` (new §3.2 Results, §5.3 Methods, Discussion, qualified availability statements).
- Full integrated SI `.tex` / PDF with existing S1–S4 plus new figures S5–S7 and tables S4–S6.
- New result/Methods snippets, source diff, checked plots, evidence tables, reviewer response draft.

