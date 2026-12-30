# Stage 02 — Formal Hypothesis Audit (`bio-hypothesis-auditor` v3.0)

- **Generated (UTC):** `2026-12-30T16:41:00.063646+00:00`
- **Severity Summary:** `BLOCKER = 0` | `MAJOR = 0` | `MINOR = 1`
- **4-Tier Verdict Counts:** `{'ROBUST': 30, 'ARTIFACT_OR_CONFOUNDED': 15, 'CONTEXT_OR_PROXY_DEPENDENT': 8, 'FRAGILE': 1}`

## Phase 0 — Hypothesis Card
- **Claim:** True-patient donor-level modeling (PyDESeq2, CLR OLS, donor-replicated L-R) eliminates pseudoreplication inflation while Harmony and scVI improve multi-batch integration over unintegrated PCA.
- **Baseline:** Naive cell-level Wilcoxon / chi-square, uncollapsed library-level donor_id (n<=29), and unintegrated 30-PC PCA.
- **Falsification:** Downgrade/block if true-patient PyDESeq2 fails donor permutation null calibration, if Harmony/scVI fail to improve scIB Total by >0.05, or if headline CLR/CCC shifts collapse across sensitivity cohorts.

## Integration Benchmark (`scIB` Raw Scores)
| Embedding | Batch Correction (40%) | Bio Conservation (60%) | Total |
|---|---:|---:|---:|
| Unintegrated PCA | 0.4238 | 0.6917 | **0.5845** |
| Harmony (CPU) | 0.5985 | **0.7003** | **0.6596** |
| scVI (RTX 5060 GPU) | **0.6147** | 0.6897 | **0.6597** |

## Donor-Label Permutation Null Calibration
| Cell Type | Method | Perms | Median FP (FDR<0.05) | Median frac(p<0.05) |
|---|---|---:|---:|---:|
| `fibroblast` | `Cell_Wilcoxon` | 50 | **9387.5** | 0.7444 |
| `fibroblast` | `TruePt_PyDESeq2` | 25 | **0.0** | 0.0359 |
| `keratinocyte` | `Cell_Wilcoxon` | 50 | **8810.0** | 0.7978 |
| `keratinocyte` | `TruePt_PyDESeq2` | 25 | **0.0** | 0.0555 |

## Human Scientific Judgment Questions
1. Should plasma-cell enrichment be reported as CONTEXT_OR_PROXY_DEPENDENT (driven partly by Caetano 38 = 72.2% plasma) rather than a universal periodontitis hallmark?
2. Given the scIB tie (scVI 0.6597 vs Harmony 0.6596), should the portfolio highlight the Batch-vs-Bio-vs-Speed trade-off rather than crowning a single 'winner'?
3. For the final Stage 03 report, should we showcase fibroblast & macrophage as primary pseudoreplication case studies alongside the keratinocyte epithelial focus of the source paper?
