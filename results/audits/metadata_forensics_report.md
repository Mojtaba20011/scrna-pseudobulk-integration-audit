# Stage 01 — Metadata Forensics Report (`bio-metadata-forensics` v3.0)

- **Generated (UTC):** `2026-12-30T14:40:16.340870+00:00`
- **Dataset:** `data/raw/periodontitis_meta_atlas.h5ad` (`705,007,195` bytes, SHA-256 verified: `True`)
- **Peak RAM:** `1.759 GB` (limit `<= 10.0 GB`)
- **Severity Summary (Resolved Primary Design):** `BLOCKER = 0` | `MAJOR = 5` | `MINOR = 2`

## Phase 0 — Dataset Ontology & Failure Hypotheses
1. **Outcome & design shape:** Multi-study human gingival scRNA-seq meta-atlas (`normal`, `periodontitis`, `gingivitis`) across 4 studies (`Williams`, `Caetano`, `Pagella`, `Huang`) and 2 chemistries (`10x 3' v2`, `10x 3' v3`).
2. **Primary files & join keys:** `periodontitis_meta_atlas.h5ad` keyed by `var.index` (35,369 Ensembl IDs), `donor_id` (34 libraries), and `true_patient_id` (31 independent patients).
3. **Unit of independence:** `N = 31` true patients (`20 normal`, `7 periodontitis`, `4 gingivitis`) vs. `n = 34` biopsy libraries vs. `n = 105,918` cells.
4. **Pre-modeling failure hypotheses audited:** (a) Complete study–disease confounding (`Huang == gingivitis`); (b) cryptic multi-biopsy pseudoreplication (`PD161`/`PD164`); (c) `10x v2/v3` chemistry imbalance; (d) wrong mathematical scale (`X` log-normalized vs `raw.X` integers); (e) immunoglobulin/plasma-cell composition hijacking.

## Pillar 1 — Provenance, Molecular Sex & Duplicate Concordance
- **SHA-256:** `74ce0ce4ab2ba1c3a5002a5fcfb5fc6aa9e66a21bd86adee870c89b17c45744b` (matches `manifest_sha256.json`: `True`).
- **`var` parity:** `raw.var.index == var.index` (`True`), `9` duplicate `feature_name` rows (9 symbols: `['ELFN2', 'GOLGA8M', 'LINC01115', 'LINC03021', 'LINC03023', 'LINC03025', 'MATR3', 'RAET1E-AS1', 'SPATA13']`).
- **Molecular Sex (`XIST` vs chrY, pseudobulk + cell-level):** `25/29` labeled libraries concordant (**`4` reciprocal swaps**: `Caetano 35`, `Caetano 37`, `Huang ATL02`, `Huang ATL05`; `Williams 21/21` concordant) + **`1` mixed-sex pooled library** (`Pagella 5`: `20.1% XIST_only`, `43.1% chrY_only`). Inferred biological sex for 5 `Pagella` (`unknown`) libraries:
  - `1`: `female` (`XIST_only=20.75%`, `chrY_only=0.0%`, `XIST=5.766`, `chrY=0.0`)
  - `2`: `female` (`XIST_only=33.05%`, `chrY_only=0.0%`, `XIST=6.1`, `chrY=0.0`)
  - `3`: `female` (`XIST_only=58.5%`, `chrY_only=0.0%`, `XIST=5.674`, `chrY=0.0`)
  - `4`: `female` (`XIST_only=48.86%`, `chrY_only=0.0%`, `XIST=5.073`, `chrY=0.0`)
  - `5`: `mixed_sex_pool` (`XIST_only=20.11%`, `chrY_only=43.1%`, `XIST=4.48`, `chrY=6.459`)
- **Pairwise transcriptomic Pearson `r` (top 3,000 HVGs):** between-patient median `0.7217`, max `0.9433`.

## Pillar 2 — Unit of Independence (`N` vs `n`)
- **3-tier hierarchy:** `105,918` cells → `34` biopsy libraries → **`31` true independent patients**.
- **Confirmed multi-site biopsies (0 demographic contradictions):**
  - `Williams_PD161`: `PD161` (Canine 22-23) + `PD161b` (Anterior Mandible) — female, 34y, Hispanic or Latin, `10x 3' v3`.
  - `Williams_PD164`: `PD164` (Canine 27-28) + `PD164b` (Lower Right) + `PD164c` (Molar 16-17) — male, 45y, unknown ethnicity, `10x 3' v3`.

## Pillar 3 — Confounding, Design Rank & VIF
| Cohort | Formula | N | p | Rank | Full Rank | Max VIF |
|---|---|---:|---:|---:|---|---:|
| `Full_N31_3disease` | `~ Study + disease` | 31 | 6 | 5 | False | None |
| `Full_N31_3disease` | `~ assay + disease` | 31 | 4 | 4 | True | 2.995 |
| `Full_N31_3disease` | `~ Study + assay + disease` | 31 | 7 | 6 | False | None |
| `PerioVsNormal_N27` | `~ disease` | 27 | 2 | 2 | True | 1.0 |
| `PerioVsNormal_N27` | `~ assay + disease` | 27 | 3 | 3 | True | 1.415 |
| `PerioVsNormal_N27` | `~ Study + disease` | 27 | 4 | 4 | True | 2.054 |
| `PerioVsNormal_N27` | `~ Study + assay + disease` | 27 | 5 | 5 | True | 2.786 |
| `PerioVsNormal_N27` | `~ sex_inferred + assay + disease` | 27 | 5 | 5 | True | 2.373 |
| `PerioVsNormal_N26_clean` | `~ disease` | 26 | 2 | 2 | True | 1.0 |
| `PerioVsNormal_N26_clean` | `~ assay + disease` | 26 | 3 | 3 | True | 1.397 |
| `PerioVsNormal_N26_clean` | `~ Study + disease` | 26 | 4 | 4 | True | 1.876 |
| `PerioVsNormal_N26_clean` | `~ Study + assay + disease` | 26 | 5 | 5 | True | 2.484 |
| `PerioVsNormal_N26_clean` | `~ sex_inferred + assay + disease` | 26 | 4 | 4 | True | 2.311 |
| `SharedStudies_N22` | `~ disease` | 22 | 2 | 2 | True | 1.0 |
| `SharedStudies_N22` | `~ Study + disease` | 22 | 3 | 3 | True | 1.035 |
| `SharedStudies_N22` | `~ assay + disease` | 22 | 3 | 3 | True | 1.313 |
| `SharedStudies_N22` | `~ Study + assay + disease` | 22 | 4 | 4 | True | 1.636 |
| `SharedStudies_N22` | `~ sex_inferred + assay + disease` | 22 | 4 | 4 | True | 2.053 |
| `WilliamsOnly_N18` | `~ disease` | 18 | 2 | 2 | True | 1.0 |
| `WilliamsOnly_N18` | `~ assay + disease` | 18 | 3 | 3 | True | 1.377 |
| `WilliamsOnly_N18` | `~ sex_inferred + disease` | 18 | 3 | 3 | True | 1.029 |
| `NaiveLibrary_n30` | `~ Study + assay + disease` | 30 | 5 | 5 | True | 2.683 |

- **Cell types meeting ≥20 cells in ≥10 normal & ≥5 periodontitis true patients (`N = 27`):** `16 / 27` (see `results/tables/stage01_celltype_donor_coverage.csv`).

## Pillar 4 — Full-Matrix Scale & Pseudobulk PCA Drivers
- **`X`:** log-normalized (`min=0.066334`, `max=9.111315`, `exact_integer_fraction=0.0`).
- **`raw.X`:** exact integer UMI counts (`min=1.0`, `max=58299.0`, `exact_integer_fraction=1.0`, `zero_sum_cells=0`, `zero_sum_genes=4562`).
- **`PC1` (29.32%):** `Study R²=0.642`, `assay R²=0.22`, `disease R²=0.519`.
- **`PC2` (17.34%):** `Study R²=0.357`, `assay R²=0.08`, `disease R²=0.759`, `plasma_cell_frac R²=0.349`.
- **Flagged outlier/low-depth libraries (no silent drop):** `5` library(ies).

## Pillar 5 — Artifacts & Stage 02 Handoff
- `results/tables/metadata_forensics_ledger.csv`
- `results/tables/stage01_design_rank_vif.csv`
- `results/tables/stage01_confounding_tests.csv`
- `results/tables/stage01_celltype_donor_coverage.csv`
- `results/figures/fig00_stage01_metadata_forensics.png`
- `results/audits/metadata_forensics_report.json`

### Blind Spots
- No raw FASTQ/BAM genotypes are available to independently SNP-fingerprint same-sex biopsy pairs beyond transcriptomic correlation.
- Upstream ambient RNA removal (SoupX/CellBender) and doublet removal (Scrublet) cannot be fully audited from pre-filtered CELLxGENE counts alone.
- Clinical severity covariates (probing depth, bleeding on probing, smoking status, systemic comorbidities) are not recorded in the CELLxGENE metadata.
- Tooth region / site metadata has substantial missingness ('N/A') in Caetano periodontitis and several Williams samples.
