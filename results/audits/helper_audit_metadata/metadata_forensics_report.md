# Zero-Trust Metadata Forensics Report (v2.0)

- **Metadata file:** `data\processed\stage01_helper_metadata.csv` (34 raw rows, SHA-256 `6ad49d9cc713df5d`)
- **Evaluated unique samples:** `27`
- **Severity summary:** `BLOCKER=1` | `MAJOR=4` | `MINOR=2`

## Blockers (Hard STOP Gate)
- **[BLOCKER]** `BLOCKER_RANK_DEFICIENT_DESIGN`: Combined design matrix is rank-deficient (rank < parameters).

## 1. String Hygiene & Censoring Issues
- **`sex`**: `{"implicit_missing_tokens": {"unknown": 5}}`

## 2. Pseudoreplication, Within-Subject Consistency & ID Alignment
- Matrix columns: `34` | Matched raw: `34` | Orphans: `0`
- Pseudoreplication: **`WARNING_PSEUDOREPLICATION_DETECTED`** | dedup_rule=`file_order_WARNING_no_timepoint_col`
- Within-subject consistency: **`PASS_CONSISTENT`** | inconsistencies=`0` | cross_condition_subjects=`0`

## 3. Covariate Confounding, Design Rank & VIF
- Categorical **`Study`** vs `disease`: **WARNING_PARTIAL_SEPARATION** (`Chi2_MonteCarlo_exact_2000`, `p=0.2304`, Cramér's `V=0.3327`)
- Categorical **`sex`** vs `disease`: **WARNING_PARTIAL_SEPARATION** (`Chi2_MonteCarlo_exact_2000`, `p=0.1264`, Cramér's `V=0.3996`)
- Categorical **`assay`** vs `disease`: **WARNING_CONFOUNDED** (`Fisher_exact`, `p=0.008696`, Cramér's `V=0.5415`)
- Continuous **`_auto_total_signal`** vs `disease`: **PASS_BALANCED** (`MannWhitneyU`, `p=0.1618`, Cliff's `d=-0.3714`, min-max=`[3079342.0, 28476216.0]`, Q5–Q95=`[3160580.2, 22059578.75]`)
- Continuous **`_auto_detected_features`** vs `disease`: **PASS_BALANCED** (`MannWhitneyU`, `p=0.2323`, Cliff's `d=-0.3143`, min-max=`[4979.0, 5000.0]`, Q5–Q95=`[4983.2, 4998.1]`)
- Design rank & VIF: **`BLOCKER_RANK_DEFICIENT_DESIGN`** (rank=`6`/7, high_vif=`[{'term': 'Study_Pagella', 'vif': 'INF', 'severity': 'BLOCKER'}, {'term': 'sex_unknown', 'vif': 'INF', 'severity': 'BLOCKER'}]`)

## 4. Genetic Sex-Check & Cross-Contamination
- Status: **COMPLETED** | Flag counts: `{'CONCORDANT': 20, 'IMPUTED_MISSING': 4, 'FLAG_SEX_MISMATCH': 2, 'FLAG_DUAL_POSITIVE_CONTAMINATION': 1}`
  - `Caetano_GSE152042_GSM4600897`: reported=`Female`, XIST=`0.187`, Y_med=`5.938` -> **`FLAG_SEX_MISMATCH`**
  - `Caetano_GSE152042_GSM4600898`: reported=`Male`, XIST=`9.144`, Y_med=`0.0` -> **`FLAG_SEX_MISMATCH`**
  - `Pagella_GSE161267_GSM4904138`: reported=`MISSING`, XIST=`6.655`, Y_med=`5.75` -> **`FLAG_DUAL_POSITIVE_CONTAMINATION`**

## 5. Library QC, Robust MAD PCA & Pairwise Correlation
- Status: **WARNING_QC_OUTLIERS_DETECTED** | PC variance %: `{'PC1': 40.01, 'PC2': 18.77, 'PC3': 7.45, 'PC4': 5.91, 'PC5': 5.57}` | Flagged: `4`
- PC–Covariate `R²`: `{"disease": {"PC1": 0.172, "PC2": 0.4163, "PC3": 0.0042, "PC4": 0.0007, "PC5": 0.117}, "Study": {"PC1": 0.2261, "PC2": 0.3723, "PC3": 0.1532, "PC4": 0.0395, "PC5": 0.5517}, "sex": {"PC1": 0.1187, "PC2": 0.5291, "PC3": 0.0518, "PC4": 0.0403, "PC5": 0.2543}, "assay": {"PC1": 0.034, "PC2": 0.7433, "PC3": 0.0395, "PC4": 0.1047, "PC5": 0.0362}, "_auto_total_signal": {"PC1": 0.2815, "PC2": 0.1897, "PC3": 0.004, "PC4": 0.071, "PC5": 0.0081}, "_auto_detected_features": {"PC1": 0.0052, "PC2": 0.1316, "PC3": 0.0775, "PC4": 0.4104, "PC5": 0.2167}}`
- Suspected longitudinal swaps: `[{'subject_id': 'Williams_PD164', 'sample_a': 'Williams_GSE164241_GSM5177042', 'sample_b': 'Williams_GSE164241_GSM5177043', 'within_subject_r': 0.5763, 'cohort_median_r': 0.6163}]`

## 6. Untested Space (Explicit Blind Spots)
- Duplicate subjects were deduplicated using raw file order because no --timepoint-col was supplied.
- Same-sex sample swaps (Female<->Female or Male<->Male) CANNOT be detected by XIST/Y-chr expression; requires SNP fingerprinting (e.g., Somalier/VerifyBamID) from BAM/FASTQ.
- Unmeasured clinical/experimental confounders (medication, severity, onset time, comorbidities, operator) are NOT audited unless supplied as metadata columns.
- Assay-specific upstream QC (FASTQ adapter/base quality, RNA RIN/DV200, LC-MS retention drift, VCF build/MAPQ=0 mappability) requires external upstream checks.
