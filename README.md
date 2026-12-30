# scrna-pseudobulk-integration-audit

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stats-PyDESeq2%20%7C%20Harmony%20%7C%20scVI%20(RTX%205060)-0072B2)
![CI](https://github.com/Mojtaba20011/scrna-pseudobulk-integration-audit/actions/workflows/ci.yml/badge.svg)
![Live Report](https://img.shields.io/badge/Report-GitHub%20Pages%20Live-228B22?logo=githubpages&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A reproducible single-cell RNA-seq auditing workflow built on the open-access **Human Periodontitis Integrated Multi-Study scRNA-seq Meta-Atlas** (Easter et al., *Nature Communications* 2024; PMID `38876998`, PMCID `PMC11178863`, DOI `10.1038/s41467-024-49037-y`, license `CC-BY-4.0`).

It tests three core questions in multi-study single-cell analysis: (1) how much cell-level testing inflates false discoveries compared with donor-level pseudobulk (`PyDESeq2`) under permutation null calibration, (2) how `Harmony` compares with `scVI` (NVIDIA RTX 5060) on `scIB` metrics across four `Study | assay` batches spanning three clean studies (`Williams`, `Caetano`, `Pagella`; `Huang` excluded), and (3) which cell-type abundance shifts and `LIANA` ligand-receptor axes replicate at the true-patient level.

> **Interactive Report:** [View Live HTML Report (GitHub Pages)](https://mojtaba20011.github.io/scrna-pseudobulk-integration-audit/) · Local file: [`results/report.html`](./results/report.html)

## What This Workflow Delivers

- **Inputs:** Verified raw integer UMI counts and metadata fetched directly from CZ CELLxGENE Discover (`data/raw/periodontitis_meta_atlas.h5ad`, `705,007,195` bytes, SHA-256 pinned in `data/raw/manifest_sha256.json`). Raw `.h5ad` files are excluded from Git via `.gitignore`.
- **QC and Audit Gates:**
  1. **Data Provenance & Environment Checks:** Cryptographic SHA-256 verification, open-access license check (`CC-BY-4.0`), isolated Python 3.12 CUDA 12.8 environment (`torch==2.11.0+cu128` on RTX 5060), full-matrix count scale check (`raw.X` vs. `X`), and peak RAM budget (`<= 10.0 GB`; observed max `2.603 GB`).
  2. **Pre-Modeling Metadata Forensics:** Patient independence mapping (`N` vs. `n`), cell-level molecular sex check (`XIST` vs. `chrY`), design-matrix rank/VIF diagnostics, PCA variance drivers, and cell-type donor coverage.
  3. **Integration, Differential Expression & Communication Audit:** `Harmony` vs. `scVI` `scIB` benchmarking, 3-tier pseudoreplication audit (`PyDESeq2` with LFC shrinkage), within-study donor permutation nulls, CLR compositional shift with leave-one-donor leverage check, and donor-replicated `LIANA` ligand-receptor testing.
- **Deliverables:** Interactive standalone report (`results/report.html`), single-source metrics (`results/tables/key_metrics.json`), five figures in both **300-DPI PNG and vector SVG** (`results/figures/fig00` through `fig04`), structured CSV/JSON audit tables, and automated CI smoke tests (`tests/test_smoke.py`).

## Pipeline Architecture

```mermaid
flowchart LR
    A["00_fetch_data.py\nCELLxGENE .h5ad\nSHA-256 Pin"] --> B["01_metadata_forensics.py\nSex Check, Pool Filter\n34 libs -> 31 patients"]
    B --> C["02_integration_benchmark.py\nHarmony vs scVI (RTX 5060)\nscIB Scorecard + UMAP"]
    B --> D["03_pseudobulk_vs_pseudoreplication.py\nWilcoxon vs PyDESeq2\nDonor Permutation Null"]
    B --> E["04_compositional_and_ccc_audit.py\nCLR Abundance + LO-Donor\nLIANA Donor-Rep L-R"]
    C --> F["05_hypothesis_audit.py\n4-Tier Verdicts"]
    D --> F
    E --> F
    F --> G["06_build_report.py\nkey_metrics.json + HTML\nPNG & Vector SVG Figures"]
```

## Visual Highlights

![Harmony vs scVI RTX 5060 integration benchmark](results/figures/fig01_harmony_vs_scvi_benchmark.png)

![Pseudoreplication trap vs donor-level PyDESeq2 and permutation null](results/figures/fig02_pseudoreplication_vs_pseudobulk.png)

## Biological and Metadata Pitfalls Caught

1. **Four reciprocal sex-label swaps (`25/29` labeled libraries concordant):** `Williams` was `21/21` concordant. `Caetano` (`35`: reported female, `90.4% chrY_only`; `37`: reported male, `78.2% XIST_only`) and `Huang` (`ATL02`: reported male, `77.4% XIST_only`; `ATL05`: reported female, `85.8% chrY_only`) contained reciprocal swaps. Disease labels for `Caetano 35` (`Healthy 2`) and `Caetano 37` (`Mild Periodontitis`) agreed with GEO `GSE152042` and pseudobulk PC2, so models use `sex_molecular`.
2. **One mixed-sex pooled library (`Pagella 5`):** `Pagella_GSE161267_GSM4904138` (`348` cells, reported `unknown`) contained `20.1% XIST_only` and `43.1% chrY_only` cells (`both = 0.9%`). It violates single-donor independence and was excluded from single-donor analyses.
3. **Cryptic multi-biopsy pseudoreplication (`34 -> 31` true patients):** Two `Williams` periodontitis patients contributed multiple biopsies (`PD161`/`PD161b`, `PD164`/`PD164b`/`PD164c`) with zero demographic contradictions, reducing periodontitis donors from `10` libraries to `7` patients.
4. **Complete confounding (`Huang == gingivitis`):** All four gingivitis patients come from `Huang`, making `~ Study + disease` rank-deficient (`rank = 5 < p = 6`). Gingivitis was excluded from primary differential expression.
5. **Single-donor leverage in compositional CLR shifts:** Naive cell-level chi-square testing reported `FDR < 1e-300` for plasma cells (`2.49% -> 11.39%`). Holding out a single outlier donor (`Caetano 38`, `72.2%` plasma cells) pushed `plasma cell` CLR FDR from `0.0313` to `0.0662` (and likewise pushed six other `C1`-significant lineages: `macrophage`, `gamma-delta T cell`, `EC venule`, `EC artery`, `pericyte`, and `capillary EC` to `FDR >= 0.05`). Plasma-cell enrichment is therefore labeled `CONTEXT_OR_PROXY_DEPENDENT`.

## Key Results Summary

### Integration Trade-Off (`scIB` Raw Scores, `98,983` cells, `26` true patients, `4` batches)

| Embedding | Batch (40%) | Bio (60%) | Total scIB | Isolated Labels | PCR | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Unintegrated PCA | `0.4238` | `0.6917` | `0.5845` | `0.6243` | `0.0000` | baseline |
| Harmony (CPU) | `0.5985` | `0.7003` | `0.6596` | `0.6335` | `0.4021` | `28.7` |
| scVI (RTX 5060 GPU) | `0.6147` | `0.6897` | `0.6597` | `0.7283` | `0.5216` | `957.9` |

Both methods raise total `scIB` by `+0.075` over unintegrated PCA. `scVI` (`val_ELBO = 555.31`, `120` epochs, TF32 `medium` precision) leads batch correction and isolated labels, while `Harmony` preserves slightly higher overall bio-conservation and runs `33.4x` faster. `kbet_per_label` and `sbee` were disabled explicitly to avoid rare-label instability (`Merkel cell`).

### Pseudoreplication Inflation and Donor Permutation Null (`FDR < 0.05`)

| Cell Type | Cells (n) | Patients (N) | Cell Wilcoxon | Lib PyDESeq2 (n<=29) | True-Pt PyDESeq2 | Inflation |
|---|---:|---:|---:|---:|---:|---:|
| `fibroblast` | `17,446` | `26` | `11,715` | `593` | `493` | `23.8x` |
| `endothelial cell of venule` | `15,431` | `25` | `10,044` | `722` | `691` | `14.5x` |
| `plasma cell` | `11,707` | `23` | `6,085` | `620` | `654` | `9.3x` |
| `keratinocyte` | `7,606` | `25` | `5,285` | `861` | `879` | `6.0x` |
| `helper T cell` | `7,240` | `22` | `2,762` | `75` | `86` | `32.1x` |
| `macrophage` | `1,992` | `21` | `4,449` | `20` | `17` | `261.7x` |

Under within-study donor-label permutation, cell-level Wilcoxon (`B = 50`) produced a median of `9,387.5` false positives in `fibroblast` (`frac p<0.05 = 0.7444`) and `8,810.0` in `keratinocyte` (`frac p<0.05 = 0.7978`), whereas true-patient `PyDESeq2` (`B = 25`) produced `0.0` median false positives in both lineages (`frac p<0.05 = 0.0359` and `0.0555`).

### Compositional Shifts and Donor-Replicated Cell-Cell Communication

- **Compositional (`CLR OLS`):** `endothelial cell of lymphatic vessel` (`2.17% -> 0.33%`, `C1 FDR = 0.0048`, leave-out `Caetano 38 FDR = 0.0086`) and `neutrophil` (`0.89% -> 4.36%`, `C1 FDR = 0.0053`, leave-out `Caetano 38 FDR = 0.0179`) remained significant across cohorts (`ROBUST`). `plasma cell` (`C1 FDR = 0.0313 -> 0.0662` without `Caetano 38`) is `CONTEXT_OR_PROXY_DEPENDENT`.
- **Cell-Cell Communication (`LIANA` + donor replication):** `33` of `228` audited union top-150 L-R axes passed `C1 FDR < 0.05`, and `29` remained significant across three nested donor models (`C1_N26`, `Shared_N22`, `Williams_N18`; `C1_beta == Shared_beta` because `Pagella` donors are all normal, leaving two non-overlapping periodontitis studies: `Williams` and `Caetano`). Top axes include `VSMC -> EC artery | COL1A1:CD93` (`C1 FDR = 0.00074`), `VSMC -> neutrophil | COL1A1:CD44` (`C1 FDR = 0.00191`), and `EC venule -> neutrophil | SELE:CD44` (`C1 FDR = 0.00335`).
- **Four-Tier Audit Verdicts (headline claims, DE modules, CLR parts, and top `20` of `228` CCC axes):** `ROBUST = 30`, `CONTEXT_OR_PROXY_DEPENDENT = 8`, `FRAGILE = 1`, `ARTIFACT_OR_CONFOUNDED = 15`.

## Limitations and Untested Space

- No raw FASTQ/BAM genotypes are available to independently SNP-fingerprint same-sex biopsy pairs beyond transcriptomic correlation.
- Upstream ambient RNA removal (`SoupX`/`CellBender`) and doublet removal (`Scrublet`) cannot be fully audited from pre-filtered CZ CELLxGENE counts alone.
- Clinical severity covariates (probing depth, bleeding on probing, smoking status, systemic comorbidities, and age matching across `Caetano`/`Pagella`) are absent from the public metadata.
- Mechanistic causality of `COL1A1:CD93`, `COL1A1:CD44`, and `SELE:CD44` signaling cannot be established from observational scRNA-seq alone; protein-level and spatial validation are required.
- Minor cuDNN nondeterminism on Blackwell RTX 5060 GPUs may produce small floating-point shifts across `scVI` reruns despite explicit seeds (`42`).

## Reproduction

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

.venv\Scripts\python.exe src\00_fetch_data.py
.venv\Scripts\python.exe src\00b_stage0_5_env_and_inspect.py
.venv\Scripts\python.exe src\01_metadata_forensics.py
.venv\Scripts\python.exe src\02_integration_benchmark.py
.venv\Scripts\python.exe src\03_pseudobulk_vs_pseudoreplication.py
.venv\Scripts\python.exe src\04_compositional_and_ccc_audit.py
.venv\Scripts\python.exe src\05_hypothesis_audit.py
.venv\Scripts\python.exe src\06_build_report.py
.venv\Scripts\pytest.exe tests\test_smoke.py   # exercises pure helpers in src/stats_utils.py
```

## License

Code is released under the MIT License (`LICENSE`). The source dataset is open-access under `CC-BY-4.0`.
