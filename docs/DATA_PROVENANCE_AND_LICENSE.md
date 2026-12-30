# Data Provenance, Licensing & Resource Budget

## Primary Publication & Source Reconciliation

| Field | Value |
|---|---|
| **Official PubMed Title** | *Single-cell and spatially resolved interactomics of tooth-associated keratinocytes in periodontitis.* |
| **Journal / Publication Date** | *Nature Communications*, 2024 Jun 14 |
| **PMID** | `38876998` |
| **PMCID** | `PMC11178863` |
| **DOI** | `10.1038/s41467-024-49037-y` |
| **First / Senior Authors** | Quinn T. Easter et al. / Sarah A. Teichmann, Kevin M. Byrd |
| **CZ CELLxGENE Collection Title** | *An Integrated Single Cell Atlas of Human Periodontitis* |
| **CZ CELLxGENE Dataset Title** | *An Integrated Single Cell Meta-atlas of Human Periodontitis* |
| **Collection ID** | `71f4bccf-53d4-4c12-9e80-e73bfb89e398` |
| **Dataset ID** | `9fcb0b73-c734-40a5-be9c-ace7eea401c9` |
| **Dataset Version ID** | `36dc2cf2-c46e-40f9-a764-78ca40485490` |
| **Schema Version** | `7.1.0` |
| **H5AD Download URL** | `https://datasets.cellxgene.cziscience.com/36dc2cf2-c46e-40f9-a764-78ca40485490.h5ad` |
| **Expected Byte Size** | `705,007,195` bytes (~672.3 MiB) |
| **Upstream GEO Series** | `GSE152042`, `GSE161267`, `GSE164241` |

> **Title Note:** The official PubMed article title focuses on tooth-associated keratinocytes and interactomics, whereas the CZ CELLxGENE Discover collection and dataset use shorter meta-atlas titles. Both refer to the same DOI (`10.1038/s41467-024-49037-y`).

## Access & License Verification

- **Access Tier:** Fully open public access via CZ CELLxGENE Discover. No controlled-access gate (no dbGaP/EGA application required).
- **License:** Creative Commons Attribution 4.0 International (**CC-BY 4.0**), standard for CZ CELLxGENE Discover curated datasets and *Nature Communications* open-access deposits.
- **Git Hygiene:** The raw `.h5ad` file (`~672.3 MiB`, exceeding the 20 MB repository limit) is excluded from version control via `.gitignore` and reproduced deterministically with `src/00_fetch_data.py`. Its byte size and `SHA-256` checksum are committed in `data/raw/manifest_sha256.json`.

## Hardware & Memory Budget

- **Host Memory Budget:** 16 GB system RAM; target **`Peak RAM <= 10.0 GB`** enforced via `backed='r'` metadata inspection and sparse `float32` CSR matrices.
- **GPU Acceleration:** NVIDIA GeForce RTX 5060 (8,151 MiB VRAM), Blackwell architecture (`sm_120`).
- **Environment Strategy:** Isolated `.venv` managed by `uv` running Python 3.12 with PyTorch CUDA 12.8 (`+cu128`) wheels. Exact tested versions are pinned in `requirements.txt`.
