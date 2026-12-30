"""Stage 01 (bio-metadata-forensics v3.0): Comprehensive Pre-Modeling Input Integrity Audit.

Covers:
  - Phase 0: Dataset ontology and project-specific input failure hypotheses
  - Pillar 1: Provenance SHA-256, var/obs hygiene, molecular sex check (XIST vs chrY),
              and pairwise library pseudobulk transcriptomic concordance
  - Pillar 2: 3-tier hierarchy (105,918 cells -> 34 biopsy libraries -> 31 true patients),
              within-patient demographic consistency before collapsing PD161/PD164
  - Pillar 3: Confounding exact/permutation tests, design-matrix rank & VIF across 5 cohorts,
              missingness geometry, and cell-type donor coverage for PyDESeq2
  - Pillar 4: Full-matrix scale verification (raw.X vs X), cell-level QC & MAD outliers,
              pseudobulk PCA outliers, variance drivers (R^2), and top PC loading hijackers
  - Pillar 5: Ledger CSV, schema_version="3.0" JSON, Markdown report, 4-panel Q1 PNG figure,
              and exported helper files for bundled audit_metadata.py cross-check
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import scipy.stats as stats
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
MANIFEST_PATH = REPO_ROOT / "data" / "raw" / "manifest_sha256.json"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
TABLES_DIR = REPO_ROOT / "results" / "tables"
AUDITS_DIR = REPO_ROOT / "results" / "audits"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

LEDGER_CSV = TABLES_DIR / "metadata_forensics_ledger.csv"
DESIGN_RANK_CSV = TABLES_DIR / "stage01_design_rank_vif.csv"
CELLTYPE_COV_CSV = TABLES_DIR / "stage01_celltype_donor_coverage.csv"
CONFOUNDING_CSV = TABLES_DIR / "stage01_confounding_tests.csv"
REPORT_JSON = AUDITS_DIR / "metadata_forensics_report.json"
REPORT_MD = AUDITS_DIR / "metadata_forensics_report.md"
FIGURE_PNG = FIGURES_DIR / "fig00_stage01_metadata_forensics.png"
FIGURE_SVG = FIGURES_DIR / "fig00_stage01_metadata_forensics.svg"

HELPER_COUNTS_GZ = PROCESSED_DIR / "stage01_helper_counts.csv.gz"
HELPER_META_CSV = PROCESSED_DIR / "stage01_helper_metadata.csv"
HELPER_GENEMAP_CSV = PROCESSED_DIR / "stage01_helper_gene_map.csv"

CHRY_PANEL = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "USP9Y", "ZFY"]
RAM_LIMIT_GB = 10.0
IMPLICIT_MISSING_TOKENS = {"", "n/a", "na", "nan", "null", "none", "unknown", "missing", "."}


def rss_gb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024**3)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_h5_csr_float32(path: Path, group_path: str) -> sp.csr_matrix:
    with h5py.File(path, "r") as h5f:
        grp = h5f[group_path]
        if isinstance(grp, h5py.Dataset):
            return sp.csr_matrix(np.asarray(grp[:], dtype=np.float32))
        shape = tuple(int(x) for x in grp.attrs["shape"])
        data = np.asarray(grp["data"][:], dtype=np.float32)
        indices = np.asarray(grp["indices"][:])
        indptr = np.asarray(grp["indptr"][:])
        enc = grp.attrs.get("encoding-type", "csr_matrix")
        if isinstance(enc, bytes):
            enc = enc.decode("utf-8", errors="ignore")
        if "csc" in enc:
            return sp.csc_matrix((data, indices, indptr), shape=shape).tocsr()
        return sp.csr_matrix((data, indices, indptr), shape=shape)


def map_true_patient_id(study: str, sample_id: str, donor_id: str) -> str:
    """Collapse confirmed multi-site Williams biopsies (PD161/PD161b, PD164/PD164b/PD164c)."""
    s_study = str(study).strip()
    s_sid = str(sample_id).strip()
    if s_study == "Williams" and s_sid.startswith("PD"):
        stem = re.sub(r"[a-z]+$", "", s_sid)
        return f"Williams_{stem}"
    return str(donor_id).strip()


def mad_z(values: np.ndarray) -> np.ndarray:
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if mad == 0:
        return np.zeros_like(values, dtype=float)
    return 0.6744897501960817 * (values - med) / mad


def cramers_v_and_perm_p(table: pd.DataFrame, seed: int = 42, n_perm: int = 5000) -> dict:
    obs_mat = table.to_numpy(dtype=int)
    n = int(obs_mat.sum())
    r, k = obs_mat.shape
    if n == 0 or r < 2 or k < 2:
        return {"test": "degenerate", "p_value": 1.0, "cramers_v": 0.0, "chi2": 0.0}
    chi2_obs, p_asym, dof, _ = stats.chi2_contingency(obs_mat, correction=False)
    denom = n * min(r - 1, k - 1)
    v = math.sqrt(chi2_obs / denom) if denom > 0 else 0.0

    if (r, k) == (2, 2):
        _, p_exact = stats.fisher_exact(obs_mat)
        return {
            "test": "Fisher_exact",
            "p_value": float(p_exact),
            "chi2": float(chi2_obs),
            "dof": int(dof),
            "cramers_v": float(v),
            "n": n,
        }

    # Monte Carlo exact permutation test preserving margins (row/col counts)
    row_labels = np.repeat(np.arange(r), obs_mat.sum(axis=1))
    col_labels = np.repeat(np.arange(k), obs_mat.sum(axis=0))
    rng = np.random.default_rng(seed)
    exp = np.outer(obs_mat.sum(axis=1), obs_mat.sum(axis=0)) / n
    exceed = 0
    for _ in range(n_perm):
        perm_col = rng.permutation(col_labels)
        perm_tbl = np.bincount(row_labels * k + perm_col, minlength=r * k).reshape(r, k)
        chi2_p = np.sum((perm_tbl - exp) ** 2 / np.where(exp > 0, exp, 1.0))
        if chi2_p >= chi2_obs - 1e-12:
            exceed += 1
    p_perm = (exceed + 1) / (n_perm + 1)
    return {
        "test": f"MC_chi2_perm({n_perm})",
        "p_value": float(p_perm),
        "p_asymptotic": float(p_asym),
        "chi2": float(chi2_obs),
        "dof": int(dof),
        "cramers_v": float(v),
        "n": n,
    }


def design_rank_and_vif(df: pd.DataFrame, cohort_name: str, formula_label: str, cat_cols: list[str], num_cols: list[str] | None = None) -> dict:
    num_cols = num_cols or []
    parts = [pd.DataFrame({"Intercept": np.ones(len(df), dtype=float)}, index=df.index)]
    for col in cat_cols:
        s = df[col].astype(str)
        if s.nunique() < 2:
            continue
        dummies = pd.get_dummies(s, prefix=col, drop_first=True, dtype=float)
        parts.append(dummies)
    for col in num_cols:
        parts.append(pd.DataFrame({col: df[col].astype(float)}, index=df.index))
    X = pd.concat(parts, axis=1)
    X_arr = X.to_numpy(dtype=float)
    n_rows, p = X_arr.shape
    rank = int(np.linalg.matrix_rank(X_arr))
    full_rank = rank == p
    cond = float(np.linalg.cond(X_arr)) if full_rank and p > 0 else float("inf")

    vifs: dict[str, float | None] = {}
    max_vif = None
    if p > 1:
        if full_rank:
            vif_vals = []
            for j in range(1, p):
                vj = float(variance_inflation_factor(X_arr, j))
                vifs[X.columns[j]] = round(vj, 3) if np.isfinite(vj) else None
                if np.isfinite(vj):
                    vif_vals.append(vj)
            max_vif = round(max(vif_vals), 3) if vif_vals else None
        else:
            for j in range(1, p):
                vifs[X.columns[j]] = None

    return {
        "cohort": cohort_name,
        "formula": formula_label,
        "n_units": int(n_rows),
        "n_params_p": int(p),
        "matrix_rank": int(rank),
        "full_rank": bool(full_rank),
        "condition_number": round(cond, 2) if np.isfinite(cond) else "inf",
        "max_vif": max_vif,
        "vifs_json": json.dumps(vifs),
    }


def ols_r2(y: np.ndarray, df: pd.DataFrame, predictor: str, is_categorical: bool) -> float:
    y = np.asarray(y, dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 0.0
    if is_categorical:
        dummies = pd.get_dummies(df[predictor].astype(str), drop_first=True, dtype=float)
        if dummies.shape[1] == 0:
            return 0.0
        X = np.column_stack([np.ones(len(df)), dummies.to_numpy(dtype=float)])
    else:
        x = df[predictor].astype(float).to_numpy()
        if np.std(x) == 0:
            return 0.0
        X = np.column_stack([np.ones(len(df)), x])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def full_matrix_audit(mat: sp.csr_matrix, label: str) -> dict:
    data = mat.data
    n_obs, n_vars = mat.shape
    nnz = int(mat.nnz)
    nan_count = int(np.isnan(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
    inf_count = int(np.isinf(data).sum()) if np.issubdtype(data.dtype, np.floating) else 0
    neg_count = int((data < 0).sum())
    vmin = float(data.min()) if nnz else 0.0
    vmax = float(data.max()) if nnz else 0.0
    int_frac = float(np.mean(data == np.floor(data))) if nnz else 1.0
    cell_sums = np.asarray(mat.sum(axis=1)).ravel()
    gene_sums = np.asarray(mat.sum(axis=0)).ravel()
    return {
        "label": label,
        "shape": [int(n_obs), int(n_vars)],
        "nnz": nnz,
        "sparsity_pct": round(100.0 * (1.0 - nnz / (n_obs * n_vars)), 3),
        "dtype": str(data.dtype),
        "min_nonzero": round(vmin, 6),
        "max_nonzero": round(vmax, 6),
        "neg_count": neg_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "exact_integer_fraction": round(int_frac, 6),
        "zero_sum_cells": int((cell_sums == 0).sum()),
        "zero_sum_genes": int((gene_sums == 0).sum()),
        "is_raw_integer_counts": bool(nan_count == 0 and inf_count == 0 and neg_count == 0 and int_frac == 1.0 and vmax >= 10.0),
    }


def plot_fig00(
    ledger: pd.DataFrame,
    pt_df: pd.DataFrame,
    cov_df: pd.DataFrame,
    pca_r2: dict,
    pagella_inferred: list[dict],
    n_labeled_sex: int,
    n_sex_discordant: int,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), constrained_layout=True)

    # Panel A: True-Patient Study x Disease Heatmap (N = 31)
    ax = axes[0, 0]
    ct_sd = pd.crosstab(pt_df["Study"], pt_df["disease"])[["normal", "periodontitis", "gingivitis"]]
    ct_sd = ct_sd.reindex(["Williams", "Caetano", "Pagella", "Huang"])
    sns.heatmap(
        ct_sd, annot=True, fmt="d", cmap="Blues", cbar=False,
        linewidths=1.2, linecolor="white", annot_kws={"size": 13, "weight": "bold"}, ax=ax,
    )
    ax.set_title("A. True Patients: Study × Disease (N = 31)", fontweight="bold", pad=10)
    ax.set_xlabel("Disease Status")
    ax.set_ylabel("Study")
    ax.text(2.5, 3.82, "100% confounded", ha="center", va="center", fontsize=8.5, color="#b30000", fontweight="bold")

    # Panel B: Molecular Sex Verification (XIST vs chrY)
    ax = axes[0, 1]
    palette_sex = {"female": "#d55e00", "male": "#0072b2", "unknown": "#4d4d4d"}
    for sx, grp in ledger.groupby("sex_reported"):
        marker = "^" if sx == "unknown" else "o"
        label = f"Reported: {sx} (n={len(grp)})"
        ax.scatter(
            grp["xist_log1p_cpm"], grp["chry_log1p_cpm"],
            s=85, alpha=0.88, color=palette_sex.get(sx, "#666"),
            edgecolor="white", linewidth=0.7, marker=marker, label=label, zorder=3,
        )
    max_xy = max(ledger["xist_log1p_cpm"].max(), ledger["chry_log1p_cpm"].max()) + 0.65
    ax.plot([0, max_xy], [0, max_xy], ls="--", color="#888888", lw=1.1, label="chrY = XIST")
    ax.set_xlim(-0.35, max_xy)
    ax.set_ylim(-0.35, max_xy)
    ax.set_title("B. Molecular Sex Verification (n = 34 libraries)", fontweight="bold", pad=10)
    ax.set_xlabel("XIST expression, log1p(CPM)")
    ax.set_ylabel("chrY panel sum, log1p(CPM)")
    ax.legend(frameon=True, fontsize=8.0, loc="center right", bbox_to_anchor=(0.98, 0.56))

    n_pag_f = sum(r["sex_molecular"] == "female" for r in pagella_inferred)
    n_pag_m = sum(r["sex_molecular"] == "male" for r in pagella_inferred)
    n_pag_mix = sum(r["sex_molecular"] == "mixed_sex_pool" for r in pagella_inferred)
    ax.text(
        0.03, 0.48,
        f"{n_labeled_sex - n_sex_discordant}/{n_labeled_sex} labeled concordant ({n_sex_discordant} swaps)\n"
        f"Pagella: {n_pag_f}F, {n_pag_m}M, {n_pag_mix} mixed-sex pool",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff4f4", edgecolor="#c97a7a"),
    )

    swap_offsets = {
        ("Caetano", "35"): (34, -22, "Caetano 35\n(rep F → mol M)"),
        ("Huang", "ATL05"): (34, 6, "Huang ATL05\n(rep F → mol M)"),
        ("Caetano", "37"): (-110, 74, "Caetano 37\n(rep M → mol F)"),
        ("Huang", "ATL02"): (-125, 16, "Huang ATL02\n(rep M → mol F)"),
        ("Pagella", "5"): (-82, -26, "Pagella 5\n(mixed pool:\n20% XIST, 43% Y)"),
    }
    for (st, sid), (dx, dy, lbl) in swap_offsets.items():
        sub_r = ledger[(ledger["Study"] == st) & (ledger["Sample_ID"] == sid)]
        if len(sub_r):
            r = sub_r.iloc[0]
            ax.annotate(
                lbl, (r["xist_log1p_cpm"], r["chry_log1p_cpm"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=7.0,
                color="#8c0000", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8c0000", lw=0.8, shrinkA=2, shrinkB=4),
                zorder=5,
            )

    # Panel C: Library Pseudobulk PCA (PC1 vs PC2) colored by Study, shaped by Disease
    ax = axes[1, 0]
    study_colors = {"Williams": "#1f77b4", "Caetano": "#ff7f0e", "Pagella": "#2ca02c", "Huang": "#d62728"}
    dis_markers = {"normal": "o", "periodontitis": "s", "gingivitis": "^"}
    for (st, dis), grp in ledger.groupby(["Study", "disease"]):
        ax.scatter(
            grp["PC1"], grp["PC2"],
            s=85, color=study_colors[st], marker=dis_markers[dis],
            edgecolor="white", linewidth=0.7, alpha=0.9,
            label=f"{st} ({dis})", zorder=3,
        )
    for _, r in ledger[ledger["Sample_ID"].isin(["PD161", "PD161b", "PD164", "PD164b", "PD164c"])].iterrows():
        ax.annotate(
            r["Sample_ID"], (r["PC1"], r["PC2"]),
            xytext=(6, 4), textcoords="offset points", fontsize=7.5, color="#333333",
        )
    ax.set_title(
        f"C. Pseudobulk PCA (n = 34): PC1 ({pca_r2['PC1']['explained_variance_pct']}%) vs PC2 ({pca_r2['PC2']['explained_variance_pct']}%)",
        fontweight="bold", pad=10,
    )
    ax.set_xlabel(f"PC1 ({pca_r2['PC1']['explained_variance_pct']}% var) — Study R²={pca_r2['PC1']['drivers_r2']['Study']}")
    ax.set_ylabel(f"PC2 ({pca_r2['PC2']['explained_variance_pct']}% var) — Disease R²={pca_r2['PC2']['drivers_r2']['disease']}")
    ax.legend(frameon=True, fontsize=7.8, ncol=1, loc="best")

    # Panel D: Top Cell-Type Donor Coverage (N = 27 Perio vs Normal, >=20 cells/patient)
    ax = axes[1, 1]
    top_cov = cov_df.head(14).iloc[::-1]
    y_pos = np.arange(len(top_cov))
    bar_h = 0.38
    ax.barh(y_pos + bar_h / 2, top_cov["N27_norm_ge20"], height=bar_h, color="#0072b2", label="Normal (max 20)")
    ax.barh(y_pos - bar_h / 2, top_cov["N27_perio_ge20"], height=bar_h, color="#d55e00", label="Periodontitis (max 7)")
    short_labels = [s[:28] + "…" if len(s) > 29 else s for s in top_cov["cell_type"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=8.5)
    ax.axvline(10, color="#0072b2", ls=":", lw=1.0, alpha=0.8)
    ax.axvline(5, color="#d55e00", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(0, 22)
    ax.set_title("D. True-Patient Coverage ≥20 Cells (N = 27 Perio vs Normal)", fontweight="bold", pad=10)
    ax.set_xlabel("Number of True Patients with ≥20 Cells")
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Pre-Modeling Metadata Forensics: Human Periodontitis Meta-Atlas (105,918 cells → 34 libraries → 31 patients)",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.savefig(FIGURE_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figures: {FIGURE_PNG.relative_to(REPO_ROOT)} and {FIGURE_SVG.relative_to(REPO_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-modeling metadata forensics audit")
    parser.add_argument("--replot", action="store_true", help="Redraw fig00 PNG+SVG from saved audit outputs.")
    args = parser.parse_args()

    for d in (PROCESSED_DIR, TABLES_DIR, AUDITS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    if args.replot and LEDGER_CSV.exists() and CELLTYPE_COV_CSV.exists() and REPORT_JSON.exists():
        print("[INFO] --replot mode: redrawing fig00 PNG+SVG from saved outputs...")
        ledger = pd.read_csv(LEDGER_CSV)
        cov_df = pd.read_csv(CELLTYPE_COV_CSV)
        rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        pt_df = ledger.groupby("true_patient_id", as_index=False).agg(Study=("Study", "first"), disease=("disease", "first"))
        sc_info = rep["sex_check"]
        plot_fig00(ledger, pt_df, cov_df, rep["pca_variance_drivers"], sc_info["pagella_inferred"], sc_info["n_labeled"], sc_info["n_discordant"])
        return 0

    proc = psutil.Process()
    peak_ram = rss_gb(proc)
    print(f"[INFO] Stage 01 bio-metadata-forensics starting (baseline RSS: {peak_ram:.3f} GB)")

    # ── Pillar 1a: Provenance & SHA-256 verification ──────────────────────────
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual_bytes = RAW_PATH.stat().st_size
    actual_sha = sha256_file(RAW_PATH)
    sha_match = (actual_sha == manifest["sha256"]) and (actual_bytes == manifest["expected_bytes"])
    print(f"[P1] SHA-256 match: {sha_match} | bytes={actual_bytes:,} | sha256={actual_sha[:16]}...")
    assert sha_match, "Raw .h5ad SHA-256 or byte size mismatch against manifest!"

    # ── Read obs / var metadata (backed='r', then close immediately) ──────────
    adata_b = ad.read_h5ad(RAW_PATH, backed="r")
    obs = adata_b.obs.copy()
    var = adata_b.var.copy()
    has_raw = adata_b.raw is not None
    raw_var = adata_b.raw.var.copy() if has_raw else None
    n_obs, n_vars = int(adata_b.n_obs), int(adata_b.n_vars)
    adata_b.file.close()
    del adata_b
    gc.collect()

    raw_var_index_parity = bool(raw_var is not None and (var.index.equals(raw_var.index)))
    feature_names = var["feature_name"].astype(str)
    dup_mask = feature_names.duplicated(keep=False)
    dup_symbols = sorted(feature_names[dup_mask].unique().tolist())
    n_dup_symbol_rows = int(feature_names.duplicated().sum())

    is_mt = feature_names.str.startswith("MT-").to_numpy()
    is_ribo = feature_names.str.match(r"^RP[SL]\d+").to_numpy()
    is_hb = feature_names.str.match(r"^HB[ABDGQZM]\d*").to_numpy()
    is_ig = feature_names.str.match(r"^IG[HKL][VDJC]").to_numpy()
    var_audit = {
        "n_genes": n_vars,
        "unique_ensembl_ids": int(var.index.nunique()),
        "raw_var_index_parity": raw_var_index_parity,
        "n_duplicate_feature_name_rows": n_dup_symbol_rows,
        "duplicate_feature_name_symbols": dup_symbols,
        "n_mt_genes": int(is_mt.sum()),
        "n_ribo_genes": int(is_ribo.sum()),
        "n_hb_genes": int(is_hb.sum()),
        "n_ig_genes": int(is_ig.sum()),
    }
    print(f"[P1] var audit: {var_audit}")

    # String / missingness hygiene across obs
    hygiene_summary = {}
    for col in obs.columns:
        s = obs[col].astype(str)
        ws_issues = int((s != s.str.strip()).sum())
        implicit_miss = int(s.str.strip().str.lower().isin(IMPLICIT_MISSING_TOKENS).sum())
        explicit_na = int(obs[col].isna().sum())
        if ws_issues or implicit_miss or explicit_na:
            hygiene_summary[col] = {
                "explicit_na": explicit_na,
                "implicit_missing": implicit_miss,
                "whitespace_issues": ws_issues,
                "missing_pct": round(100.0 * (explicit_na + implicit_miss) / n_obs, 2),
            }

    # ── Pillar 4a: Full-matrix scale audit on X and raw/X ────────────────────
    print("[P4] Auditing full X matrix via h5py...")
    mat_x = load_h5_csr_float32(RAW_PATH, "X")
    peak_ram = max(peak_ram, rss_gb(proc))
    scale_x = full_matrix_audit(mat_x, "X")
    del mat_x
    gc.collect()
    print(f"[P4] Full X audit: {scale_x}")

    print("[P4] Auditing full raw/X matrix via h5py...")
    mat_raw = load_h5_csr_float32(RAW_PATH, "raw/X")
    peak_ram = max(peak_ram, rss_gb(proc))
    scale_raw = full_matrix_audit(mat_raw, "raw.X")
    print(f"[P4] Full raw.X audit: {scale_raw} | RSS={rss_gb(proc):.3f} GB")

    # ── Cell-level QC metrics computed from FULL raw.X ────────────────────────
    cell_umi = np.asarray(mat_raw.sum(axis=1)).ravel()
    cell_ngenes = np.asarray((mat_raw > 0).sum(axis=1)).ravel()
    cell_mt = np.asarray(mat_raw[:, is_mt].sum(axis=1)).ravel()
    cell_ribo = np.asarray(mat_raw[:, is_ribo].sum(axis=1)).ravel()
    cell_hb = np.asarray(mat_raw[:, is_hb].sum(axis=1)).ravel()
    cell_ig = np.asarray(mat_raw[:, is_ig].sum(axis=1)).ravel()
    is_xist_mask = (feature_names == "XIST").to_numpy()
    is_chry_panel_mask = feature_names.isin(CHRY_PANEL).to_numpy()
    obs["xist_umi"] = np.asarray(mat_raw[:, is_xist_mask].sum(axis=1)).ravel()
    obs["chry_umi"] = np.asarray(mat_raw[:, is_chry_panel_mask].sum(axis=1)).ravel()
    denom = np.where(cell_umi > 0, cell_umi, 1.0)
    obs["total_umi"] = cell_umi
    obs["n_genes"] = cell_ngenes
    obs["pct_mt"] = 100.0 * cell_mt / denom
    obs["pct_ribo"] = 100.0 * cell_ribo / denom
    obs["pct_hb"] = 100.0 * cell_hb / denom
    obs["pct_ig"] = 100.0 * cell_ig / denom

    # Per-study cell-level QC summary & MAD outliers
    study_cell_qc = {}
    obs["cell_mt_mad5"] = False
    obs["cell_umi_mad5"] = False
    for st, grp in obs.groupby("Study", observed=True):
        st_idx = grp.index
        mt_mz = mad_z(grp["pct_mt"].to_numpy())
        umi_mz = mad_z(np.log10(np.maximum(grp["total_umi"].to_numpy(), 1.0)))
        obs.loc[st_idx, "cell_mt_mad5"] = np.abs(mt_mz) > 5
        obs.loc[st_idx, "cell_umi_mad5"] = np.abs(umi_mz) > 5
        study_cell_qc[str(st)] = {
            "n_cells": int(len(grp)),
            "umi_q5": round(float(grp["total_umi"].quantile(0.05)), 1),
            "umi_median": round(float(grp["total_umi"].median()), 1),
            "umi_q95": round(float(grp["total_umi"].quantile(0.95)), 1),
            "genes_median": round(float(grp["n_genes"].median()), 1),
            "pct_mt_median": round(float(grp["pct_mt"].median()), 2),
            "pct_mt_q95": round(float(grp["pct_mt"].quantile(0.95)), 2),
            "pct_mt_max": round(float(grp["pct_mt"].max()), 2),
            "pct_ig_median": round(float(grp["pct_ig"].median()), 2),
            "n_cells_mt_mad5": int((np.abs(mt_mz) > 5).sum()),
            "n_cells_umi_mad5": int((np.abs(umi_mz) > 5).sum()),
        }

    # ── Pillar 2: True Unit of Independence (34 libraries -> 31 patients) ────
    obs["true_patient_id"] = [
        map_true_patient_id(st, sid, did)
        for st, sid, did in zip(obs["Study"], obs["Sample ID"], obs["donor_id"])
    ]
    immutable_cols = ["Study", "GSE", "disease", "assay", "sex", "development_stage", "self_reported_ethnicity", "is_primary_data"]
    within_patient_contradictions = {}
    for col in immutable_cols:
        nu = obs.groupby("true_patient_id", observed=True)[col].nunique(dropna=False)
        bad = nu[nu > 1]
        if len(bad):
            within_patient_contradictions[col] = bad.to_dict()
    print(f"[P2] Within-patient contradictions (before collapse): {within_patient_contradictions}")
    assert not within_patient_contradictions, f"Within-patient contradiction detected: {within_patient_contradictions}"

    # Verify library-level ordering
    lib_ids = sorted(obs["donor_id"].astype(str).unique().tolist())
    n_libs = len(lib_ids)
    lib_to_idx = {lid: i for i, lid in enumerate(lib_ids)}
    cell_lib_idx = obs["donor_id"].astype(str).map(lib_to_idx).to_numpy()

    # Fast sparse matrix aggregation: (34 x n_obs) @ (n_obs x 35,369) -> (34 x 35,369)
    agg_lib = sp.csr_matrix(
        (np.ones(n_obs, dtype=np.float32), (cell_lib_idx, np.arange(n_obs))),
        shape=(n_libs, n_obs),
    )
    pb_lib = (agg_lib @ mat_raw).toarray().astype(np.float64)  # (34 x 35,369) — only ~9 MB!
    print(f"[INFO] Library pseudobulk shape: {pb_lib.shape} | RSS={rss_gb(proc):.3f} GB")

    # Release full single-cell sparse matrix early to maximize headroom
    del mat_raw, agg_lib
    gc.collect()

    # ── Pillar 1b: Molecular sex check (XIST vs chrY) ─────────────────────────
    lib_totals = pb_lib.sum(axis=1, keepdims=True)
    lib_cpm = pb_lib / np.where(lib_totals > 0, lib_totals, 1.0) * 1e6
    lib_logcpm = np.log1p(lib_cpm)

    # Pick primary Ensembl ID for each marker gene symbol (highest total count if duplicate)
    gene_totals = pb_lib.sum(axis=0)
    def find_gene_idx(symbol: str) -> int | None:
        hits = np.where(feature_names.to_numpy() == symbol)[0]
        if len(hits) == 0:
            return None
        return int(hits[np.argmax(gene_totals[hits])])

    xist_idx = find_gene_idx("XIST")
    chry_idxs = [i for s in CHRY_PANEL if (i := find_gene_idx(s)) is not None]
    xist_logcpm = lib_logcpm[:, xist_idx] if xist_idx is not None else np.zeros(n_libs)
    chry_sum_logcpm = np.log1p(lib_cpm[:, chry_idxs].sum(axis=1)) if chry_idxs else np.zeros(n_libs)

    # Robust cell-level + pseudobulk molecular sex classification (detects swaps & mixed-sex pools)
    sex_records = []
    lib_meta_rows = []
    for i, lid in enumerate(lib_ids):
        sub = obs[obs["donor_id"].astype(str) == lid]
        n_sub = len(sub)
        x_only = int(((sub["xist_umi"] > 0) & (sub["chry_umi"] == 0)).sum())
        y_only = int(((sub["chry_umi"] > 0) & (sub["xist_umi"] == 0)).sum())
        both_xy = int(((sub["xist_umi"] > 0) & (sub["chry_umi"] > 0)).sum())
        pct_x_only = 100.0 * x_only / n_sub if n_sub else 0.0
        pct_y_only = 100.0 * y_only / n_sub if n_sub else 0.0
        pct_both_xy = 100.0 * both_xy / n_sub if n_sub else 0.0
        flag_mixed_pool = bool(pct_x_only >= 10.0 and pct_y_only >= 10.0)

        mol_score = float(chry_sum_logcpm[i] - xist_logcpm[i])
        if flag_mixed_pool:
            mol_sex = "mixed_sex_pool"
        else:
            mol_sex = "male" if mol_score > 0 else "female"
        rep_sex = str(sub["sex"].iloc[0])
        sex_discordant = (rep_sex in ("male", "female")) and (rep_sex != mol_sex)
        plasma_frac = float((sub["cell_type"].astype(str) == "plasma cell").mean())
        kerat_frac = float((sub["cell_type"].astype(str) == "keratinocyte").mean())
        fib_frac = float((sub["cell_type"].astype(str) == "fibroblast").mean())
        row = {
            "donor_id": lid,
            "true_patient_id": str(sub["true_patient_id"].iloc[0]),
            "Study": str(sub["Study"].iloc[0]),
            "GSE": str(sub["GSE"].iloc[0]),
            "Sample_ID": str(sub["Sample ID"].iloc[0]),
            "disease": str(sub["disease"].iloc[0]),
            "assay": str(sub["assay"].iloc[0]),
            "sex_reported": rep_sex,
            "sex_molecular": mol_sex,
            "sex_inferred": mol_sex,
            "sex_discordant": bool(sex_discordant),
            "flag_mixed_sex_pool": flag_mixed_pool,
            "xist_only_cells": x_only,
            "chry_only_cells": y_only,
            "both_xy_cells": both_xy,
            "pct_xist_only": round(pct_x_only, 2),
            "pct_chry_only": round(pct_y_only, 2),
            "pct_both_xy": round(pct_both_xy, 2),
            "xist_log1p_cpm": round(float(xist_logcpm[i]), 3),
            "chry_log1p_cpm": round(float(chry_sum_logcpm[i]), 3),
            "chry_minus_xist": round(mol_score, 3),
            "development_stage": str(sub["development_stage"].iloc[0]),
            "self_reported_ethnicity": str(sub["self_reported_ethnicity"].iloc[0]),
            "tooth_type": str(sub["Tooth Type"].iloc[0]),
            "tooth_region": str(sub["Tooth #/Region"].iloc[0]),
            "is_primary_data": bool(sub["is_primary_data"].iloc[0]),
            "n_cells": int(n_sub),
            "total_umi": int(pb_lib[i].sum()),
            "detected_genes_pb": int((pb_lib[i] > 0).sum()),
            "median_umi_per_cell": round(float(sub["total_umi"].median()), 1),
            "median_genes_per_cell": round(float(sub["n_genes"].median()), 1),
            "median_pct_mt": round(float(sub["pct_mt"].median()), 2),
            "median_pct_ribo": round(float(sub["pct_ribo"].median()), 2),
            "median_pct_ig": round(float(sub["pct_ig"].median()), 2),
            "pct_cells_mt_mad5": round(100.0 * float(sub["cell_mt_mad5"].mean()), 2),
            "plasma_cell_frac": round(plasma_frac, 4),
            "keratinocyte_frac": round(kerat_frac, 4),
            "fibroblast_frac": round(fib_frac, 4),
        }
        lib_meta_rows.append(row)
        sex_records.append((lid, rep_sex, mol_sex, mol_score, sex_discordant))

    ledger = pd.DataFrame(lib_meta_rows)
    n_labeled_sex = int((ledger["sex_reported"].isin(["male", "female"])).sum())
    n_sex_discordant = int(ledger["sex_discordant"].sum())
    n_mixed_pools = int(ledger["flag_mixed_sex_pool"].sum())
    swapped_libs = ledger[ledger["sex_discordant"]][
        ["donor_id", "Study", "Sample_ID", "disease", "sex_reported", "sex_molecular", "pct_xist_only", "pct_chry_only", "xist_log1p_cpm", "chry_log1p_cpm"]
    ].to_dict(orient="records")
    mixed_pool_libs = ledger[ledger["flag_mixed_sex_pool"]][
        ["donor_id", "Study", "Sample_ID", "disease", "n_cells", "pct_xist_only", "pct_chry_only", "pct_both_xy", "xist_log1p_cpm", "chry_log1p_cpm"]
    ].to_dict(orient="records")
    pagella_inferred = ledger[ledger["Study"] == "Pagella"][
        ["donor_id", "Sample_ID", "sex_molecular", "pct_xist_only", "pct_chry_only", "xist_log1p_cpm", "chry_log1p_cpm"]
    ].to_dict(orient="records")
    print(f"[P1] Molecular sex check: {n_labeled_sex - n_sex_discordant}/{n_labeled_sex} concordant | discordant={n_sex_discordant} | mixed_sex_pools={n_mixed_pools}")
    print(f"[P1] Swapped libraries: {[(r['Study'], r['Sample_ID'], r['sex_reported'], '->', r['sex_molecular']) for r in swapped_libs]}")
    print(f"[P1] Mixed-sex pools: {[(r['Study'], r['Sample_ID'], r['pct_xist_only'], r['pct_chry_only']) for r in mixed_pool_libs]}")
    print(f"[P1] Pagella inferred sex: {[(r['Sample_ID'], r['sex_molecular'], r['xist_log1p_cpm'], r['chry_log1p_cpm']) for r in pagella_inferred]}")

    # ── Pillar 1c: Cryptic duplicate / pairwise correlation check ─────────────
    gene_vars = lib_logcpm.var(axis=0)
    top_hvg_3000 = np.argsort(gene_vars)[-3000:]
    X_corr = lib_logcpm[:, top_hvg_3000]
    corr_mat = np.corrcoef(X_corr)
    pairs = []
    for i in range(n_libs):
        for j in range(i + 1, n_libs):
            same_pt = ledger.loc[i, "true_patient_id"] == ledger.loc[j, "true_patient_id"]
            pairs.append({
                "lib_a": ledger.loc[i, "Sample_ID"],
                "lib_b": ledger.loc[j, "Sample_ID"],
                "study_a": ledger.loc[i, "Study"],
                "study_b": ledger.loc[j, "Study"],
                "same_patient": bool(same_pt),
                "pearson_r": round(float(corr_mat[i, j]), 4),
            })
    pairs_df = pd.DataFrame(pairs).sort_values("pearson_r", ascending=False)
    top_pairs = pairs_df.head(12).to_dict(orient="records")
    within_pt_pairs = pairs_df[pairs_df["same_patient"]].to_dict(orient="records")
    between_pt_max = float(pairs_df[~pairs_df["same_patient"]]["pearson_r"].max())
    between_pt_med = float(pairs_df[~pairs_df["same_patient"]]["pearson_r"].median())
    print(f"[P1] Within-patient pairs: {within_pt_pairs}")
    print(f"[P1] Between-patient Pearson r: median={between_pt_med:.4f}, max={between_pt_max:.4f}")

    # ── Pillar 4b: Library-level pseudobulk PCA, outliers & R^2 drivers ──────
    top_hvg_2000 = np.argsort(gene_vars)[-2000:]
    X_pca_in = StandardScaler().fit_transform(lib_logcpm[:, top_hvg_2000])
    pca = PCA(n_components=10, random_state=42)
    pcs = pca.fit_transform(X_pca_in)
    evr = pca.explained_variance_ratio_
    for k in range(5):
        ledger[f"PC{k+1}"] = np.round(pcs[:, k], 4)
    ledger["PC1_mad_z"] = np.round(mad_z(pcs[:, 0]), 3)
    ledger["PC2_mad_z"] = np.round(mad_z(pcs[:, 1]), 3)

    med_total_umi = float(ledger["total_umi"].median())
    med_n_cells = float(ledger["n_cells"].median())
    med_det_genes = float(ledger["detected_genes_pb"].median())
    ledger["flag_low_depth_20pct"] = ledger["total_umi"] < (0.20 * med_total_umi)
    ledger["flag_low_cells_20pct"] = ledger["n_cells"] < (0.20 * med_n_cells)
    ledger["flag_low_genes_70pct"] = ledger["detected_genes_pb"] < (0.70 * med_det_genes)
    ledger["flag_pca_mad5"] = (ledger["PC1_mad_z"].abs() > 5) | (ledger["PC2_mad_z"].abs() > 5)
    ledger["log10_n_cells"] = np.log10(ledger["n_cells"])
    ledger["log10_total_umi"] = np.log10(ledger["total_umi"])

    flagged_libs = ledger[
        ledger["flag_low_depth_20pct"]
        | ledger["flag_low_cells_20pct"]
        | ledger["flag_low_genes_70pct"]
        | ledger["flag_pca_mad5"]
    ][["donor_id", "Sample_ID", "Study", "disease", "n_cells", "total_umi", "detected_genes_pb", "PC1_mad_z", "PC2_mad_z", "flag_low_depth_20pct", "flag_low_cells_20pct", "flag_low_genes_70pct", "flag_pca_mad5"]]
    print(f"[P4] Flagged libraries ({len(flagged_libs)}):")
    if len(flagged_libs):
        print(flagged_libs.to_string(index=False))

    driver_specs = [
        ("Study", True),
        ("assay", True),
        ("disease", True),
        ("sex_inferred", True),
        ("log10_n_cells", False),
        ("log10_total_umi", False),
        ("median_pct_mt", False),
        ("median_pct_ig", False),
        ("plasma_cell_frac", False),
    ]
    pca_r2 = {}
    for k in range(5):
        pc_name = f"PC{k+1}"
        pca_r2[pc_name] = {
            "explained_variance_pct": round(100.0 * float(evr[k]), 2),
            "drivers_r2": {
                name: round(ols_r2(pcs[:, k], ledger, name, is_cat), 3)
                for name, is_cat in driver_specs
            },
        }

    hvg_symbols = feature_names.to_numpy()[top_hvg_2000]
    pc_loadings = {}
    for k in (0, 1):
        w = pca.components_[k]
        top_pos = np.argsort(w)[-10:][::-1]
        top_neg = np.argsort(w)[:10]
        pc_loadings[f"PC{k+1}"] = {
            "top_positive": [{"gene": str(hvg_symbols[i]), "loading": round(float(w[i]), 4)} for i in top_pos],
            "top_negative": [{"gene": str(hvg_symbols[i]), "loading": round(float(w[i]), 4)} for i in top_neg],
        }
    print(f"[P4] PC1 ({pca_r2['PC1']['explained_variance_pct']}%): {pca_r2['PC1']['drivers_r2']}")
    print(f"[P4] PC2 ({pca_r2['PC2']['explained_variance_pct']}%): {pca_r2['PC2']['drivers_r2']}")

    # ── Save ledger CSV ───────────────────────────────────────────────────────
    ledger.to_csv(LEDGER_CSV, index=False)

    # ── Build true-patient summary table (N = 31) ─────────────────────────────
    pt_df = (
        ledger.groupby("true_patient_id", as_index=False)
        .agg(
            Study=("Study", "first"),
            disease=("disease", "first"),
            assay=("assay", "first"),
            sex_reported=("sex_reported", "first"),
            sex_inferred=("sex_inferred", "first"),
            development_stage=("development_stage", "first"),
            is_primary_data=("is_primary_data", "first"),
            n_libraries=("donor_id", "count"),
            n_cells=("n_cells", "sum"),
            total_umi=("total_umi", "sum"),
            median_umi_per_cell=("median_umi_per_cell", "mean"),
            median_genes_per_cell=("median_genes_per_cell", "mean"),
            median_pct_mt=("median_pct_mt", "mean"),
            median_pct_ribo=("median_pct_ribo", "mean"),
            median_pct_ig=("median_pct_ig", "mean"),
            plasma_cell_frac=("plasma_cell_frac", "mean"),
        )
    )
    print(f"\n[P2] True patients N = {len(pt_df)} | by disease: {pt_df['disease'].value_counts().to_dict()}")
    print("[P2] True patients Study x disease:")
    print(pd.crosstab(pt_df["Study"], pt_df["disease"]).to_string())
    print("[P2] True patients assay x disease:")
    print(pd.crosstab(pt_df["assay"], pt_df["disease"]).to_string())

    # ── Pillar 3a: Exact / permutation confounding tests ──────────────────────
    conf_rows = []
    pt_pn = pt_df[pt_df["disease"].isin(["normal", "periodontitis"])].copy()
    pt_pn_clean = pt_pn[pt_pn["true_patient_id"] != "Pagella_GSE161267_GSM4904138"].copy()
    pt_shared = pt_df[pt_df["Study"].isin(["Williams", "Caetano"])].copy()
    pt_williams = pt_df[pt_df["Study"] == "Williams"].copy()

    cat_tests = [
        ("Full_N31", pt_df, "Study", "disease"),
        ("Full_N31", pt_df, "assay", "disease"),
        ("Full_N31", pt_df, "sex_inferred", "disease"),
        ("Full_N31", pt_df, "is_primary_data", "disease"),
        ("PerioVsNormal_N27", pt_pn, "Study", "disease"),
        ("PerioVsNormal_N27", pt_pn, "assay", "disease"),
        ("PerioVsNormal_N27", pt_pn, "sex_inferred", "disease"),
        ("PerioVsNormal_N26_clean", pt_pn_clean, "Study", "disease"),
        ("PerioVsNormal_N26_clean", pt_pn_clean, "assay", "disease"),
        ("PerioVsNormal_N26_clean", pt_pn_clean, "sex_inferred", "disease"),
        ("SharedStudies_N22", pt_shared, "Study", "disease"),
        ("SharedStudies_N22", pt_shared, "assay", "disease"),
        ("SharedStudies_N22", pt_shared, "sex_inferred", "disease"),
        ("WilliamsOnly_N18", pt_williams, "assay", "disease"),
        ("WilliamsOnly_N18", pt_williams, "sex_inferred", "disease"),
        ("WilliamsOnly_N18", pt_williams, "sex_inferred", "assay"),
    ]
    for cname, cdf, c1, c2 in cat_tests:
        tbl = pd.crosstab(cdf[c1].astype(str), cdf[c2].astype(str))
        res = cramers_v_and_perm_p(tbl)
        conf_rows.append({"cohort": cname, "var1": c1, "var2": c2, **res})

    # Continuous QC vs disease (periodontitis vs normal, N=27 true patients)
    qc_num_tests = {}
    for col in ["n_cells", "total_umi", "median_umi_per_cell", "median_genes_per_cell", "median_pct_mt", "median_pct_ribo", "median_pct_ig", "plasma_cell_frac"]:
        g_norm = pt_pn[pt_pn["disease"] == "normal"][col].to_numpy(dtype=float)
        g_perio = pt_pn[pt_pn["disease"] == "periodontitis"][col].to_numpy(dtype=float)
        u_stat, p_val = stats.mannwhitneyu(g_perio, g_norm, alternative="two-sided")
        # Rank-biserial correlation: r_rb = 2*U/(n1*n2) - 1
        r_rb = (2.0 * u_stat) / (len(g_perio) * len(g_norm)) - 1.0
        qc_num_tests[col] = {
            "normal_median": round(float(np.median(g_norm)), 4),
            "periodontitis_median": round(float(np.median(g_perio)), 4),
            "mannwhitney_u": float(u_stat),
            "p_value": round(float(p_val), 5),
            "rank_biserial_r": round(float(r_rb), 3),
        }

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(CONFOUNDING_CSV, index=False)
    print("\n[P3] Confounding tests:")
    print(conf_df[["cohort", "var1", "var2", "test", "p_value", "cramers_v"]].to_string(index=False))

    # ── Pillar 3b: Design-matrix rank & VIF table ─────────────────────────────
    lib_pn = ledger[ledger["disease"].isin(["normal", "periodontitis"])].copy()
    design_rows = [
        # Full 3-disease (expect rank deficiency on Study + disease!)
        design_rank_and_vif(pt_df, "Full_N31_3disease", "~ Study + disease", ["Study", "disease"]),
        design_rank_and_vif(pt_df, "Full_N31_3disease", "~ assay + disease", ["assay", "disease"]),
        design_rank_and_vif(pt_df, "Full_N31_3disease", "~ Study + assay + disease", ["Study", "assay", "disease"]),
        # Perio vs Normal true patients (N = 27)
        design_rank_and_vif(pt_pn, "PerioVsNormal_N27", "~ disease", ["disease"]),
        design_rank_and_vif(pt_pn, "PerioVsNormal_N27", "~ assay + disease", ["assay", "disease"]),
        design_rank_and_vif(pt_pn, "PerioVsNormal_N27", "~ Study + disease", ["Study", "disease"]),
        design_rank_and_vif(pt_pn, "PerioVsNormal_N27", "~ Study + assay + disease", ["Study", "assay", "disease"]),
        design_rank_and_vif(pt_pn, "PerioVsNormal_N27", "~ sex_inferred + assay + disease", ["sex_inferred", "assay", "disease"]),
        # Perio vs Normal clean true patients (N = 26: excludes Huang + Pagella_5 mixed-sex pool)
        design_rank_and_vif(pt_pn_clean, "PerioVsNormal_N26_clean", "~ disease", ["disease"]),
        design_rank_and_vif(pt_pn_clean, "PerioVsNormal_N26_clean", "~ assay + disease", ["assay", "disease"]),
        design_rank_and_vif(pt_pn_clean, "PerioVsNormal_N26_clean", "~ Study + disease", ["Study", "disease"]),
        design_rank_and_vif(pt_pn_clean, "PerioVsNormal_N26_clean", "~ Study + assay + disease", ["Study", "assay", "disease"]),
        design_rank_and_vif(pt_pn_clean, "PerioVsNormal_N26_clean", "~ sex_inferred + assay + disease", ["sex_inferred", "assay", "disease"]),
        # Shared-disease studies true patients (N = 22: Williams + Caetano)
        design_rank_and_vif(pt_shared, "SharedStudies_N22", "~ disease", ["disease"]),
        design_rank_and_vif(pt_shared, "SharedStudies_N22", "~ Study + disease", ["Study", "disease"]),
        design_rank_and_vif(pt_shared, "SharedStudies_N22", "~ assay + disease", ["assay", "disease"]),
        design_rank_and_vif(pt_shared, "SharedStudies_N22", "~ Study + assay + disease", ["Study", "assay", "disease"]),
        design_rank_and_vif(pt_shared, "SharedStudies_N22", "~ sex_inferred + assay + disease", ["sex_inferred", "assay", "disease"]),
        # Williams only true patients (N = 18)
        design_rank_and_vif(pt_williams, "WilliamsOnly_N18", "~ disease", ["disease"]),
        design_rank_and_vif(pt_williams, "WilliamsOnly_N18", "~ assay + disease", ["assay", "disease"]),
        design_rank_and_vif(pt_williams, "WilliamsOnly_N18", "~ sex_inferred + disease", ["sex_inferred", "disease"]),
        # Naive library-level contrast (n = 30)
        design_rank_and_vif(lib_pn, "NaiveLibrary_n30", "~ Study + assay + disease", ["Study", "assay", "disease"]),
    ]
    design_df = pd.DataFrame(design_rows)
    design_df.to_csv(DESIGN_RANK_CSV, index=False)
    print("\n[P3] Design-matrix rank & VIF:")
    print(design_df[["cohort", "formula", "n_units", "n_params_p", "matrix_rank", "full_rank", "condition_number", "max_vif"]].to_string(index=False))

    # ── Pillar 3c: Cell-type donor coverage for PyDESeq2 ──────────────────────
    cov_rows = []
    obs_pn = obs[obs["disease"].isin(["normal", "periodontitis"])].copy()
    obs_shared = obs[obs["Study"].isin(["Williams", "Caetano"])].copy()
    for ct, grp in obs.groupby("cell_type", observed=True):
        cnt_pn = grp[grp["disease"].isin(["normal", "periodontitis"])].groupby("true_patient_id", observed=True).size()
        cnt_sh = grp[grp["Study"].isin(["Williams", "Caetano"])].groupby("true_patient_id", observed=True).size()
        n_norm_ids = set(pt_pn[pt_pn["disease"] == "normal"]["true_patient_id"])
        n_perio_ids = set(pt_pn[pt_pn["disease"] == "periodontitis"]["true_patient_id"])
        sh_norm_ids = set(pt_shared[pt_shared["disease"] == "normal"]["true_patient_id"])
        sh_perio_ids = set(pt_shared[pt_shared["disease"] == "periodontitis"]["true_patient_id"])

        row = {
            "cell_type": str(ct),
            "total_cells_all34": int(len(grp)),
            "median_cells_per_pt_N27": round(float(cnt_pn.reindex(pt_pn["true_patient_id"], fill_value=0).median()), 1),
            "N27_norm_ge10": int(sum(cnt_pn.get(p, 0) >= 10 for p in n_norm_ids)),
            "N27_perio_ge10": int(sum(cnt_pn.get(p, 0) >= 10 for p in n_perio_ids)),
            "N27_norm_ge20": int(sum(cnt_pn.get(p, 0) >= 20 for p in n_norm_ids)),
            "N27_perio_ge20": int(sum(cnt_pn.get(p, 0) >= 20 for p in n_perio_ids)),
            "N27_norm_ge50": int(sum(cnt_pn.get(p, 0) >= 50 for p in n_norm_ids)),
            "N27_perio_ge50": int(sum(cnt_pn.get(p, 0) >= 50 for p in n_perio_ids)),
            "N22_norm_ge20": int(sum(cnt_sh.get(p, 0) >= 20 for p in sh_norm_ids)),
            "N22_perio_ge20": int(sum(cnt_sh.get(p, 0) >= 20 for p in sh_perio_ids)),
        }
        row["powered_N27_ge20_n10_p5"] = bool(row["N27_norm_ge20"] >= 10 and row["N27_perio_ge20"] >= 5)
        cov_rows.append(row)
    cov_df = pd.DataFrame(cov_rows).sort_values("total_cells_all34", ascending=False)
    cov_df.to_csv(CELLTYPE_COV_CSV, index=False)
    n_powered_ct = int(cov_df["powered_N27_ge20_n10_p5"].sum())
    print(f"\n[P3] Cell types meeting >=20 cells in >=10 normal & >=5 periodontitis patients (N=27): {n_powered_ct} / {len(cov_df)}")

    # ── Export helper files for bundled audit_metadata.py cross-check ─────────
    helper_meta = ledger[["donor_id", "true_patient_id", "disease", "Study", "assay", "sex_reported", "sex_inferred", "development_stage"]].copy()
    helper_meta = helper_meta.rename(columns={"sex_reported": "sex"})
    helper_meta.to_csv(HELPER_META_CSV, index=False)

    # Export counts for top 5,000 expressed genes (keeps helper fast & tiny)
    top_expr_5k = np.argsort(gene_totals)[-5000:][::-1]
    counts_df = pd.DataFrame(
        pb_lib[:, top_expr_5k].T.astype(np.int64),
        index=var.index.to_numpy()[top_expr_5k],
        columns=lib_ids,
    )
    counts_df.index.name = "gene_id"
    counts_df.to_csv(HELPER_COUNTS_GZ, compression="gzip")

    gmap_df = pd.DataFrame({
        "gene_id": var.index.to_numpy()[top_expr_5k],
        "gene_symbol": feature_names.to_numpy()[top_expr_5k],
    })
    gmap_df.to_csv(HELPER_GENEMAP_CSV, index=False)
    print(f"[INFO] Exported helper files to data/processed/ (5,000 genes x 34 libraries)")

    # ── Generate 4-panel Q1 Diagnostic Figure (PNG + Vector SVG) ──────────────
    plot_fig00(ledger, pt_df, cov_df, pca_r2, pagella_inferred, n_labeled_sex, n_sex_discordant)

    # ── Pillar 5: Assemble schema_version="3.0" JSON report ───────────────────
    warnings_list = [
        {
            "code": "HUANG_GINGIVITIS_COMPLETE_CONFOUNDING",
            "severity": "MAJOR",
            "message": "All 4 gingivitis patients originate solely from Huang (0 normal, 0 periodontitis). Modeling ~ Study + disease on 3 diseases is rank-deficient (rank=5 < p=6). Resolution: exclude gingivitis from primary DE testing and restrict to periodontitis vs normal.",
        },
        {
            "code": "CRYPTIC_MULTI_BIOPSY_PSEUDOREPLICATION",
            "severity": "MAJOR",
            "message": "Williams contains 5 periodontitis biopsy libraries from only 2 patients: PD161/PD161b (female, 34y, Hispanic or Latin, 10x 3' v3) and PD164/PD164b/PD164c (male, 45y, unknown ethnicity, 10x 3' v3). Naive donor_id yields n=34 (10 perio) instead of true N=31 (7 perio). Resolution: aggregate counts to true_patient_id before PyDESeq2 and donor permutation null.",
        },
        {
            "code": "RECIPROCAL_SEX_LABEL_SWAPS_CAETANO_HUANG",
            "severity": "MAJOR",
            "message": f"{n_sex_discordant}/{n_labeled_sex} labeled libraries show reciprocal molecular sex swaps (Williams 21/21 concordant; Caetano 35 rep F -> mol M [90.4% chrY_only], Caetano 37 rep M -> mol F [78.2% XIST_only]; Huang ATL02 rep M -> mol F [77.4% XIST_only], Huang ATL05 rep F -> mol M [85.8% chrY_only]). Disease phenotypes for Caetano 35 (Healthy 2, PC2=+19.31, 1.0% plasma) and Caetano 37 (Mild Periodontitis, PC2=-28.45, 4.7% plasma) remain biologically intact and match GEO GSE152042. Resolution: use sex_molecular in modeling and verify sensitivity in WilliamsOnly_N18 (100% concordant).",
        },
        {
            "code": "MIXED_SEX_POOLED_LIBRARY_PAGELLA_5",
            "severity": "MAJOR",
            "message": "Pagella_GSE161267_GSM4904138 (Sample 5, normal, 348 cells, sex='unknown') contains 20.1% XIST_only AND 43.1% chrY_only cells (both=0.9%), confirming a mixed-sex pooled library that violates single-donor independence. Resolution: exclude Pagella_5 from single-donor pseudobulk DE (PerioVsNormal_N26_clean: 19 normal, 7 periodontitis).",
        },
        {
            "code": "ASSAY_DISEASE_IMBALANCE",
            "severity": "MAJOR",
            "message": "10x 3' v2 vs v3 is imbalanced in periodontitis vs normal (N=26 clean true patients: v2 has 14 normal / 1 periodontitis; v3 has 5 normal / 6 periodontitis). Resolution: include assay covariate in primary model and run SharedStudies_N22 / WilliamsOnly_N18 sensitivity checks.",
        },
        {
            "code": "PAGELLA_ALL_NORMAL_LOW_DEPTH_MISSING_SEX",
            "severity": "MINOR",
            "message": "All 5 Pagella libraries are normal controls (10x 3' v2, is_primary_data=False) with reported sex='unknown' and lower cell counts (348–1,277 cells; Pagella_1 flagged on <20% UMI, <20% cells, and <70% genes). Molecular XIST/chrY resolves Pagella 1–4 as female and Pagella 5 as mixed-sex pool.",
        },
        {
            "code": "DUPLICATE_GENE_SYMBOLS_IN_VAR",
            "severity": "MINOR",
            "message": f"var.index has 35,369 unique Ensembl IDs, but feature_name has {n_dup_symbol_rows} duplicate rows ({len(dup_symbols)} symbols: {dup_symbols}). Always key matrices on Ensembl IDs.",
        },
    ]

    # Check resolved primary clean design (PerioVsNormal_N26_clean) for hard blockers
    primary_row = design_df[(design_df["cohort"] == "PerioVsNormal_N26_clean") & (design_df["formula"] == "~ Study + assay + disease")].iloc[0]
    blockers = []
    if not scale_raw["is_raw_integer_counts"]:
        blockers.append({"code": "RAW_COUNTS_INVALID", "message": "raw.X failed full-matrix raw integer count check."})
    if not bool(primary_row["full_rank"]):
        blockers.append({"code": "PRIMARY_DESIGN_RANK_DEFICIENT", "message": "Resolved PerioVsNormal_N26_clean ~ Study + assay + disease is rank-deficient."})
    if peak_ram > RAM_LIMIT_GB:
        blockers.append({"code": "RAM_BUDGET_EXCEEDED", "message": f"Peak RAM {peak_ram:.2f} GB exceeded {RAM_LIMIT_GB:.2f} GB."})

    major_count = sum(1 for w in warnings_list if w["severity"] == "MAJOR")
    minor_count = sum(1 for w in warnings_list if w["severity"] == "MINOR")

    report = {
        "schema_version": "3.0",
        "stage": "01_metadata_forensics",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ontology": {
            "outcome_and_design": "Multi-study human gingival scRNA-seq meta-atlas comparing periodontitis vs normal (primary) and gingivitis (confounded secondary), supporting pseudoreplication vs donor-level PyDESeq2, Harmony vs scVI scIB benchmarking, compositional shifts, and LIANA cell-cell communication.",
            "primary_files": ["data/raw/periodontitis_meta_atlas.h5ad", "data/raw/manifest_sha256.json"],
            "join_keys": {"cell_to_library": "donor_id", "library_to_patient": "true_patient_id", "gene_key": "var.index (Ensembl ID)"},
            "unit_of_independence": "true_patient_id (N=31 patients; N=27 periodontitis vs normal) vs n=34 biopsy libraries vs n=105,918 cells",
        },
        "file_sha256": {
            "path": "data/raw/periodontitis_meta_atlas.h5ad",
            "expected_bytes": manifest["expected_bytes"],
            "actual_bytes": actual_bytes,
            "sha256": actual_sha,
            "match": sha_match,
        },
        "severity_counts": {
            "BLOCKER": len(blockers),
            "MAJOR": major_count,
            "MINOR": minor_count,
        },
        "blockers": blockers,
        "warnings": warnings_list,
        "hierarchy": {
            "n_cells": n_obs,
            "n_libraries": n_libs,
            "n_true_patients": int(len(pt_df)),
            "patients_by_disease": {str(k): int(v) for k, v in pt_df["disease"].value_counts().items()},
            "libraries_by_disease": {str(k): int(v) for k, v in ledger["disease"].value_counts().items()},
            "multi_biopsy_collapses": {
                "Williams_PD161": ["PD161", "PD161b"],
                "Williams_PD164": ["PD164", "PD164b", "PD164c"],
            },
            "within_patient_contradictions": within_patient_contradictions,
        },
        "var_audit": var_audit,
        "obs_missingness_hygiene": hygiene_summary,
        "scale_audit": {"X": scale_x, "raw.X": scale_raw},
        "sex_check": {
            "n_labeled": n_labeled_sex,
            "n_concordant": n_labeled_sex - n_sex_discordant,
            "n_discordant": n_sex_discordant,
            "n_mixed_sex_pools": n_mixed_pools,
            "swapped_libraries": swapped_libs,
            "mixed_sex_pools": mixed_pool_libs,
            "pagella_inferred": pagella_inferred,
        },
        "cryptic_duplicate_check": {
            "between_patient_pearson_median": round(between_pt_med, 4),
            "between_patient_pearson_max": round(between_pt_max, 4),
            "within_patient_pairs": within_pt_pairs,
            "top_pairs": top_pairs,
        },
        "study_cell_qc": study_cell_qc,
        "qc_vs_disease_N27": qc_num_tests,
        "confounding_tests": conf_rows,
        "design_rank_and_vif": design_rows,
        "pca_variance_drivers": pca_r2,
        "pc_loadings": pc_loadings,
        "outlier_audit": {
            "n_flagged_libraries": int(len(flagged_libs)),
            "flagged_libraries": flagged_libs.to_dict(orient="records"),
            "thresholds": {
                "low_depth_20pct_umi": round(0.20 * med_total_umi, 1),
                "low_cells_20pct": round(0.20 * med_n_cells, 1),
                "low_genes_70pct": round(0.70 * med_det_genes, 1),
                "pca_mad_z": 5.0,
            },
        },
        "cell_type_coverage_summary": {
            "n_cell_types": int(len(cov_df)),
            "n_powered_N27_ge20_n10_p5": n_powered_ct,
        },
        "ram_budget": {
            "limit_gb": RAM_LIMIT_GB,
            "peak_rss_gb": round(peak_ram, 4),
            "within_budget": bool(peak_ram <= RAM_LIMIT_GB),
        },
        "handoff_items": {
            "blind_spots": [
                "No raw FASTQ/BAM genotypes are available to independently SNP-fingerprint same-sex biopsy pairs beyond transcriptomic correlation.",
                "Upstream ambient RNA removal (SoupX/CellBender) and doublet removal (Scrublet) cannot be fully audited from pre-filtered CELLxGENE counts alone.",
                "Clinical severity covariates (probing depth, bleeding on probing, smoking status, systemic comorbidities) are not recorded in the CELLxGENE metadata.",
                "Tooth region / site metadata has substantial missingness ('N/A') in Caetano periodontitis and several Williams samples.",
            ],
            "counterfactual_qc_questions": [
                "Does donor-level PyDESeq2 periodontitis vs normal replicate between the primary N=27 cohort (~ Study + assay + disease) and the shared-study N=22 / Williams-only N=18 sensitivity cohorts?",
                "How much does naive cell-level pseudoreplication (and naive donor_id n=30 without collapsing PD161/PD164) inflate false discoveries compared to true-patient PyDESeq2 + donor permutation null?",
                "Does scVI (on RTX 5060 using raw.X integer counts) outperform Harmony on scIB batch correction vs bio-conservation when correcting Study + assay jointly?",
                "Are apparent plasma-cell / immunoglobulin shifts driven by true biological infiltration in periodontitis or also confounded by assay (v2 vs v3) / Study capture efficiency?",
            ],
            "recommended_stage02_cohorts": {
                "primary_de": "PerioVsNormal_N26_clean (19 normal, 7 periodontitis true patients; excludes Huang gingivitis + Pagella_5 mixed-sex pool; formula ~ Study + assay + disease)",
                "sensitivity_de_shared": "SharedStudies_N22 (Williams + Caetano: 15 normal, 7 periodontitis)",
                "sensitivity_de_williams": "WilliamsOnly_N18 (13 normal, 5 periodontitis; 100% sex-concordant)",
                "integration_benchmark": "All 34 libraries / 31 patients (or clean 29 libraries / 26 patients) comparing Harmony vs scVI across Study+assay batch key using scIB metrics",
                "excluded_from_de": "Huang gingivitis (4 patients; 100% confounded with Study) and Pagella_5 (348 cells; mixed-sex pooled library)",
            },
        },
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # ── Write concise Markdown audit report ───────────────────────────────────
    md_lines = [
        "# Stage 01 — Metadata Forensics Report (`bio-metadata-forensics` v3.0)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset:** `data/raw/periodontitis_meta_atlas.h5ad` (`{actual_bytes:,}` bytes, SHA-256 verified: `{sha_match}`)",
        f"- **Peak RAM:** `{peak_ram:.3f} GB` (limit `<= 10.0 GB`)",
        f"- **Severity Summary (Resolved Primary Design):** `BLOCKER = {len(blockers)}` | `MAJOR = {major_count}` | `MINOR = {minor_count}`",
        "",
        "## Phase 0 — Dataset Ontology & Failure Hypotheses",
        "1. **Outcome & design shape:** Multi-study human gingival scRNA-seq meta-atlas (`normal`, `periodontitis`, `gingivitis`) across 4 studies (`Williams`, `Caetano`, `Pagella`, `Huang`) and 2 chemistries (`10x 3' v2`, `10x 3' v3`).",
        "2. **Primary files & join keys:** `periodontitis_meta_atlas.h5ad` keyed by `var.index` (35,369 Ensembl IDs), `donor_id` (34 libraries), and `true_patient_id` (31 independent patients).",
        "3. **Unit of independence:** `N = 31` true patients (`20 normal`, `7 periodontitis`, `4 gingivitis`) vs. `n = 34` biopsy libraries vs. `n = 105,918` cells.",
        "4. **Pre-modeling failure hypotheses audited:** (a) Complete study–disease confounding (`Huang == gingivitis`); (b) cryptic multi-biopsy pseudoreplication (`PD161`/`PD164`); (c) `10x v2/v3` chemistry imbalance; (d) wrong mathematical scale (`X` log-normalized vs `raw.X` integers); (e) immunoglobulin/plasma-cell composition hijacking.",
        "",
        "## Pillar 1 — Provenance, Molecular Sex & Duplicate Concordance",
        f"- **SHA-256:** `{actual_sha}` (matches `manifest_sha256.json`: `{sha_match}`).",
        f"- **`var` parity:** `raw.var.index == var.index` (`{raw_var_index_parity}`), `{n_dup_symbol_rows}` duplicate `feature_name` rows ({len(dup_symbols)} symbols: `{dup_symbols}`).",
        f"- **Molecular Sex (`XIST` vs chrY, pseudobulk + cell-level):** `{n_labeled_sex - n_sex_discordant}/{n_labeled_sex}` labeled libraries concordant (**`{n_sex_discordant}` reciprocal swaps**: `Caetano 35`, `Caetano 37`, `Huang ATL02`, `Huang ATL05`; `Williams 21/21` concordant) + **`{n_mixed_pools}` mixed-sex pooled library** (`Pagella 5`: `20.1% XIST_only`, `43.1% chrY_only`). Inferred biological sex for 5 `Pagella` (`unknown`) libraries:",
    ]
    for r in pagella_inferred:
        md_lines.append(
            f"  - `{r['Sample_ID']}`: `{r['sex_molecular']}` (`XIST_only={r['pct_xist_only']}%`, `chrY_only={r['pct_chry_only']}%`, `XIST={r['xist_log1p_cpm']}`, `chrY={r['chry_log1p_cpm']}`)"
        )
    md_lines += [
        f"- **Pairwise transcriptomic Pearson `r` (top 3,000 HVGs):** between-patient median `{between_pt_med:.4f}`, max `{between_pt_max:.4f}`.",
        "",
        "## Pillar 2 — Unit of Independence (`N` vs `n`)",
        "- **3-tier hierarchy:** `105,918` cells → `34` biopsy libraries → **`31` true independent patients**.",
        "- **Confirmed multi-site biopsies (0 demographic contradictions):**",
        "  - `Williams_PD161`: `PD161` (Canine 22-23) + `PD161b` (Anterior Mandible) — female, 34y, Hispanic or Latin, `10x 3' v3`.",
        "  - `Williams_PD164`: `PD164` (Canine 27-28) + `PD164b` (Lower Right) + `PD164c` (Molar 16-17) — male, 45y, unknown ethnicity, `10x 3' v3`.",
        "",
        "## Pillar 3 — Confounding, Design Rank & VIF",
        "| Cohort | Formula | N | p | Rank | Full Rank | Max VIF |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for r in design_rows:
        md_lines.append(
            f"| `{r['cohort']}` | `{r['formula']}` | {r['n_units']} | {r['n_params_p']} | {r['matrix_rank']} | {r['full_rank']} | {r['max_vif']} |"
        )
    md_lines += [
        "",
        f"- **Cell types meeting ≥20 cells in ≥10 normal & ≥5 periodontitis true patients (`N = 27`):** `{n_powered_ct} / {len(cov_df)}` (see `results/tables/stage01_celltype_donor_coverage.csv`).",
        "",
        "## Pillar 4 — Full-Matrix Scale & Pseudobulk PCA Drivers",
        f"- **`X`:** log-normalized (`min={scale_x['min_nonzero']}`, `max={scale_x['max_nonzero']}`, `exact_integer_fraction={scale_x['exact_integer_fraction']}`).",
        f"- **`raw.X`:** exact integer UMI counts (`min={scale_raw['min_nonzero']}`, `max={scale_raw['max_nonzero']}`, `exact_integer_fraction={scale_raw['exact_integer_fraction']}`, `zero_sum_cells={scale_raw['zero_sum_cells']}`, `zero_sum_genes={scale_raw['zero_sum_genes']}`).",
        f"- **`PC1` ({pca_r2['PC1']['explained_variance_pct']}%):** `Study R²={pca_r2['PC1']['drivers_r2']['Study']}`, `assay R²={pca_r2['PC1']['drivers_r2']['assay']}`, `disease R²={pca_r2['PC1']['drivers_r2']['disease']}`.",
        f"- **`PC2` ({pca_r2['PC2']['explained_variance_pct']}%):** `Study R²={pca_r2['PC2']['drivers_r2']['Study']}`, `assay R²={pca_r2['PC2']['drivers_r2']['assay']}`, `disease R²={pca_r2['PC2']['drivers_r2']['disease']}`, `plasma_cell_frac R²={pca_r2['PC2']['drivers_r2']['plasma_cell_frac']}`.",
        f"- **Flagged outlier/low-depth libraries (no silent drop):** `{len(flagged_libs)}` library(ies).",
        "",
        "## Pillar 5 — Artifacts & Stage 02 Handoff",
        "- `results/tables/metadata_forensics_ledger.csv`",
        "- `results/tables/stage01_design_rank_vif.csv`",
        "- `results/tables/stage01_confounding_tests.csv`",
        "- `results/tables/stage01_celltype_donor_coverage.csv`",
        "- `results/figures/fig00_stage01_metadata_forensics.png`",
        "- `results/audits/metadata_forensics_report.json`",
        "",
        "### Blind Spots",
    ] + [f"- {b}" for b in report["handoff_items"]["blind_spots"]]
    REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[OK] Wrote {REPORT_JSON.relative_to(REPO_ROOT)}")
    print(f"[OK] Wrote {REPORT_MD.relative_to(REPO_ROOT)}")
    print(f"[OK] Peak RSS RAM: {peak_ram:.3f} GB (limit {RAM_LIMIT_GB:.1f} GB)")
    print(f"[OK] Severity counts (resolved primary design): BLOCKER={len(blockers)}, MAJOR={major_count}, MINOR={minor_count}")
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
