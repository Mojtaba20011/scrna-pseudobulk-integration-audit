"""Stage 02B: 3-Tier Pseudoreplication Trap vs. Donor-Level Pseudobulk (PyDESeq2) + Permutation Null.

Compares on PerioVsNormal_N26_clean (19 normal, 7 periodontitis true single-donor patients):
  - Tier 1: Naive cell-level Wilcoxon (scanpy rank_genes_groups, tie_correct=True)
  - Tier 2: Naive library-level donor_id PyDESeq2 (n <= 29, uncollapsed PD161/PD164)
  - Tier 3: True-patient true_patient_id PyDESeq2 (N <= 26, M1_Primary_N26)
Plus:
  - 5-model counterfactual perturbation matrix (M1..M5 + M6_NaiveLibrary_n29) across 6 focal cell types
  - Donor-label permutation null (within-Study shuffle) in fibroblast and keratinocyte:
      B=50 permutations for cell-level Wilcoxon, B=25 identical permutations for true-patient PyDESeq2
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd
import psutil
import scanpy as sc
import scipy.sparse as sp
import scipy.stats as stats
import seaborn as sns
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
LEDGER_CSV = REPO_ROOT / "results" / "tables" / "metadata_forensics_ledger.csv"

SUMMARY_CSV = REPO_ROOT / "results" / "tables" / "stage02_pseudoreplication_summary.csv"
PERM_CSV = REPO_ROOT / "results" / "tables" / "stage02_permutation_null.csv"
PRIMARY_DE_CSV = REPO_ROOT / "results" / "tables" / "stage02_pseudobulk_de_primary.csv"
PERTURB_CSV = REPO_ROOT / "results" / "tables" / "stage02_de_perturbation_matrix.csv"
DE_JSON = REPO_ROOT / "results" / "audits" / "stage02_de_summary.json"
FIG_PNG = REPO_ROOT / "results" / "figures" / "fig02_pseudoreplication_vs_pseudobulk.png"
FIG_SVG = REPO_ROOT / "results" / "figures" / "fig02_pseudoreplication_vs_pseudobulk.svg"

FOCAL_CELL_TYPES = [
    "fibroblast",
    "endothelial cell of venule",
    "plasma cell",
    "keratinocyte",
    "helper T cell",
    "macrophage",
]
NULL_CELL_TYPES = ["fibroblast", "keratinocyte"]
MIN_CELLS_PER_UNIT = 20
MIN_COUNTS_GENE = 10
MIN_UNITS_GENE = 5
B_WILCOX = 50
B_DESEQ = 25
SEED = 42
RAM_LIMIT_GB = 10.0


def rss_gb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024**3)


def load_h5_csr_float32(path: Path, group_path: str) -> sp.csr_matrix:
    with h5py.File(path, "r") as h5f:
        grp = h5f[group_path]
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


def aggregate_pseudobulk(mat: sp.csr_matrix, unit_codes: np.ndarray, n_units: int) -> np.ndarray:
    """Exact integer count summation per unit using sparse indicator multiplication."""
    n_cells = mat.shape[0]
    agg = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float32), (unit_codes, np.arange(n_cells))),
        shape=(n_units, n_cells),
    )
    return np.rint((agg @ mat).toarray()).astype(np.int32)


def run_pydeseq2(
    counts_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    candidate_covs: list[str],
    contrast_col: str = "disease",
    case_label: str = "periodontitis",
    ref_label: str = "normal",
    shrink: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Run PyDESeq2 dropping constant or rank-deficient covariates dynamically."""
    meta = meta_df.copy()
    used_covs: list[str] = []
    # Always include contrast_col last
    for col in candidate_covs:
        if meta[col].astype(str).nunique() >= 2:
            # Check full rank after adding this covariate alongside contrast_col
            trial_cols = used_covs + [col, contrast_col]
            parts = [pd.DataFrame({"Intercept": np.ones(len(meta))}, index=meta.index)]
            for tc in trial_cols:
                parts.append(pd.get_dummies(meta[tc].astype(str), prefix=tc, drop_first=True, dtype=float))
            X_trial = pd.concat(parts, axis=1).to_numpy(dtype=float)
            if np.linalg.matrix_rank(X_trial) == X_trial.shape[1] and len(meta) > X_trial.shape[1] + 2:
                used_covs.append(col)

    design_cols = used_covs + [contrast_col]
    for c in design_cols:
        meta[c] = meta[c].astype(str)
    formula = "~ " + " + ".join(design_cols)

    # Set reference level order by making ref_label first in Categorical if needed
    meta[contrast_col] = pd.Categorical(meta[contrast_col], categories=[ref_label, case_label])

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=meta[design_cols],
        design=formula,
        refit_cooks=True,
        n_cpus=4,
        quiet=True,
    )
    dds.deseq2()
    stat_res = DeseqStats(
        dds,
        contrast=[contrast_col, case_label, ref_label],
        n_cpus=4,
        quiet=True,
    )
    stat_res.summary()
    res_df = stat_res.results_df.copy()
    res_df["lfc_unshrunk"] = res_df["log2FoldChange"].astype(float)
    if shrink:
        coeff_name = f"{contrast_col}[T.{case_label}]"
        if coeff_name in dds.obsm["design_matrix"].columns:
            stat_res.lfc_shrink(coeff=coeff_name)
            res_df["lfc_shrunk"] = stat_res.results_df["log2FoldChange"].astype(float)
        else:
            res_df["lfc_shrunk"] = res_df["lfc_unshrunk"]
    else:
        res_df["lfc_shrunk"] = res_df["lfc_unshrunk"]

    return res_df, formula


def run_cell_wilcoxon(
    X_log: sp.csr_matrix,
    gene_ids: np.ndarray,
    labels: np.ndarray,
    case_label: str = "periodontitis",
    ref_label: str = "normal",
) -> pd.DataFrame:
    ad_tmp = ad.AnnData(
        X=X_log,
        obs=pd.DataFrame({"disease": pd.Categorical(labels, categories=[ref_label, case_label])}),
        var=pd.DataFrame(index=gene_ids),
    )
    sc.tl.rank_genes_groups(
        ad_tmp,
        groupby="disease",
        groups=[case_label],
        reference=ref_label,
        method="wilcoxon",
        tie_correct=True,
        pts=False,
        use_raw=False,
    )
    df = sc.get.rank_genes_groups_df(ad_tmp, group=case_label)
    df = df.rename(columns={"names": "gene_id", "logfoldchanges": "log2FoldChange", "pvals": "pvalue", "pvals_adj": "padj"})
    return df


def plot_fig02(
    summary_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    primary_de_df: pd.DataFrame,
    perturb_df: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.92)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), constrained_layout=True)

    # Panel A: DEG counts across 6 cell types (log10 scale)
    ax = axes[0, 0]
    x = np.arange(len(summary_df))
    w = 0.26
    y_w = np.maximum(summary_df["tier1_wilcox_padj05"].to_numpy(), 1)
    y_l = np.maximum(summary_df["tier2_naivelib_padj05"].to_numpy(), 1)
    y_p = np.maximum(summary_df["tier3_truept_padj05"].to_numpy(), 1)
    ax.bar(x - w, y_w, width=w, color="#d55e00", label="Tier 1: Cell Wilcoxon")
    ax.bar(x, y_l, width=w, color="#e69f00", label="Tier 2: Naive Lib PyDESeq2 (n≤29)")
    ax.bar(x + w, y_p, width=w, color="#0072b2", label="Tier 3: True-Pt PyDESeq2 (N≤26)")
    ax.set_yscale("log")
    ax.set_ylim(1, max(y_w.max(), 10) * 3.5)
    short_ct = [s.replace("endothelial cell of venule", "EC (venule)").replace("helper T cell", "helper T") for s in summary_df["cell_type"]]
    ax.set_xticks(x)
    ax.set_xticklabels(short_ct, rotation=22, ha="right", fontsize=8.8)
    ax.set_ylabel("DEGs (FDR < 0.05, log scale)")
    ax.set_title("A. Pseudoreplication Inflation Across 6 Gingival Lineages", fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")
    for xi, vw, vp in zip(x, summary_df["tier1_wilcox_padj05"], summary_df["tier3_truept_padj05"]):
        ax.text(xi - w, max(vw, 1) * 1.15, f"{int(vw):,}", ha="center", va="bottom", fontsize=7.0, rotation=45, color="#8c3200")
        ax.text(xi + w, max(vp, 1) * 1.15, f"{int(vp):,}", ha="center", va="bottom", fontsize=7.0, rotation=45, color="#00446b")

    # Panel B: Donor-Label Permutation Null FP distribution
    ax = axes[0, 1]
    perm_plot = perm_df.copy()
    perm_plot["fp_plot"] = perm_plot["fp_padj05"] + 1
    sns.boxplot(
        data=perm_plot, x="cell_type", y="fp_plot", hue="method",
        palette={"Cell_Wilcoxon": "#d55e00", "TruePt_PyDESeq2": "#0072b2"},
        width=0.55, showfliers=False, ax=ax,
    )
    sns.stripplot(
        data=perm_plot, x="cell_type", y="fp_plot", hue="method",
        palette={"Cell_Wilcoxon": "#8c3200", "TruePt_PyDESeq2": "#003f66"},
        dodge=True, alpha=0.55, size=3.8, legend=False, ax=ax,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Null False Positives + 1 (FDR < 0.05, log scale)")
    ax.set_xlabel("")
    ax.set_title("B. Within-Study Donor Permutation Null (B=50 Wilcoxon, B=25 PyDESeq2)", fontweight="bold", pad=10)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles[:2], ["Cell Wilcoxon (B=50)", "True-Pt PyDESeq2 (B=25)"], frameon=True, fontsize=8.2)

    # Panel C: Primary True-Patient PyDESeq2 Volcano Plot (fibroblast) with staggered labels
    ax = axes[1, 0]
    fib_de = primary_de_df[primary_de_df["cell_type"] == "fibroblast"].copy()
    fib_de["neg_log10_padj"] = -np.log10(np.clip(fib_de["padj"].fillna(1.0), 1e-300, 1.0))
    sig_up = (fib_de["padj"].fillna(1.0) < 0.05) & (fib_de["lfc_shrunk"] >= 1.0)
    sig_dn = (fib_de["padj"].fillna(1.0) < 0.05) & (fib_de["lfc_shrunk"] <= -1.0)
    ax.scatter(fib_de.loc[~(sig_up | sig_dn), "lfc_shrunk"], fib_de.loc[~(sig_up | sig_dn), "neg_log10_padj"], s=10, color="#bcbcbc", alpha=0.45, rasterized=True, label="NS")
    ax.scatter(fib_de.loc[sig_up, "lfc_shrunk"], fib_de.loc[sig_up, "neg_log10_padj"], s=18, color="#d55e00", alpha=0.85, label=f"Up (n={int(sig_up.sum())})")
    ax.scatter(fib_de.loc[sig_dn, "lfc_shrunk"], fib_de.loc[sig_dn, "neg_log10_padj"], s=18, color="#0072b2", alpha=0.85, label=f"Down (n={int(sig_dn.sum())})")
    ax.axhline(-np.log10(0.05), ls="--", lw=0.9, color="#666666")
    ax.axvline(1.0, ls="--", lw=0.9, color="#666666")
    ax.axvline(-1.0, ls="--", lw=0.9, color="#666666")
    up_offsets = [(4, 4), (-22, 6), (5, 2), (4, 8), (6, -10), (4, 2)]
    dn_offsets = [(4, 4), (-44, 14), (8, -14), (6, 4)]
    for (_, r), (dx, dy) in zip(fib_de[sig_up].nsmallest(6, "padj").iterrows(), up_offsets):
        ax.annotate(str(r["gene_symbol"]), (r["lfc_shrunk"], r["neg_log10_padj"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=1, shrinkB=2))
    for (_, r), (dx, dy) in zip(fib_de[sig_dn].nsmallest(4, "padj").iterrows(), dn_offsets):
        ax.annotate(str(r["gene_symbol"]), (r["lfc_shrunk"], r["neg_log10_padj"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=1, shrinkB=2))
    ax.set_xlabel("Shrunk log2FC (Periodontitis vs Normal)")
    ax.set_ylabel("-log10(BH FDR)")
    ax.set_title("C. True-Patient PyDESeq2 Volcano: Fibroblast (M1_Primary_N26)", fontweight="bold", pad=10)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    # Panel D: Cross-model LFC Spearman concordance heatmap vs M1
    ax = axes[1, 1]
    piv = perturb_df.pivot(index="cell_type", columns="model", values="spearman_rho_vs_M1")
    col_order = [c for c in ["M1_Primary_N26", "M2_Primary_N26_SexMol", "M3_SharedStudies_N22", "M4_WilliamsOnly_N18", "M5_Unadjusted_N26", "M6_NaiveLibrary_n29"] if c in piv.columns]
    piv = piv.loc[FOCAL_CELL_TYPES, col_order]
    piv.index = [s.replace("endothelial cell of venule", "EC (venule)").replace("helper T cell", "helper T") for s in piv.index]
    piv.columns = [c.replace("_Primary_N26", "").replace("_N26", "").replace("_N22", "").replace("_N18", "").replace("_n29", "") for c in piv.columns]
    sns.heatmap(
        piv, annot=True, fmt=".2f", vmin=0.5, vmax=1.0, cmap="YlGnBu",
        linewidths=0.8, linecolor="white", cbar_kws={"label": "Spearman ρ vs M1"}, ax=ax,
    )
    ax.set_title("D. Shrunk log2FC Concordance vs M1_Primary_N26", fontweight="bold", pad=10)
    ax.set_xlabel("Model Specification")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=22)

    fig.suptitle(
        "Pseudoreplication Trap vs. Donor-Level PyDESeq2 and Permutation Null (N = 26 Patients)",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figures: {FIG_PNG.relative_to(REPO_ROOT)} and {FIG_SVG.relative_to(REPO_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pseudobulk vs pseudoreplication and permutation null")
    parser.add_argument("--replot", action="store_true", help="Redraw fig02 PNG+SVG from saved CSV tables.")
    args = parser.parse_args()

    if args.replot and SUMMARY_CSV.exists() and PERM_CSV.exists() and PRIMARY_DE_CSV.exists() and PERTURB_CSV.exists():
        print("[INFO] --replot mode: redrawing fig02 PNG+SVG from saved CSV tables...")
        plot_fig02(pd.read_csv(SUMMARY_CSV), pd.read_csv(PERM_CSV), pd.read_csv(PRIMARY_DE_CSV), pd.read_csv(PERTURB_CSV))
        return 0

    t_start = time.time()
    proc = psutil.Process()
    peak_ram = rss_gb(proc)
    print(f"[INFO] Stage 02B pseudobulk vs pseudoreplication starting (RSS={peak_ram:.3f} GB)")

    ledger = pd.read_csv(LEDGER_CSV)
    clean_libs = ledger[
        ledger["disease"].isin(["normal", "periodontitis"])
        & (~ledger["flag_mixed_sex_pool"])
    ].copy()
    lib_lookup = clean_libs.set_index("donor_id")
    valid_donor_ids = set(clean_libs["donor_id"].astype(str))

    adata_b = ad.read_h5ad(RAW_PATH, backed="r")
    obs = adata_b.obs.copy()
    var = adata_b.var.copy()
    adata_b.file.close()
    del adata_b
    gc.collect()

    keep_mask = obs["donor_id"].astype(str).isin(valid_donor_ids).to_numpy()
    obs_c = obs.loc[keep_mask].copy().reset_index(drop=True)
    obs_c["donor_id_str"] = obs_c["donor_id"].astype(str)
    obs_c["true_patient_id"] = obs_c["donor_id_str"].map(lib_lookup["true_patient_id"])
    obs_c["sex_molecular"] = obs_c["donor_id_str"].map(lib_lookup["sex_molecular"])
    obs_c["Study_str"] = obs_c["Study"].astype(str)
    obs_c["assay_str"] = obs_c["assay"].astype(str)
    obs_c["disease_str"] = obs_c["disease"].astype(str)
    obs_c["cell_type_str"] = obs_c["cell_type"].astype(str)

    gene_ids_all = var.index.to_numpy().astype(str)
    gene_syms_all = var["feature_name"].to_numpy().astype(str)
    id_to_sym = dict(zip(gene_ids_all, gene_syms_all))

    print(f"[INFO] Loading raw/X and subsetting to PerioVsNormal_N26_clean ({len(obs_c):,} cells)...")
    mat_full = load_h5_csr_float32(RAW_PATH, "raw/X")
    mat_c = mat_full[keep_mask, :].tocsr()
    del mat_full
    gc.collect()
    peak_ram = max(peak_ram, rss_gb(proc))
    print(f"[INFO] Clean raw CSR shape={mat_c.shape}, nnz={mat_c.nnz:,} | RSS={rss_gb(proc):.3f} GB")

    # Precompute log1p(CP10K) normalized matrix for Tier 1 Wilcoxon
    row_sums = np.asarray(mat_c.sum(axis=1)).ravel()
    scale_factors = (1e4 / np.where(row_sums > 0, row_sums, 1.0)).astype(np.float32)
    mat_log = mat_c.copy()
    mat_log.data = np.log1p(mat_log.data * np.repeat(scale_factors, np.diff(mat_log.indptr))).astype(np.float32)
    peak_ram = max(peak_ram, rss_gb(proc))

    # Patient-level and library-level metadata frames
    pt_meta_all = (
        obs_c.groupby("true_patient_id", as_index=True)
        .agg(
            Study=("Study_str", "first"),
            assay=("assay_str", "first"),
            disease=("disease_str", "first"),
            sex_molecular=("sex_molecular", "first"),
        )
    )
    lib_meta_all = (
        obs_c.groupby("donor_id_str", as_index=True)
        .agg(
            true_patient_id=("true_patient_id", "first"),
            Study=("Study_str", "first"),
            assay=("assay_str", "first"),
            disease=("disease_str", "first"),
            sex_molecular=("sex_molecular", "first"),
        )
    )

    summary_rows = []
    primary_de_dfs = []
    perturb_rows = []
    model_results_store: dict[tuple[str, str], pd.DataFrame] = {}

    for ct in FOCAL_CELL_TYPES:
        print(f"\n=== Focal Cell Type: {ct} ===")
        ct_mask = (obs_c["cell_type_str"] == ct).to_numpy()
        obs_ct = obs_c.loc[ct_mask].copy()

        # Units meeting >= MIN_CELLS_PER_UNIT
        pt_counts = obs_ct["true_patient_id"].value_counts()
        keep_pts = sorted(pt_counts[pt_counts >= MIN_CELLS_PER_UNIT].index.tolist())
        lib_counts = obs_ct["donor_id_str"].value_counts()
        keep_libs = sorted(lib_counts[lib_counts >= MIN_CELLS_PER_UNIT].index.tolist())

        # Restrict cells to valid patients for Tier 1 and Tier 3
        pt_cell_mask = ct_mask & obs_c["true_patient_id"].isin(keep_pts).to_numpy()
        obs_ct_pt = obs_c.loc[pt_cell_mask].copy()
        mat_ct_raw = mat_c[pt_cell_mask, :]
        mat_ct_log = mat_log[pt_cell_mask, :]

        # Aggregate true-patient pseudobulk
        pt_to_i = {p: i for i, p in enumerate(keep_pts)}
        pt_codes = obs_ct_pt["true_patient_id"].map(pt_to_i).to_numpy()
        pb_pt = aggregate_pseudobulk(mat_ct_raw, pt_codes, len(keep_pts))

        # Expressed gene universe: >= 10 counts in >= 5 true patients
        gene_mask = (pb_pt >= MIN_COUNTS_GENE).sum(axis=0) >= MIN_UNITS_GENE
        g_ids = gene_ids_all[gene_mask]
        pb_pt_df = pd.DataFrame(pb_pt[:, gene_mask], index=keep_pts, columns=g_ids)
        meta_pt = pt_meta_all.loc[keep_pts].copy()
        n_norm_pt = int((meta_pt["disease"] == "normal").sum())
        n_perio_pt = int((meta_pt["disease"] == "periodontitis").sum())
        print(f"  Cells={pt_cell_mask.sum():,} | True patients N={len(keep_pts)} ({n_norm_pt}N/{n_perio_pt}P) | Libs n={len(keep_libs)} | Genes={len(g_ids):,}")

        # ── Tier 1: Naive cell-level Wilcoxon ─────────────────────────────────
        wilcox_df = run_cell_wilcoxon(
            mat_ct_log[:, gene_mask], g_ids, obs_ct_pt["disease_str"].to_numpy()
        )
        w_sig = int((wilcox_df["padj"].fillna(1.0) < 0.05).sum())
        w_sig_lfc1 = int(((wilcox_df["padj"].fillna(1.0) < 0.05) & (wilcox_df["log2FoldChange"].abs() >= 1.0)).sum())
        print(f"  [Tier 1] Cell Wilcoxon: padj<0.05={w_sig:,} | padj<0.05 & |LFC|>=1={w_sig_lfc1:,}")

        # ── Tier 2: Naive library-level donor_id PyDESeq2 (M6) ────────────────
        lib_cell_mask = ct_mask & obs_c["donor_id_str"].isin(keep_libs).to_numpy()
        obs_ct_lib = obs_c.loc[lib_cell_mask]
        lib_to_i = {l: i for i, l in enumerate(keep_libs)}
        lib_codes = obs_ct_lib["donor_id_str"].map(lib_to_i).to_numpy()
        pb_lib = aggregate_pseudobulk(mat_c[lib_cell_mask, :][:, gene_mask], lib_codes, len(keep_libs))
        pb_lib_df = pd.DataFrame(pb_lib, index=keep_libs, columns=g_ids)
        meta_lib = lib_meta_all.loc[keep_libs].copy()
        res_m6, form_m6 = run_pydeseq2(pb_lib_df, meta_lib, ["Study", "assay"], shrink=True)
        m6_sig = int((res_m6["padj"].fillna(1.0) < 0.05).sum())
        m6_sig_lfc1 = int(((res_m6["padj"].fillna(1.0) < 0.05) & (res_m6["lfc_shrunk"].abs() >= 1.0)).sum())
        model_results_store[(ct, "M6_NaiveLibrary_n29")] = res_m6
        print(f"  [Tier 2] Naive Lib PyDESeq2 ({form_m6}, n={len(keep_libs)}): padj<0.05={m6_sig:,} | |LFC|>=1={m6_sig_lfc1:,}")

        # ── Tier 3 & 5-Model Perturbation Matrix ──────────────────────────────
        model_specs = [
            ("M1_Primary_N26", meta_pt.index, ["Study", "assay"]),
            ("M2_Primary_N26_SexMol", meta_pt.index, ["Study", "assay", "sex_molecular"]),
            ("M3_SharedStudies_N22", meta_pt[meta_pt["Study"].isin(["Williams", "Caetano"])].index, ["Study", "assay"]),
            ("M4_WilliamsOnly_N18", meta_pt[meta_pt["Study"] == "Williams"].index, ["assay"]),
            ("M5_Unadjusted_N26", meta_pt.index, []),
        ]
        ct_m1_res = None
        for mname, m_idx, m_covs in model_specs:
            sub_meta = meta_pt.loc[m_idx]
            sub_counts = pb_pt_df.loc[m_idx]
            res_m, form_m = run_pydeseq2(sub_counts, sub_meta, m_covs, shrink=True)
            model_results_store[(ct, mname)] = res_m
            sig_n = int((res_m["padj"].fillna(1.0) < 0.05).sum())
            sig_lfc1_n = int(((res_m["padj"].fillna(1.0) < 0.05) & (res_m["lfc_shrunk"].abs() >= 1.0)).sum())
            if mname == "M1_Primary_N26":
                ct_m1_res = res_m
                m1_sig, m1_sig_lfc1, form_m1 = sig_n, sig_lfc1_n, form_m
                tmp = res_m.reset_index().rename(columns={"index": "gene_id"})
                if "gene_id" not in tmp.columns:
                    tmp.rename(columns={tmp.columns[0]: "gene_id"}, inplace=True)
                tmp["cell_type"] = ct
                tmp["gene_symbol"] = tmp["gene_id"].map(id_to_sym)
                tmp["formula"] = form_m
                primary_de_dfs.append(tmp)
            print(f"  [{mname}] ({form_m}, N={len(m_idx)}): padj<0.05={sig_n:,} | |LFC_shrunk|>=1={sig_lfc1_n:,}")

            # Spearman concordance vs M1
            if ct_m1_res is not None:
                common = ct_m1_res.index.intersection(res_m.index)
                rho, _ = stats.spearmanr(ct_m1_res.loc[common, "lfc_shrunk"], res_m.loc[common, "lfc_shrunk"])
                m1_set = set(ct_m1_res.index[(ct_m1_res["padj"].fillna(1.0) < 0.05) & (ct_m1_res["lfc_shrunk"].abs() >= 1.0)])
                mk_set = set(res_m.index[(res_m["padj"].fillna(1.0) < 0.05) & (res_m["lfc_shrunk"].abs() >= 1.0)])
                ret_pct = (100.0 * len(m1_set & mk_set) / len(m1_set)) if m1_set else 0.0
                sign_flip_n = 0
                if m1_set:
                    flips = np.sign(ct_m1_res.loc[list(m1_set), "lfc_shrunk"]) != np.sign(res_m.loc[list(m1_set), "lfc_shrunk"])
                    sign_flip_n = int(flips.sum())
            else:
                rho, ret_pct, sign_flip_n = 1.0, 100.0, 0

            perturb_rows.append({
                "cell_type": ct,
                "model": mname,
                "formula": form_m,
                "n_units": int(len(m_idx)),
                "n_normal": int((sub_meta["disease"] == "normal").sum()),
                "n_periodontitis": int((sub_meta["disease"] == "periodontitis").sum()),
                "n_genes_tested": int(len(res_m)),
                "deg_padj05": sig_n,
                "deg_padj05_lfc1": sig_lfc1_n,
                "spearman_rho_vs_M1": round(float(rho), 4) if np.isfinite(rho) else 0.0,
                "m1_retained_pct": round(float(ret_pct), 2),
                "m1_sign_flips": sign_flip_n,
            })

        # Add M6 comparison row to perturb_rows as well
        common_m6 = ct_m1_res.index.intersection(res_m6.index)
        rho_m6, _ = stats.spearmanr(ct_m1_res.loc[common_m6, "lfc_shrunk"], res_m6.loc[common_m6, "lfc_shrunk"])
        perturb_rows.append({
            "cell_type": ct,
            "model": "M6_NaiveLibrary_n29",
            "formula": form_m6,
            "n_units": int(len(keep_libs)),
            "n_normal": int((meta_lib["disease"] == "normal").sum()),
            "n_periodontitis": int((meta_lib["disease"] == "periodontitis").sum()),
            "n_genes_tested": int(len(res_m6)),
            "deg_padj05": m6_sig,
            "deg_padj05_lfc1": m6_sig_lfc1,
            "spearman_rho_vs_M1": round(float(rho_m6), 4),
            "m1_retained_pct": 100.0,
            "m1_sign_flips": 0,
        })

        inflation_ratio = (w_sig / m1_sig) if m1_sig > 0 else float("inf")
        inflation_ratio_lfc1 = (w_sig_lfc1 / m1_sig_lfc1) if m1_sig_lfc1 > 0 else float("inf")
        summary_rows.append({
            "cell_type": ct,
            "n_cells": int(pt_cell_mask.sum()),
            "n_true_patients": int(len(keep_pts)),
            "n_normal_pt": n_norm_pt,
            "n_perio_pt": n_perio_pt,
            "n_naive_libs": int(len(keep_libs)),
            "n_genes_tested": int(len(g_ids)),
            "m1_formula": form_m1,
            "tier1_wilcox_padj05": w_sig,
            "tier1_wilcox_padj05_lfc1": w_sig_lfc1,
            "tier2_naivelib_padj05": m6_sig,
            "tier2_naivelib_padj05_lfc1": m6_sig_lfc1,
            "tier3_truept_padj05": m1_sig,
            "tier3_truept_padj05_lfc1": m1_sig_lfc1,
            "inflation_wilcox_vs_truept_padj05": round(float(inflation_ratio), 2) if np.isfinite(inflation_ratio) else "inf",
            "inflation_wilcox_vs_truept_lfc1": round(float(inflation_ratio_lfc1), 2) if np.isfinite(inflation_ratio_lfc1) else "inf",
        })
        peak_ram = max(peak_ram, rss_gb(proc))

    # ── Donor-Label Permutation Null Calibration ──────────────────────────────
    rng = np.random.default_rng(SEED)
    perm_rows = []
    for ct in NULL_CELL_TYPES:
        print(f"\n=== Donor-Label Permutation Null: {ct} (B_wilcox={B_WILCOX}, B_deseq={B_DESEQ}) ===")
        ct_mask = (obs_c["cell_type_str"] == ct).to_numpy()
        pt_counts = obs_c.loc[ct_mask, "true_patient_id"].value_counts()
        keep_pts = sorted(pt_counts[pt_counts >= MIN_CELLS_PER_UNIT].index.tolist())
        pt_cell_mask = ct_mask & obs_c["true_patient_id"].isin(keep_pts).to_numpy()
        obs_ct_pt = obs_c.loc[pt_cell_mask].copy()
        pt_to_i = {p: i for i, p in enumerate(keep_pts)}
        pt_codes = obs_ct_pt["true_patient_id"].map(pt_to_i).to_numpy()

        pb_pt = aggregate_pseudobulk(mat_c[pt_cell_mask, :], pt_codes, len(keep_pts))
        gene_mask = (pb_pt >= MIN_COUNTS_GENE).sum(axis=0) >= MIN_UNITS_GENE
        g_ids = gene_ids_all[gene_mask]
        pb_pt_df = pd.DataFrame(pb_pt[:, gene_mask], index=keep_pts, columns=g_ids)
        meta_pt = pt_meta_all.loc[keep_pts].copy()
        X_ct_log = mat_log[pt_cell_mask, :][:, gene_mask].tocsr()

        # Pre-generate B_WILCOX within-Study patient-level permutations
        studies = meta_pt["Study"].unique().tolist()
        for b in range(B_WILCOX):
            perm_disease = meta_pt["disease"].copy()
            for st in studies:
                idx_st = meta_pt.index[meta_pt["Study"] == st]
                perm_disease.loc[idx_st] = rng.permutation(meta_pt.loc[idx_st, "disease"].to_numpy())
            # Propagate patient permuted label to ALL cells of that patient
            cell_perm_labels = obs_ct_pt["true_patient_id"].map(perm_disease).to_numpy()
            w_perm = run_cell_wilcoxon(X_ct_log, g_ids, cell_perm_labels)
            w_fp = int((w_perm["padj"].fillna(1.0) < 0.05).sum())
            w_fp_lfc1 = int(((w_perm["padj"].fillna(1.0) < 0.05) & (w_perm["log2FoldChange"].abs() >= 1.0)).sum())
            w_frac_p05 = float((w_perm["pvalue"].fillna(1.0) < 0.05).mean())
            perm_rows.append({
                "cell_type": ct,
                "method": "Cell_Wilcoxon",
                "perm_id": b,
                "n_genes_tested": int(len(g_ids)),
                "fp_padj05": w_fp,
                "fp_padj05_lfc1": w_fp_lfc1,
                "frac_p05": round(w_frac_p05, 4),
            })

            if b < B_DESEQ:
                meta_perm = meta_pt.copy()
                meta_perm["disease"] = perm_disease
                res_p, _ = run_pydeseq2(pb_pt_df, meta_perm, ["Study", "assay"], shrink=False)
                d_fp = int((res_p["padj"].fillna(1.0) < 0.05).sum())
                d_fp_lfc1 = int(((res_p["padj"].fillna(1.0) < 0.05) & (res_p["lfc_unshrunk"].abs() >= 1.0)).sum())
                d_frac_p05 = float((res_p["pvalue"].fillna(1.0) < 0.05).mean())
                perm_rows.append({
                    "cell_type": ct,
                    "method": "TruePt_PyDESeq2",
                    "perm_id": b,
                    "n_genes_tested": int(len(g_ids)),
                    "fp_padj05": d_fp,
                    "fp_padj05_lfc1": d_fp_lfc1,
                    "frac_p05": round(d_frac_p05, 4),
                })
            if (b + 1) % 10 == 0:
                print(f"  completed {b+1}/{B_WILCOX} perms...", flush=True)

        p_sub = pd.DataFrame([r for r in perm_rows if r["cell_type"] == ct])
        for m in ("Cell_Wilcoxon", "TruePt_PyDESeq2"):
            ms = p_sub[p_sub["method"] == m]
            print(
                f"  [{m}] median FP(padj<0.05)={ms['fp_padj05'].median():.1f} "
                f"(IQR {ms['fp_padj05'].quantile(0.25):.1f}–{ms['fp_padj05'].quantile(0.75):.1f}) | "
                f"median frac(p<0.05)={ms['frac_p05'].median():.4f}"
            )

    summary_df = pd.DataFrame(summary_rows)
    perm_df = pd.DataFrame(perm_rows)
    primary_de_df = pd.concat(primary_de_dfs, ignore_index=True)
    perturb_df = pd.DataFrame(perturb_rows)

    summary_df.to_csv(SUMMARY_CSV, index=False)
    perm_df.to_csv(PERM_CSV, index=False)
    primary_de_df.to_csv(PRIMARY_DE_CSV, index=False)
    perturb_df.to_csv(PERTURB_CSV, index=False)

    # Null calibration summary stats
    null_summary = {}
    for ct in NULL_CELL_TYPES:
        null_summary[ct] = {}
        for m in ("Cell_Wilcoxon", "TruePt_PyDESeq2"):
            ms = perm_df[(perm_df["cell_type"] == ct) & (perm_df["method"] == m)]
            null_summary[ct][m] = {
                "n_perms": int(len(ms)),
                "median_fp_padj05": float(ms["fp_padj05"].median()),
                "mean_fp_padj05": round(float(ms["fp_padj05"].mean()), 1),
                "max_fp_padj05": int(ms["fp_padj05"].max()),
                "median_fp_padj05_lfc1": float(ms["fp_padj05_lfc1"].median()),
                "median_frac_p05": round(float(ms["frac_p05"].median()), 4),
            }

    # ── Figure 2: 4-Panel Q1 Publication Figure (PNG + Vector SVG) ───────────
    plot_fig02(summary_df, perm_df, primary_de_df, perturb_df)

    elapsed = round(time.time() - t_start, 1)
    de_summary = {
        "schema_version": "3.0",
        "stage": "02b_pseudobulk_vs_pseudoreplication",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "PerioVsNormal_N26_clean (19 normal, 7 periodontitis true patients; excludes Huang + Pagella_5)",
        "focal_cell_types": FOCAL_CELL_TYPES,
        "min_cells_per_unit": MIN_CELLS_PER_UNIT,
        "gene_filter": f">= {MIN_COUNTS_GENE} raw counts in >= {MIN_UNITS_GENE} true patients",
        "lfc_shrinkage": True,
        "summary_by_cell_type": summary_rows,
        "null_calibration": null_summary,
        "elapsed_seconds": elapsed,
        "ram_budget": {"limit_gb": RAM_LIMIT_GB, "peak_rss_gb": round(peak_ram, 4), "within_budget": bool(peak_ram <= RAM_LIMIT_GB)},
    }
    DE_JSON.write_text(json.dumps(de_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {DE_JSON.relative_to(REPO_ROOT)} | elapsed={elapsed}s | peak_ram={peak_ram:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
