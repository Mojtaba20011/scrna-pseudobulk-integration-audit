"""Stage 02C: Donor-Level CLR Compositional Abundance Shift + LIANA & Donor-Replicated CCC Audit.

Cohort: PerioVsNormal_N26_clean (19 normal, 7 periodontitis true single-donor patients;
        excludes Huang gingivitis and mixed-sex pooled library Pagella_5).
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
import liana
import matplotlib
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import scipy.stats as stats
import seaborn as sns
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
LEDGER_CSV = REPO_ROOT / "results" / "tables" / "metadata_forensics_ledger.csv"

COMP_CSV = REPO_ROOT / "results" / "tables" / "stage02_compositional_shift.csv"
LIANA_NORM_CSV = REPO_ROOT / "results" / "tables" / "stage02_liana_normal.csv"
LIANA_PERIO_CSV = REPO_ROOT / "results" / "tables" / "stage02_liana_periodontitis.csv"
CCC_DONOR_CSV = REPO_ROOT / "results" / "tables" / "stage02_ccc_donor_replicated.csv"
SUMMARY_JSON = REPO_ROOT / "results" / "audits" / "stage02_comp_ccc_summary.json"
FIG_PNG = REPO_ROOT / "results" / "figures" / "fig03_compositional_and_ccc.png"
FIG_SVG = REPO_ROOT / "results" / "figures" / "fig03_compositional_and_ccc.svg"

SEED = 42
MIN_CELLS_RARE_GROUP = 500
MIN_CELLS_CCC_TYPE = 1000
MIN_CELLS_PER_PT_CCC = 10
TOP_LIANA_N = 150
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


def fit_ols_disease(y: np.ndarray, meta_df: pd.DataFrame, covs: list[str], target: str = "disease", case_label: str = "periodontitis") -> dict:
    """Fit OLS on donor-level values, dropping constant covariates dynamically."""
    df = meta_df.copy()
    parts = [pd.DataFrame({"Intercept": np.ones(len(df))}, index=df.index)]
    used_covs = []
    for c in covs:
        if df[c].astype(str).nunique() >= 2:
            used_covs.append(c)
            parts.append(pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True, dtype=float))
    d_bin = (df[target].astype(str) == case_label).astype(float)
    parts.append(pd.DataFrame({f"{target}_{case_label}": d_bin}, index=df.index))
    X_df = pd.concat(parts, axis=1)
    X = X_df.to_numpy(dtype=float)
    n, p = X.shape
    df_resid = n - p
    if df_resid <= 1 or np.linalg.matrix_rank(X) < p:
        return {"beta": 0.0, "se": np.nan, "t_stat": np.nan, "p_value": 1.0, "ci_lo": np.nan, "ci_hi": np.nan, "n": n, "formula": "~ " + " + ".join(used_covs + [target])}
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    s2 = float(np.sum(resid**2) / df_resid)
    se = float(np.sqrt(max(XtX_inv[-1, -1] * s2, 1e-18)))
    t_stat = float(beta[-1] / se)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df_resid))
    t_crit = float(stats.t.ppf(0.975, df_resid))
    return {
        "beta": float(beta[-1]),
        "se": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci_lo": float(beta[-1] - t_crit * se),
        "ci_hi": float(beta[-1] + t_crit * se),
        "n": n,
        "formula": "~ " + " + ".join(used_covs + [target]),
    }


def plot_fig03(
    comp_df: pd.DataFrame,
    prop_tbl: pd.DataFrame,
    pt_meta: pd.DataFrame,
    liana_norm: pd.DataFrame,
    liana_perio: pd.DataFrame,
    ccc_df: pd.DataFrame,
    ccc_cts: list[str],
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.88)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), constrained_layout=True)

    def shorten_ct(name: str) -> str:
        return (
            name.replace("vascular associated smooth muscle cell", "VSMC")
            .replace("endothelial cell of lymphatic vessel", "EC lymphatic")
            .replace("endothelial cell of venule", "EC venule")
            .replace("endothelial cell of artery", "EC artery")
            .replace("capillary endothelial cell", "Cap EC")
            .replace("conventional dendritic cell", "cDC")
            .replace("mucosal-associated invariant T cell", "MAIT")
            .replace("helper T cell", "Th cell")
        )

    # Panel A: Donor-level proportions of top 6 shifting lineages
    ax = axes[0, 0]
    top_comp = comp_df.head(6)["cell_type"].tolist()
    plot_long = prop_tbl[top_comp].copy() * 100.0
    plot_long["disease"] = pt_meta["disease"].astype(str)
    plot_long["pt"] = pt_meta.index
    plot_long = plot_long.melt(id_vars=["pt", "disease"], var_name="cell_type", value_name="pct")
    plot_long["ct_short"] = plot_long["cell_type"].map(shorten_ct)
    sns.boxplot(data=plot_long, x="ct_short", y="pct", hue="disease", palette={"normal": "#0072b2", "periodontitis": "#d55e00"}, showfliers=False, width=0.6, ax=ax)
    sns.stripplot(data=plot_long, x="ct_short", y="pct", hue="disease", palette={"normal": "#00446b", "periodontitis": "#8c3200"}, dodge=True, alpha=0.65, size=4.0, legend=False, ax=ax)
    c38 = plot_long[(plot_long["pt"] == "Caetano_GSE152042_GSM4600899") & (plot_long["cell_type"] == "plasma cell")]
    if len(c38):
        x_pos = list(plot_long["ct_short"].unique()).index(c38["ct_short"].iloc[0])
        ax.annotate("Caetano 38\n(72.2%)", (x_pos + 0.16, c38["pct"].iloc[0]), xytext=(26, -6), textcoords="offset points", fontsize=7.0, color="#8c0000", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#8c0000", lw=0.8))
    ax.set_ylabel("Cell-type proportion (% of donor)")
    ax.set_xlabel("")
    ax.set_title("A. Donor-Level Proportions (Top 6 Shifting Lineages, N = 26)", fontweight="bold", pad=8)
    ax.tick_params(axis="x", rotation=20)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles[:2], ["Normal (N=19)", "Periodontitis (N=7)"], frameon=True, fontsize=8.0)

    # Panel B: CLR Effect-Size Forest Plot (C1 N=26 vs Leave-Out Caetano 38 N=25)
    ax = axes[0, 1]
    top_f = comp_df.head(10).iloc[::-1]
    y = np.arange(len(top_f))
    ax.errorbar(top_f["C1_Primary_N26_beta"], y + 0.15, xerr=[top_f["C1_Primary_N26_beta"] - top_f["C1_Primary_N26_ci_lo"], top_f["C1_Primary_N26_ci_hi"] - top_f["C1_Primary_N26_beta"]], fmt="o", color="#0072b2", capsize=3, markersize=5, label="C1: Primary (N=26)")
    ax.errorbar(top_f["C2_LeaveOutCaetano38_N25_beta"], y - 0.15, xerr=[top_f["C2_LeaveOutCaetano38_N25_beta"] - top_f["C2_LeaveOutCaetano38_N25_ci_lo"], top_f["C2_LeaveOutCaetano38_N25_ci_hi"] - top_f["C2_LeaveOutCaetano38_N25_beta"]], fmt="s", color="#d55e00", capsize=3, markersize=4.5, label="C2: Leave-Out Caetano 38 (N=25)")
    ax.axvline(0, ls="--", lw=1.0, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([shorten_ct(s) for s in top_f["cell_type"]], fontsize=8.2)
    ax.set_xlabel("CLR OLS β_disease ± 95% CI (~ Study + assay + disease)")
    ax.set_title("B. CLR Shift Robustness & Single-Donor Leverage", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="lower right")

    # Panel C: LIANA Sender -> Receiver Differential Top-500 Interaction Count (Perio - Normal)
    ax = axes[1, 0]
    top500_n = liana_norm.head(500)
    top500_p = liana_perio.head(500)
    mat_n = pd.crosstab(top500_n["source"], top500_n["target"]).reindex(index=ccc_cts, columns=ccc_cts, fill_value=0)
    mat_p = pd.crosstab(top500_p["source"], top500_p["target"]).reindex(index=ccc_cts, columns=ccc_cts, fill_value=0)
    diff_mat = mat_p - mat_n
    short_idx = [shorten_ct(s) for s in ccc_cts]
    diff_mat.index = short_idx
    diff_mat.columns = short_idx
    vmax = max(abs(diff_mat.to_numpy()).max(), 1)
    sns.heatmap(diff_mat, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax, linewidths=0.4, linecolor="white", cbar_kws={"label": "Δ Top-500 LIANA Edges (Perio − Normal)"}, ax=ax)
    ax.set_title("C. LIANA Differential Communication Matrix (Top 500)", fontweight="bold", pad=8)
    ax.set_xlabel("Target (Receiver)")
    ax.set_ylabel("Source (Sender)")
    ax.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax.tick_params(axis="y", rotation=0, labelsize=7.5)

    # Panel D: Top 12 Donor-Replicated Ligand-Receptor Axes
    ax = axes[1, 1]
    if len(ccc_df):
        top_lr = ccc_df.head(12).iloc[::-1]
        yl = np.arange(len(top_lr))
        colors_lr = ["#009e73" if (r.C1_fdr < 0.05 and r.same_direction_all3) else ("#0072b2" if r.C1_fdr < 0.05 else "#888888") for r in top_lr.itertuples()]
        ax.hlines(yl, 0, top_lr["C1_beta"], color=colors_lr, lw=2.2)
        ax.scatter(top_lr["C1_beta"], yl, color=colors_lr, s=55, zorder=3)
        ax.axvline(0, ls="--", lw=0.9, color="#555555")
        ax.set_yticks(yl)
        ax.set_yticklabels([shorten_ct(s) for s in top_lr["axis"]], fontsize=7.5)
        ax.set_xlabel("Donor-Level OLS β_disease (L×R score, ~ Study + assay + disease)")
        ax.set_title("D. Top Donor-Replicated Ligand–Receptor Axes", fontweight="bold", pad=8)
        from matplotlib.lines import Line2D
        leg = [
            Line2D([0], [0], marker="o", color="#009e73", lw=2, markersize=6, label="FDR<0.05 & same dir (3/3)"),
            Line2D([0], [0], marker="o", color="#0072b2", lw=2, markersize=6, label="FDR<0.05 (C1 only)"),
            Line2D([0], [0], marker="o", color="#888888", lw=2, markersize=6, label="FDR ≥ 0.05"),
        ]
        ax.legend(handles=leg, frameon=True, fontsize=7.2, loc="best")

    fig.suptitle(
        "Donor-Level CLR Compositional Shifts and LIANA Cell-Cell Communication (N = 26 Patients)",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figures: {FIG_PNG.relative_to(REPO_ROOT)} and {FIG_SVG.relative_to(REPO_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 02C CLR compositional and LIANA CCC audit")
    parser.add_argument("--replot", action="store_true", help="Redraw fig03 from saved CSV tables without re-running LIANA.")
    args = parser.parse_args()

    t_start = time.time()
    proc = psutil.Process()
    peak_ram = rss_gb(proc)
    print(f"[INFO] Stage 02C compositional + CCC audit starting (RSS={peak_ram:.3f} GB)")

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
    obs_c["true_patient_id"] = obs_c["donor_id_str"].map(lib_lookup["true_patient_id"]).astype(str)
    obs_c["sex_molecular"] = obs_c["donor_id_str"].map(lib_lookup["sex_molecular"]).astype(str)
    obs_c["Study_str"] = obs_c["Study"].astype(str)
    obs_c["assay_str"] = obs_c["assay"].astype(str)
    obs_c["disease_str"] = obs_c["disease"].astype(str)
    obs_c["cell_type_str"] = obs_c["cell_type"].astype(str)

    pt_meta = (
        obs_c.groupby("true_patient_id", as_index=True)
        .agg(
            Study=("Study_str", "first"),
            assay=("assay_str", "first"),
            disease=("disease_str", "first"),
            sex_molecular=("sex_molecular", "first"),
        )
        .sort_index()
    )
    print(f"[INFO] Clean cohort: {len(obs_c):,} cells | {len(pt_meta)} true patients ({(pt_meta['disease']=='normal').sum()}N / {(pt_meta['disease']=='periodontitis').sum()}P)")

    # Fast --replot path: rebuild prop_tbl from obs_c and redraw fig03 from saved CSVs
    if args.replot and COMP_CSV.exists() and LIANA_NORM_CSV.exists() and LIANA_PERIO_CSV.exists() and CCC_DONOR_CSV.exists():
        print("[INFO] --replot mode: redrawing fig03 from existing Stage 02C CSV tables...")
        comp_df = pd.read_csv(COMP_CSV)
        liana_norm = pd.read_csv(LIANA_NORM_CSV)
        liana_perio = pd.read_csv(LIANA_PERIO_CSV)
        ccc_df = pd.read_csv(CCC_DONOR_CSV)
        s2c_meta = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        ccc_cts = s2c_meta["ccc_cell_types"]
        ct_totals = obs_c["cell_type_str"].value_counts()
        major_comp_cts = sorted(ct_totals[ct_totals >= MIN_CELLS_RARE_GROUP].index.tolist())
        obs_c["comp_ct"] = np.where(obs_c["cell_type_str"].isin(major_comp_cts), obs_c["cell_type_str"], "Other rare (<500)")
        cnt_tbl = pd.crosstab(obs_c["true_patient_id"], obs_c["comp_ct"]).reindex(pt_meta.index, fill_value=0)
        prop_tbl = cnt_tbl.div(cnt_tbl.sum(axis=1), axis=0)
        plot_fig03(comp_df, prop_tbl, pt_meta, liana_norm, liana_perio, ccc_df, ccc_cts)
        return 0

    # ── PART A: Donor-Level CLR Compositional Shift ───────────────────────────
    ct_totals = obs_c["cell_type_str"].value_counts()
    major_comp_cts = sorted(ct_totals[ct_totals >= MIN_CELLS_RARE_GROUP].index.tolist())
    obs_c["comp_ct"] = np.where(obs_c["cell_type_str"].isin(major_comp_cts), obs_c["cell_type_str"], "Other rare (<500)")

    cnt_tbl = pd.crosstab(obs_c["true_patient_id"], obs_c["comp_ct"]).reindex(pt_meta.index, fill_value=0)
    prop_tbl = cnt_tbl.div(cnt_tbl.sum(axis=1), axis=0)

    # CLR with +0.5 multiplicative pseudocount
    cnt_pseudo = cnt_tbl.to_numpy(dtype=np.float64) + 0.5
    log_c = np.log(cnt_pseudo)
    clr_mat = log_c - log_c.mean(axis=1, keepdims=True)
    clr_df = pd.DataFrame(clr_mat, index=cnt_tbl.index, columns=cnt_tbl.columns)

    # Cell-level naive totals for direct contrast
    cell_norm_tot = int((obs_c["disease_str"] == "normal").sum())
    cell_perio_tot = int((obs_c["disease_str"] == "periodontitis").sum())

    comp_rows = []
    cohorts = {
        "C1_Primary_N26": (pt_meta.index, ["Study", "assay"]),
        "C2_LeaveOutCaetano38_N25": ([p for p in pt_meta.index if p != "Caetano_GSE152042_GSM4600899"], ["Study", "assay"]),
        "C3_SharedStudies_N22": (pt_meta.index[pt_meta["Study"].isin(["Williams", "Caetano"])], ["Study", "assay"]),
        "C4_WilliamsOnly_N18": (pt_meta.index[pt_meta["Study"] == "Williams"], ["assay"]),
    }

    for ct in clr_df.columns:
        # Naive cell-level two-proportion z-test (pseudoreplication contrast)
        c_n = int(obs_c[(obs_c["disease_str"] == "normal") & (obs_c["comp_ct"] == ct)].shape[0])
        c_p = int(obs_c[(obs_c["disease_str"] == "periodontitis") & (obs_c["comp_ct"] == ct)].shape[0])
        _, naive_p, _, _ = stats.chi2_contingency([[c_p, cell_perio_tot - c_p], [c_n, cell_norm_tot - c_n]])

        norm_props = prop_tbl.loc[pt_meta["disease"] == "normal", ct]
        perio_props = prop_tbl.loc[pt_meta["disease"] == "periodontitis", ct]

        row = {
            "cell_type": ct,
            "total_cells": int(cnt_tbl[ct].sum()),
            "median_pct_normal": round(100.0 * float(norm_props.median()), 3),
            "median_pct_perio": round(100.0 * float(perio_props.median()), 3),
            "naive_cell_chi2_p": float(naive_p),
        }
        for cname, (c_idx, c_covs) in cohorts.items():
            res = fit_ols_disease(clr_df.loc[c_idx, ct].to_numpy(), pt_meta.loc[c_idx], c_covs)
            row[f"{cname}_beta"] = round(res["beta"], 4)
            row[f"{cname}_ci_lo"] = round(res["ci_lo"], 4) if np.isfinite(res["ci_lo"]) else np.nan
            row[f"{cname}_ci_hi"] = round(res["ci_hi"], 4) if np.isfinite(res["ci_hi"]) else np.nan
            row[f"{cname}_p"] = float(res["p_value"])
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    for cname in cohorts:
        _, fdr, _, _ = multipletests(comp_df[f"{cname}_p"].fillna(1.0), method="fdr_bh")
        comp_df[f"{cname}_fdr"] = fdr
    _, naive_fdr, _, _ = multipletests(comp_df["naive_cell_chi2_p"].fillna(1.0), method="fdr_bh")
    comp_df["naive_cell_fdr"] = naive_fdr
    comp_df = comp_df.sort_values("C1_Primary_N26_p")
    comp_df.to_csv(COMP_CSV, index=False)
    print("\n[PART A] Top Compositional Shifts (CLR OLS, C1_Primary_N26):")
    print(comp_df[["cell_type", "median_pct_normal", "median_pct_perio", "C1_Primary_N26_beta", "C1_Primary_N26_fdr", "C2_LeaveOutCaetano38_N25_fdr", "naive_cell_fdr"]].head(10).to_string(index=False))

    # ── PART B: LIANA Cell-Cell Communication + Donor-Level Replication ───────
    ccc_cts = sorted(ct_totals[ct_totals >= MIN_CELLS_CCC_TYPE].index.tolist())
    print(f"\n[PART B] Running LIANA across {len(ccc_cts)} major cell types (>= {MIN_CELLS_CCC_TYPE} cells)")

    mat_full = load_h5_csr_float32(RAW_PATH, "raw/X")
    mat_c = mat_full[keep_mask, :].tocsr()
    del mat_full
    gc.collect()

    # Deterministic deduplication of the 9 duplicate feature_name symbols (keep highest total raw count)
    gene_totals = np.asarray(mat_c.sum(axis=0)).ravel()
    feat_syms = var["feature_name"].astype(str).to_numpy()
    sym_df = pd.DataFrame({"ens": var.index.to_numpy().astype(str), "sym": feat_syms, "tot": gene_totals, "col_idx": np.arange(len(feat_syms))})
    dup_syms = sym_df[sym_df["sym"].duplicated(keep=False)].sort_values(["sym", "tot"], ascending=[True, False])
    sym_dedup_decisions = []
    for sym, grp in dup_syms.groupby("sym"):
        kept = grp.iloc[0]["ens"]
        dropped = grp.iloc[1:]["ens"].tolist()
        sym_dedup_decisions.append({"symbol": sym, "kept_ensembl": kept, "dropped_ensembl": dropped})
    keep_gene_df = sym_df.sort_values("tot", ascending=False).drop_duplicates(subset="sym", keep="first").sort_values("col_idx")
    dedup_idx = keep_gene_df["col_idx"].to_numpy()
    dedup_syms = keep_gene_df["sym"].to_numpy()

    ccc_mask = obs_c["cell_type_str"].isin(ccc_cts).to_numpy()
    mat_ccc = mat_c[ccc_mask, :][:, dedup_idx].tocsr()
    del mat_c
    gc.collect()

    # log1p(CP10K)
    rsum = np.asarray(mat_ccc.sum(axis=1)).ravel()
    sf = (1e4 / np.where(rsum > 0, rsum, 1.0)).astype(np.float32)
    mat_ccc.data = np.log1p(mat_ccc.data * np.repeat(sf, np.diff(mat_ccc.indptr))).astype(np.float32)
    peak_ram = max(peak_ram, rss_gb(proc))

    obs_ccc = obs_c.loc[ccc_mask, ["true_patient_id", "Study_str", "assay_str", "disease_str", "cell_type_str"]].copy().reset_index(drop=True)
    obs_ccc = obs_ccc.rename(columns={"disease_str": "disease", "cell_type_str": "cell_type"})
    obs_ccc["cell_type"] = obs_ccc["cell_type"].astype("category")
    obs_ccc.index = [f"c_{i}" for i in range(len(obs_ccc))]
    ad_ccc = ad.AnnData(X=mat_ccc, obs=obs_ccc, var=pd.DataFrame(index=dedup_syms))
    del mat_ccc
    gc.collect()

    liana_res = {}
    for cond in ("normal", "periodontitis"):
        t_l0 = time.time()
        ad_sub = ad_ccc[ad_ccc.obs["disease"] == cond].copy()
        print(f"  Running LIANA rank_aggregate on {cond} ({ad_sub.n_obs:,} cells)...", flush=True)
        res_df = liana.mt.rank_aggregate(
            ad_sub,
            groupby="cell_type",
            resource_name="consensus",
            expr_prop=0.1,
            use_raw=False,
            n_perms=100,
            seed=SEED,
            inplace=False,
            verbose=False,
        )
        res_df = res_df.sort_values("magnitude_rank")
        liana_res[cond] = res_df
        print(f"  [OK] {cond}: {len(res_df):,} L-R pairs in {time.time() - t_l0:.1f}s | RSS={rss_gb(proc):.3f} GB")
        del ad_sub
        gc.collect()

    liana_res["normal"].to_csv(LIANA_NORM_CSV, index=False)
    liana_res["periodontitis"].to_csv(LIANA_PERIO_CSV, index=False)

    # ── Donor-Replicated L-R Audit (Anti-Pseudoreplication CCC Gate) ──────────
    top_n = liana_res["normal"].head(TOP_LIANA_N)[["source", "target", "ligand_complex", "receptor_complex"]]
    top_p = liana_res["periodontitis"].head(TOP_LIANA_N)[["source", "target", "ligand_complex", "receptor_complex"]]
    union_lr = pd.concat([top_n, top_p]).drop_duplicates().reset_index(drop=True)
    print(f"[PART B] Auditing {len(union_lr)} union top-{TOP_LIANA_N} L-R pairs at true_patient_id level...")

    # Precompute per-(patient, cell_type) mean log1p(CP10K) for genes referenced in union_lr
    needed_genes = set()
    for col in ("ligand_complex", "receptor_complex"):
        for s in union_lr[col].astype(str):
            for g in s.split("_"):
                needed_genes.add(g)
    sym_to_col = {s: i for i, s in enumerate(dedup_syms)}
    valid_genes = sorted([g for g in needed_genes if g in sym_to_col])
    g_idxs = [sym_to_col[g] for g in valid_genes]
    g_pos = {g: j for j, g in enumerate(valid_genes)}

    X_need = ad_ccc.X[:, g_idxs].tocsr()
    pt_ct_means: dict[tuple[str, str], np.ndarray] = {}
    for (pt_id, ct), grp in ad_ccc.obs.groupby(["true_patient_id", "cell_type"], observed=True):
        if len(grp) >= MIN_CELLS_PER_PT_CCC:
            pos = ad_ccc.obs.index.get_indexer(grp.index)
            pt_ct_means[(str(pt_id), str(ct))] = np.asarray(X_need[pos, :].mean(axis=0)).ravel()

    def complex_expr(vec: np.ndarray, complex_name: str) -> float | None:
        parts = [g for g in str(complex_name).split("_")]
        if any(g not in g_pos for g in parts):
            return None
        vals = [max(float(vec[g_pos[g]]), 0.0) for g in parts]
        return float(np.prod(vals) ** (1.0 / len(vals)))

    ccc_rows = []
    for _, lr in union_lr.iterrows():
        src, tgt, lig, rec = str(lr["source"]), str(lr["target"]), str(lr["ligand_complex"]), str(lr["receptor_complex"])
        pts_ok, scores = [], []
        for pt_id in pt_meta.index:
            v_s = pt_ct_means.get((pt_id, src))
            v_t = pt_ct_means.get((pt_id, tgt))
            if v_s is None or v_t is None:
                continue
            le = complex_expr(v_s, lig)
            re = complex_expr(v_t, rec)
            if le is None or re is None:
                continue
            pts_ok.append(pt_id)
            scores.append(le * re)
        if len(pts_ok) < 12:
            continue
        sub_m = pt_meta.loc[pts_ok]
        if (sub_m["disease"] == "periodontitis").sum() < 4 or (sub_m["disease"] == "normal").sum() < 6:
            continue
        sc_arr = np.asarray(scores, dtype=float)
        res_c1 = fit_ols_disease(sc_arr, sub_m, ["Study", "assay"])
        sh_mask = sub_m["Study"].isin(["Williams", "Caetano"]).to_numpy()
        res_sh = fit_ols_disease(sc_arr[sh_mask], sub_m.iloc[sh_mask], ["Study", "assay"])
        wi_mask = (sub_m["Study"] == "Williams").to_numpy()
        res_wi = fit_ols_disease(sc_arr[wi_mask], sub_m.iloc[wi_mask], ["assay"])

        ccc_rows.append({
            "source": src,
            "target": tgt,
            "ligand_complex": lig,
            "receptor_complex": rec,
            "axis": f"{src} -> {tgt} | {lig}:{rec}",
            "n_patients": int(len(pts_ok)),
            "n_normal": int((sub_m["disease"] == "normal").sum()),
            "n_perio": int((sub_m["disease"] == "periodontitis").sum()),
            "mean_score_normal": round(float(sc_arr[sub_m["disease"].to_numpy() == "normal"].mean()), 4),
            "mean_score_perio": round(float(sc_arr[sub_m["disease"].to_numpy() == "periodontitis"].mean()), 4),
            "C1_beta": round(res_c1["beta"], 4),
            "C1_p": float(res_c1["p_value"]),
            "Shared_beta": round(res_sh["beta"], 4),
            "Shared_p": float(res_sh["p_value"]),
            "Williams_beta": round(res_wi["beta"], 4),
            "Williams_p": float(res_wi["p_value"]),
            "same_direction_all3": bool(np.sign(res_c1["beta"]) == np.sign(res_sh["beta"]) == np.sign(res_wi["beta"])),
        })

    ccc_df = pd.DataFrame(ccc_rows)
    if len(ccc_df):
        _, ccc_df["C1_fdr"], _, _ = multipletests(ccc_df["C1_p"].fillna(1.0), method="fdr_bh")
        _, ccc_df["Shared_fdr"], _, _ = multipletests(ccc_df["Shared_p"].fillna(1.0), method="fdr_bh")
        _, ccc_df["Williams_fdr"], _, _ = multipletests(ccc_df["Williams_p"].fillna(1.0), method="fdr_bh")
        ccc_df = ccc_df.sort_values("C1_p")
    ccc_df.to_csv(CCC_DONOR_CSV, index=False)
    n_ccc_sig = int((ccc_df["C1_fdr"] < 0.05).sum()) if len(ccc_df) else 0
    print(f"[PART B] Donor-replicated L-R axes tested={len(ccc_df)} | C1_fdr<0.05={n_ccc_sig}")
    if len(ccc_df):
        print(ccc_df[["axis", "n_patients", "C1_beta", "C1_fdr", "Shared_fdr", "Williams_fdr", "same_direction_all3"]].head(10).to_string(index=False))

    # ── Figure 3: 4-Panel Publication Figure ──────────────────────────────────
    plot_fig03(comp_df, prop_tbl, pt_meta, liana_res["normal"], liana_res["periodontitis"], ccc_df, ccc_cts)

    elapsed = round(time.time() - t_start, 1)
    summary = {
        "schema_version": "3.0",
        "stage": "02c_compositional_and_ccc_audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "PerioVsNormal_N26_clean",
        "n_compositional_parts": int(len(comp_df)),
        "n_clr_sig_C1_fdr05": int((comp_df["C1_Primary_N26_fdr"] < 0.05).sum()),
        "n_clr_sig_C2_leaveout38_fdr05": int((comp_df["C2_LeaveOutCaetano38_N25_fdr"] < 0.05).sum()),
        "n_naive_cell_sig_fdr05": int((comp_df["naive_cell_fdr"] < 0.05).sum()),
        "n_ccc_cell_types": int(len(ccc_cts)),
        "ccc_cell_types": ccc_cts,
        "symbol_dedup_decisions": sym_dedup_decisions,
        "n_liana_normal_pairs": int(len(liana_res["normal"])),
        "n_liana_perio_pairs": int(len(liana_res["periodontitis"])),
        "n_union_lr_audited": int(len(ccc_df)),
        "n_ccc_donor_sig_fdr05": n_ccc_sig,
        "elapsed_seconds": elapsed,
        "ram_budget": {"limit_gb": RAM_LIMIT_GB, "peak_rss_gb": round(peak_ram, 4), "within_budget": bool(peak_ram <= RAM_LIMIT_GB)},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {SUMMARY_JSON.relative_to(REPO_ROOT)} | elapsed={elapsed}s | peak_ram={peak_ram:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
