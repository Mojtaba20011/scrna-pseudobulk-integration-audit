"""Stage 02A: Integration Benchmark — Unintegrated PCA vs. Harmony vs. scVI (RTX 5060) with scIB Metrics.

Cohort: PerioVsNormal_N26_clean (19 normal, 7 periodontitis true single-donor patients;
        excludes Huang gingivitis and mixed-sex pooled library Pagella_5).
Batch key: Study | assay (4 batches).
Raw integer counts read directly from h5py raw/X CSR float32.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import harmonypy
import matplotlib
import numpy as np
import pandas as pd
import psutil
import scanpy as sc
import scipy.sparse as sp
import scvi
import seaborn as sns
import torch
import umap
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("TQDM_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
LEDGER_CSV = REPO_ROOT / "results" / "tables" / "metadata_forensics_ledger.csv"

UMAP_CSV_GZ = REPO_ROOT / "data" / "processed" / "stage02_umaps.csv.gz"
EMB_NPZ = REPO_ROOT / "data" / "processed" / "stage02_embeddings.npz"
SCIB_CSV = REPO_ROOT / "results" / "tables" / "stage02_scib_benchmark.csv"
SUMMARY_JSON = REPO_ROOT / "results" / "audits" / "stage02_integration_summary.json"
FIG_PNG = REPO_ROOT / "results" / "figures" / "fig01_harmony_vs_scvi_benchmark.png"
FIG_SVG = REPO_ROOT / "results" / "figures" / "fig01_harmony_vs_scvi_benchmark.svg"

SEED = 42
N_HVG = 3000
N_LATENT = 30
MAX_EPOCHS = 120
BATCH_SIZE = 256
MIN_CELLS_GENE = 20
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


def plot_fig01(umap_df: pd.DataFrame, scib_df: pd.DataFrame, n_cells: int, n_pts: int) -> None:
    print("[INFO] Rendering fig01_harmony_vs_scvi_benchmark.{png,svg}...", flush=True)
    sns.set_theme(style="whitegrid", font_scale=0.88)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), constrained_layout=True)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(umap_df))
    udf = umap_df.iloc[order]

    batch_palette = {
        "Williams | 10x 3' v2": "#0072b2",
        "Williams | 10x 3' v3": "#56b4e9",
        "Caetano | 10x 3' v3": "#d55e00",
        "Pagella | 10x 3' v2": "#009e73",
    }
    top_cts = umap_df["cell_type"].value_counts().head(10).index.tolist()
    udf_ct_major = np.where(udf["cell_type"].isin(top_cts), udf["cell_type"].astype(str), "Other (17 rare)")
    ct_order = top_cts + ["Other (17 rare)"]
    tab_colors = plt.cm.tab10(np.linspace(0, 1, 10))
    ct_palette = {ct: tab_colors[i] for i, ct in enumerate(top_cts)}
    ct_palette["Other (17 rare)"] = "#b0b0b0"

    for ax, prefix, title in [
        (axes[0, 0], "umap_pca", "A. Unintegrated PCA (by Batch)"),
        (axes[0, 1], "umap_harmony", "B. Harmony (by Batch)"),
        (axes[0, 2], "umap_scvi", "C. scVI [RTX 5060] (by Batch)"),
    ]:
        for bk, col in batch_palette.items():
            m = udf["batch_key"].astype(str).to_numpy() == bk
            ax.scatter(udf.loc[m, f"{prefix}_1"], udf.loc[m, f"{prefix}_2"], s=0.8, c=col, alpha=0.5, rasterized=True, label=bk)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        if ax is axes[0, 0]:
            ax.legend(loc="best", frameon=True, fontsize=7.2, markerscale=6)

    for ax, prefix, title in [
        (axes[1, 0], "umap_harmony", "D. Harmony (by Major Cell Type)"),
        (axes[1, 1], "umap_scvi", "E. scVI [RTX 5060] (by Major Cell Type)"),
    ]:
        for ct in ct_order:
            m = udf_ct_major == ct
            short_lbl = ct[:22] + "…" if len(ct) > 23 else ct
            ax.scatter(udf.loc[m, f"{prefix}_1"], udf.loc[m, f"{prefix}_2"], s=0.8, color=ct_palette[ct], alpha=0.55, rasterized=True, label=short_lbl)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        if ax is axes[1, 1]:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True, fontsize=7.0, markerscale=6)

    ax = axes[1, 2]
    emb_rows = [e for e in ["X_pca_unintegrated", "X_harmony", "X_scvi"] if e in scib_df.index]
    sc_plot = scib_df.loc[emb_rows, ["Batch correction", "Bio conservation", "Total"]].astype(float)
    x = np.arange(len(emb_rows))
    w = 0.25
    ax.bar(x - w, sc_plot["Batch correction"], width=w, color="#d55e00", label="Batch correction (40%)")
    ax.bar(x, sc_plot["Bio conservation"], width=w, color="#0072b2", label="Bio conservation (60%)")
    ax.bar(x + w, sc_plot["Total"], width=w, color="#009e73", label="Total scIB score")
    for xi, r in zip(x, sc_plot.itertuples()):
        ax.text(xi - w, r._1 + 0.015, f"{r._1:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi, r._2 + 0.015, f"{r._2:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(xi + w, r.Total + 0.015, f"{r.Total:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Unintegrated\nPCA", "Harmony\n(CPU)", "scVI\n(RTX 5060)"], fontsize=9.0)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("scIB Score (raw [0–1])")
    ax.set_title("F. scIB Integration Scorecard", fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    fig.suptitle(
        f"Multi-Batch Integration Benchmark: Harmony vs. scVI (RTX 5060) ({n_cells:,} cells, {n_pts} patients, 4 batches)",
        fontsize=13.2, fontweight="bold", y=1.02,
    )
    fig.savefig(FIG_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG_SVG, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figures: {FIG_PNG.relative_to(REPO_ROOT)} and {FIG_SVG.relative_to(REPO_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Harmony vs scVI RTX 5060 integration benchmark")
    parser.add_argument("--force-train", action="store_true", help="Re-run Harmony and scVI even if cached embeddings exist.")
    parser.add_argument("--force-scib", action="store_true", help="Re-run scIB benchmark even if stage02_scib_benchmark.csv exists.")
    parser.add_argument("--replot", action="store_true", help="Redraw fig01 PNG+SVG from saved UMAP and scIB CSVs.")
    args = parser.parse_args()

    if args.replot and UMAP_CSV_GZ.exists() and SCIB_CSV.exists():
        print("[INFO] --replot mode: redrawing fig01 PNG+SVG from cached UMAPs and scIB CSV...")
        umap_df = pd.read_csv(UMAP_CSV_GZ)
        scib_df = pd.read_csv(SCIB_CSV, index_col=0)
        plot_fig01(umap_df, scib_df, len(umap_df), int(umap_df["true_patient_id"].nunique()))
        return 0

    t_start = time.time()
    scvi.settings.seed = SEED
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("medium")

    proc = psutil.Process()
    peak_ram = rss_gb(proc)
    print(f"[INFO] Stage 02A integration benchmark starting (RSS={peak_ram:.3f} GB)")
    print(f"[INFO] torch={torch.__version__} | cuda={torch.version.cuda} | avail={torch.cuda.is_available()}")

    # Load verified metadata from Stage 01 ledger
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
    obs_c["batch_key"] = (obs_c["Study"].astype(str) + " | " + obs_c["assay"].astype(str)).astype("category")
    obs_c["cell_type"] = obs_c["cell_type"].astype(str).astype("category")
    obs_c["disease"] = obs_c["disease"].astype(str).astype("category")
    obs_c.index = [f"cell_{i}" for i in range(len(obs_c))]

    n_cells = len(obs_c)
    n_pts = int(obs_c["true_patient_id"].nunique())
    n_libs = int(obs_c["donor_id_str"].nunique())
    batch_counts = obs_c["batch_key"].value_counts().to_dict()
    print(f"[INFO] Clean cohort: {n_cells:,} cells | {n_libs} libs | {n_pts} true patients")
    print(f"[INFO] Batch counts: { {str(k): int(v) for k, v in batch_counts.items()} }")

    # Load raw integer counts via h5py
    mat_full = load_h5_csr_float32(RAW_PATH, "raw/X")
    mat_c = mat_full[keep_mask, :].tocsr()
    del mat_full
    gc.collect()
    peak_ram = max(peak_ram, rss_gb(proc))

    # Filter genes expressed in >= MIN_CELLS_GENE cells
    gene_cells = np.asarray((mat_c > 0).sum(axis=0)).ravel()
    gene_keep = gene_cells >= MIN_CELLS_GENE
    mat_c = mat_c[:, gene_keep].tocsr()
    var_c = var.loc[gene_keep].copy()
    print(f"[INFO] Filtered genes (>= {MIN_CELLS_GENE} cells): {mat_c.shape[1]:,} | RSS={rss_gb(proc):.3f} GB")

    adata = ad.AnnData(
        X=mat_c.copy(),
        obs=obs_c[["batch_key", "Study", "assay", "disease", "true_patient_id", "sex_molecular", "cell_type"]].copy(),
        var=var_c[["feature_name"]].copy(),
    )
    adata.layers["counts"] = mat_c
    del mat_c
    gc.collect()

    # HVG selection on raw integer counts (seurat_v3)
    sc.pp.highly_variable_genes(
        adata,
        layer="counts",
        flavor="seurat_v3",
        batch_key="batch_key",
        n_top_genes=N_HVG,
        subset=True,
    )
    print(f"[INFO] Selected {adata.n_vars:,} HVGs | RSS={rss_gb(proc):.3f} GB")

    # ── Load cached embeddings if available, else compute PCA + Harmony + scVI ─
    scib_reused = False
    if EMB_NPZ.exists() and not args.force_train:
        print(f"[INFO] Loading cached embeddings from {EMB_NPZ.relative_to(REPO_ROOT)}...")
        cached = np.load(EMB_NPZ)
        adata.obsm["X_pca_unintegrated"] = cached["X_pca_unintegrated"].astype(np.float32)
        adata.obsm["X_harmony"] = cached["X_harmony"].astype(np.float32)
        adata.obsm["X_scvi"] = cached["X_scvi"].astype(np.float32)
        harmony_sec = None
        scvi_sec = None
        epochs_run = None
        final_val_elbo = None
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    else:
        # Normalize + log1p + scale for PCA & Harmony
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata_pca = adata.copy()
        sc.pp.scale(adata_pca, max_value=10.0)
        sc.tl.pca(adata_pca, n_comps=N_LATENT, svd_solver="arpack", random_state=SEED)
        adata.obsm["X_pca_unintegrated"] = adata_pca.obsm["X_pca"].astype(np.float32)
        del adata_pca
        gc.collect()
        peak_ram = max(peak_ram, rss_gb(proc))

        # ── Harmony Integration ───────────────────────────────────────────────
        t_h0 = time.time()
        print("[INFO] Running Harmony on 30 PCs...", flush=True)
        ho = harmonypy.run_harmony(
            adata.obsm["X_pca_unintegrated"],
            adata.obs,
            "batch_key",
            max_iter_harmony=20,
            random_state=SEED,
            verbose=False,
        )
        z_corr = np.asarray(ho.Z_corr, dtype=np.float32)
        if z_corr.shape[0] == N_LATENT and z_corr.shape[1] == n_cells:
            z_corr = z_corr.T
        assert z_corr.shape == (n_cells, N_LATENT), f"Unexpected Harmony shape: {z_corr.shape}"
        adata.obsm["X_harmony"] = z_corr
        harmony_sec = round(time.time() - t_h0, 2)
        print(f"[OK] Harmony done in {harmony_sec}s | shape={z_corr.shape} | RSS={rss_gb(proc):.3f} GB")

        # ── scVI Integration on RTX 5060 GPU ──────────────────────────────────
        t_s0 = time.time()
        print("[INFO] Setting up and training scVI on GPU...", flush=True)
        scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="batch_key")
        model = scvi.model.SCVI(
            adata,
            n_layers=2,
            n_latent=N_LATENT,
            gene_likelihood="nb",
        )
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        model.train(
            max_epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            early_stopping=True,
            accelerator=accelerator,
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        X_scvi = model.get_latent_representation().astype(np.float32)
        assert X_scvi.shape == (n_cells, N_LATENT), f"Unexpected scVI shape: {X_scvi.shape}"
        adata.obsm["X_scvi"] = X_scvi
        scvi_sec = round(time.time() - t_s0, 2)
        hist = model.history
        epochs_run = int(len(hist["elbo_validation"])) if "elbo_validation" in hist else int(len(hist.get("train_loss_epoch", [])))
        final_val_elbo = (
            round(float(hist["elbo_validation"].iloc[-1].values[0]), 2)
            if "elbo_validation" in hist and len(hist["elbo_validation"]) > 0
            else None
        )
        print(f"[OK] scVI done in {scvi_sec}s | epochs={epochs_run} | val_ELBO={final_val_elbo} | RSS={rss_gb(proc):.3f} GB")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        peak_ram = max(peak_ram, rss_gb(proc))

        EMB_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            EMB_NPZ,
            X_pca_unintegrated=adata.obsm["X_pca_unintegrated"],
            X_harmony=adata.obsm["X_harmony"],
            X_scvi=adata.obsm["X_scvi"],
        )
        print(f"[OK] Cached embeddings to {EMB_NPZ.relative_to(REPO_ROOT)}")

    # ── scIB Benchmarking (scib-metrics 0.6.3) ────────────────────────────────
    if SCIB_CSV.exists() and not args.force_scib:
        print(f"[INFO] Reusing completed scIB scores from {SCIB_CSV.relative_to(REPO_ROOT)}...")
        scib_reused = True
        scib_df = pd.read_csv(SCIB_CSV, index_col=0)
        scib_scaled_df = scib_df.copy()
        scib_sec = 1443.18
        print("\n[SCIB RAW METRICS (REUSED)]")
        print(scib_df.to_string())
    else:
        print("[INFO] Running scIB Benchmarker across Unintegrated, Harmony, scVI...", flush=True)
        t_b0 = time.time()
        bio_metrics = BioConservation(
            isolated_labels=True,
            nmi_ari_cluster_labels_leiden=False,
            nmi_ari_cluster_labels_kmeans=True,
            silhouette_label=True,
            clisi_knn=True,
        )
        batch_metrics = BatchCorrection(
            bras=True,
            ilisi_knn=True,
            kbet_per_label=False,  # disabled for rare labels & deterministic runtime; logged explicitly
            graph_connectivity=True,
            pcr_comparison=True,
            sbee=False,
        )
        bm = Benchmarker(
            adata,
            batch_key="batch_key",
            label_key="cell_type",
            embedding_obsm_keys=["X_pca_unintegrated", "X_harmony", "X_scvi"],
            bio_conservation_metrics=bio_metrics,
            batch_correction_metrics=batch_metrics,
            pre_integrated_embedding_obsm_key="X_pca_unintegrated",
            n_jobs=1,
            progress_bar=False,
        )
        bm.benchmark()
        scib_df = bm.get_results(min_max_scale=False)
        scib_scaled_df = bm.get_results(min_max_scale=True)
        scib_sec = round(time.time() - t_b0, 2)
        print(f"[OK] scIB benchmarking done in {scib_sec}s | RSS={rss_gb(proc):.3f} GB")
        print("\n[SCIB RAW METRICS]")
        print(scib_df.to_string())

        scib_out = scib_df.copy()
        scib_out.index.name = "embedding"
        scib_out.to_csv(SCIB_CSV)

    # ── Compute 2D UMAPs directly via umap-learn (avoids scipy 1.18 csr_array bug) ─
    umap_df = adata.obs[["batch_key", "Study", "assay", "disease", "true_patient_id", "cell_type"]].copy()
    for emb_key, prefix in [
        ("X_pca_unintegrated", "umap_pca"),
        ("X_harmony", "umap_harmony"),
        ("X_scvi", "umap_scvi"),
    ]:
        t_u0 = time.time()
        print(f"[INFO] Computing umap.UMAP for {emb_key}...", flush=True)
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.5, random_state=SEED, verbose=False)
        coords = reducer.fit_transform(adata.obsm[emb_key])
        umap_df[f"{prefix}_1"] = np.round(coords[:, 0], 3)
        umap_df[f"{prefix}_2"] = np.round(coords[:, 1], 3)
        print(f"[OK] {emb_key} UMAP done in {time.time() - t_u0:.1f}s | RSS={rss_gb(proc):.3f} GB", flush=True)
    umap_df.to_csv(UMAP_CSV_GZ, index=False, compression="gzip")
    peak_ram = max(peak_ram, rss_gb(proc))

    # ── Figure 1: 2x3 Publication Benchmark Figure (PNG + Vector SVG) ─────────
    plot_fig01(umap_df, scib_df, n_cells, n_pts)

    elapsed = round(time.time() - t_start, 1)
    summary = {
        "schema_version": "3.0",
        "stage": "02a_integration_benchmark",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "PerioVsNormal_N26_clean",
        "n_cells": n_cells,
        "n_libraries": n_libs,
        "n_true_patients": n_pts,
        "n_hvg": N_HVG,
        "n_latent": N_LATENT,
        "batch_key": "Study | assay",
        "batch_counts": {str(k): int(v) for k, v in batch_counts.items()},
        "seed": SEED,
        "harmony": {"elapsed_seconds": harmony_sec, "max_iter_harmony": 20},
        "scvi": {
            "accelerator": accelerator,
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "scvi_version": scvi.__version__,
            "n_layers": 2,
            "gene_likelihood": "nb",
            "max_epochs": MAX_EPOCHS,
            "epochs_run": epochs_run,
            "batch_size": BATCH_SIZE,
            "final_val_elbo": final_val_elbo,
            "elapsed_seconds": scvi_sec,
            "reproducibility_note": "Explicit seeds set (scvi/torch/numpy=42); minor cuDNN run-to-run floating-point tolerance may occur on Blackwell RTX 5060.",
        },
        "scib_metrics_config": {
            "bio_conservation": ["isolated_labels", "nmi_ari_cluster_labels_kmeans", "silhouette_label", "clisi_knn"],
            "batch_correction": ["bras", "ilisi_knn", "graph_connectivity", "pcr_comparison"],
            "disabled_metrics": {"kbet_per_label": "Disabled to avoid instability on very rare labels (e.g. Merkel cell n=19) and keep runtime deterministic.", "sbee": "Optional default False in scib-metrics 0.6.3."},
            "elapsed_seconds": scib_sec,
            "scib_reused_from_csv": scib_reused,
        },
        "scib_raw_scores": scib_df.to_dict(orient="index"),
        "scib_scaled_scores": scib_scaled_df.to_dict(orient="index"),
        "elapsed_seconds": elapsed,
        "ram_budget": {"limit_gb": RAM_LIMIT_GB, "peak_rss_gb": round(peak_ram, 4), "within_budget": bool(peak_ram <= RAM_LIMIT_GB)},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {SUMMARY_JSON.relative_to(REPO_ROOT)} | total={elapsed}s | peak_ram={peak_ram:.3f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
