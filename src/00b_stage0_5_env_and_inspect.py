"""Stage 0.5: Preflight inspection of raw .h5ad, counts scale, donor/batch balance, RAM budget, and CUDA GPU."""

from __future__ import annotations

import gc
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "periodontitis_meta_atlas.h5ad"
PREFLIGHT_JSON = REPO_ROOT / "results" / "audits" / "stage0_5_preflight.json"
CROSSTAB_CSV = REPO_ROOT / "results" / "tables" / "stage0_5_donor_crosstab.csv"

SAMPLE_CELLS = 2000
RAM_LIMIT_GB = 10.0


def rss_gb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024**3)


def read_h5_sparse_sample(h5f: h5py.File, group_path: str, label: str, n_obs: int) -> dict:
    """Inspect dtype, sparsity, non-negativity, NaN/Inf, and integer fraction directly via h5py."""
    grp = h5f[group_path]
    n_sample = min(SAMPLE_CELLS, n_obs)
    if isinstance(grp, h5py.Dataset):
        vals = np.asarray(grp[:n_sample, :]).ravel()
        is_sparse = False
        fmt = "dense"
    else:
        enc = grp.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode("utf-8", errors="ignore")
        indptr = grp["indptr"][: n_sample + 1]
        end = int(indptr[-1])
        vals = np.asarray(grp["data"][:end])
        is_sparse = True
        fmt = "csr" if "csr" in enc else ("csc" if "csc" in enc else str(enc))

    dtype_str = str(vals.dtype)
    if vals.size == 0:
        return {
            "label": label,
            "is_sparse": is_sparse,
            "format": fmt,
            "dtype": dtype_str,
            "sampled_cells": int(n_sample),
            "n_nonzero_sampled": 0,
            "empty": True,
        }

    nan_count = int(np.isnan(vals).sum()) if np.issubdtype(vals.dtype, np.floating) else 0
    inf_count = int(np.isinf(vals).sum()) if np.issubdtype(vals.dtype, np.floating) else 0
    finite_vals = vals[np.isfinite(vals)] if np.issubdtype(vals.dtype, np.floating) else vals
    vmin = float(finite_vals.min()) if finite_vals.size else float("nan")
    vmax = float(finite_vals.max()) if finite_vals.size else float("nan")
    neg_count = int((finite_vals < 0).sum())
    int_frac = float(np.mean(finite_vals == np.floor(finite_vals))) if finite_vals.size else 0.0
    is_raw_counts_like = bool(nan_count == 0 and inf_count == 0 and neg_count == 0 and int_frac > 0.9999 and vmax >= 10)

    return {
        "label": label,
        "is_sparse": bool(is_sparse),
        "format": fmt,
        "dtype": dtype_str,
        "sampled_cells": int(n_sample),
        "n_nonzero_sampled": int(vals.size),
        "min": round(vmin, 6),
        "max": round(vmax, 6),
        "neg_count": neg_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "exact_integer_fraction": round(int_frac, 6),
        "is_raw_integer_counts_like": is_raw_counts_like,
    }


def load_h5_csr_float32(path: Path, group_path: str) -> sp.csr_matrix:
    """Load an HDF5 sparse matrix group directly into CSR float32 without anndata backed slicing."""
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


def infer_study(donor_id: str) -> str:
    s = str(donor_id)
    for prefix in ("Williams", "Caetano", "Pagella", "Huang"):
        if s.startswith(prefix):
            return prefix
    if "_" in s:
        return s.split("_", 1)[0]
    return "unknown"


def check_cuda() -> dict:
    info: dict = {"available": False}
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["available"] = bool(torch.cuda.is_available())
        if info["available"]:
            info["device_count"] = int(torch.cuda.device_count())
            info["device_name"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"{cap[0]}.{cap[1]}"
            torch.manual_seed(42)
            a = torch.randn((1024, 1024), device="cuda:0", dtype=torch.float32)
            b = torch.randn((1024, 1024), device="cuda:0", dtype=torch.float32)
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
            info["matmul_1024_ok"] = bool(torch.isfinite(c).all().item())
            info["matmul_checksum"] = round(float(c[0, 0].item()), 6)
            del a, b, c
            torch.cuda.empty_cache()
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def get_versions() -> dict:
    pkgs = [
        "torch",
        "torchvision",
        "scanpy",
        "anndata",
        "scvi-tools",
        "harmonypy",
        "pydeseq2",
        "scib-metrics",
        "liana",
        "statsmodels",
        "scipy",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
        "psutil",
        "pytest",
        "h5py",
    ]
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def main() -> int:
    if not RAW_PATH.exists():
        print(f"[ERROR] Raw .h5ad not found: {RAW_PATH}", file=sys.stderr)
        return 1

    proc = psutil.Process()
    ram_baseline = rss_gb(proc)
    peak_ram = ram_baseline

    print(f"[INFO] Opening {RAW_PATH.name} in backed='r' mode (baseline RSS: {ram_baseline:.3f} GB)")
    adata = ad.read_h5ad(RAW_PATH, backed="r")
    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    obs_cols = list(adata.obs.columns)
    var_cols = list(adata.var.columns)
    layers_keys = list(adata.layers.keys())
    obsm_keys = list(adata.obsm.keys())
    has_raw = adata.raw is not None
    raw_shape = [int(adata.raw.n_obs), int(adata.raw.n_vars)] if has_raw else None

    print(f"[INFO] Shape: {n_obs:,} cells x {n_vars:,} genes | has_raw={has_raw} | raw_shape={raw_shape}")
    print(f"[INFO] obs columns ({len(obs_cols)}): {obs_cols}")
    print(f"[INFO] var columns ({len(var_cols)}): {var_cols}")
    print(f"[INFO] layers: {layers_keys} | obsm: {obsm_keys}")

    scale_checks = []
    with h5py.File(RAW_PATH, "r") as h5f:
        scale_checks.append(read_h5_sparse_sample(h5f, "X", "X", n_obs))
        if has_raw and "raw/X" in h5f:
            scale_checks.append(read_h5_sparse_sample(h5f, "raw/X", "raw.X", n_obs))
        for lkey in layers_keys:
            if f"layers/{lkey}" in h5f:
                scale_checks.append(read_h5_sparse_sample(h5f, f"layers/{lkey}", f"layers[{lkey}]", n_obs))

    for sc_res in scale_checks:
        print(f"[SCALE] {sc_res['label']}: {sc_res}")

    obs = adata.obs.copy()
    peak_ram = max(peak_ram, rss_gb(proc))

    # Determine donor / study / assay / disease columns
    donor_col = "donor_id" if "donor_id" in obs.columns else obs.columns[0]
    disease_col = "disease" if "disease" in obs.columns else None
    assay_col = "assay" if "assay" in obs.columns else None
    cell_type_col = "cell_type" if "cell_type" in obs.columns else None

    study_col = "Study" if "Study" in obs.columns else "inferred_study"
    obs["inferred_study"] = obs[study_col].astype(str) if study_col in obs.columns else obs[donor_col].astype(str).map(infer_study)
    # Check if an explicit study/batch/dataset column exists
    candidate_batch_cols = [
        c for c in obs.columns
        if any(k in c.lower() for k in ("study", "batch", "dataset", "source", "cohort", "sample", "orig"))
    ]
    print(f"[INFO] Candidate batch/sample columns in obs: {candidate_batch_cols}")

    donor_table_cols = [donor_col, "inferred_study"]
    if disease_col:
        donor_table_cols.append(disease_col)
    if assay_col:
        donor_table_cols.append(assay_col)
    for c in candidate_batch_cols:
        if c not in donor_table_cols and obs[c].nunique(dropna=False) <= 60:
            donor_table_cols.append(c)

    donor_cells = obs.groupby(donor_col, observed=True).size().rename("n_cells")
    donor_meta = obs[donor_table_cols].drop_duplicates().merge(donor_cells, on=donor_col, how="left")
    CROSSTAB_CSV.parent.mkdir(parents=True, exist_ok=True)
    donor_meta.sort_values(["inferred_study", donor_col]).to_csv(CROSSTAB_CSV, index=False)

    n_unique_donors = int(obs[donor_col].nunique())
    donors_per_disease = (
        obs.groupby(disease_col, observed=True)[donor_col].nunique().to_dict() if disease_col else {}
    )
    assay_x_disease = (
        pd.crosstab(
            obs[[donor_col, assay_col, disease_col]].drop_duplicates()[assay_col].astype(str),
            obs[[donor_col, assay_col, disease_col]].drop_duplicates()[disease_col].astype(str),
        )
        if (assay_col and disease_col)
        else pd.DataFrame()
    )
    study_x_disease = (
        pd.crosstab(
            obs[[donor_col, "inferred_study", disease_col]].drop_duplicates()["inferred_study"].astype(str),
            obs[[donor_col, "inferred_study", disease_col]].drop_duplicates()[disease_col].astype(str),
        )
        if disease_col
        else pd.DataFrame()
    )
    study_x_assay = (
        pd.crosstab(
            obs[[donor_col, "inferred_study", assay_col]].drop_duplicates()["inferred_study"].astype(str),
            obs[[donor_col, "inferred_study", assay_col]].drop_duplicates()[assay_col].astype(str),
        )
        if assay_col
        else pd.DataFrame()
    )

    print(f"\n[SUMMARY] Unique {donor_col}: {n_unique_donors}")
    print(f"[SUMMARY] Donors per disease: {donors_per_disease}")
    if not assay_x_disease.empty:
        print("\n[CROSSTAB] Unique donors: assay x disease")
        print(assay_x_disease.to_string())
    if not study_x_disease.empty:
        print("\n[CROSSTAB] Unique donors: inferred_study x disease")
        print(study_x_disease.to_string())
    if not study_x_assay.empty:
        print("\n[CROSSTAB] Unique donors: inferred_study x assay")
        print(study_x_assay.to_string())

    # Cell type counts
    cell_type_counts = {}
    if cell_type_col:
        vc = obs[cell_type_col].astype(str).value_counts()
        cell_type_counts = {str(k): int(v) for k, v in vc.items()}
        print(f"\n[SUMMARY] Unique {cell_type_col}: {len(vc)} (top 15 shown)")
        for k, v in vc.head(15).items():
            print(f"  {k:45s}: {v:,}")

    # Close backed handle before controlled sparse float32 in-memory load test
    adata.file.close()
    del adata
    gc.collect()

    # Determine which matrix holds raw counts
    raw_count_source = None
    for sc_res in scale_checks:
        if sc_res.get("is_raw_integer_counts_like"):
            raw_count_source = sc_res["label"]
            break

    print(f"\n[INFO] Preferred raw integer count source: {raw_count_source}")
    ram_before_load = rss_gb(proc)

    if raw_count_source == "raw.X":
        mat = load_h5_csr_float32(RAW_PATH, "raw/X")
    elif raw_count_source and raw_count_source.startswith("layers["):
        lkey = raw_count_source[len("layers[") : -1]
        mat = load_h5_csr_float32(RAW_PATH, f"layers/{lkey}")
    else:
        mat = load_h5_csr_float32(RAW_PATH, "X")

    ram_after_csr = rss_gb(proc)
    peak_ram = max(peak_ram, ram_after_csr)

    umi_per_cell = np.asarray(mat.sum(axis=1)).ravel()
    obs["total_umi"] = umi_per_cell
    donor_umi = obs.groupby(donor_col, observed=True)["total_umi"].agg(["count", "sum", "median", "mean"])
    donor_cells_summary = {
        "min": int(donor_cells.min()),
        "q25": float(donor_cells.quantile(0.25)),
        "median": float(donor_cells.median()),
        "q75": float(donor_cells.quantile(0.75)),
        "max": int(donor_cells.max()),
    }
    umi_summary = {
        "per_cell_min": float(umi_per_cell.min()),
        "per_cell_median": float(np.median(umi_per_cell)),
        "per_cell_max": float(umi_per_cell.max()),
        "per_donor_median_total_umi": float(donor_umi["sum"].median()),
        "per_donor_min_total_umi": float(donor_umi["sum"].min()),
        "per_donor_max_total_umi": float(donor_umi["sum"].max()),
    }
    print(f"[SUMMARY] Cells per donor: {donor_cells_summary}")
    print(f"[SUMMARY] UMI summary ({raw_count_source or 'X'}): {umi_summary}")
    print(f"[RAM] baseline={ram_baseline:.3f} GB | before_load={ram_before_load:.3f} GB | after_csr_float32={ram_after_csr:.3f} GB | peak={peak_ram:.3f} GB")

    nnz = int(mat.nnz)
    del mat, umi_per_cell, obs
    gc.collect()

    cuda_info = check_cuda()
    versions = get_versions()
    print(f"[CUDA] {cuda_info}")

    # Check if raw counts exist and RAM is within budget
    warnings = []
    blockers = []
    if raw_count_source is None:
        blockers.append({"code": "NO_RAW_INTEGER_COUNTS", "message": "No matrix passed raw integer count check."})
    if peak_ram > RAM_LIMIT_GB:
        blockers.append({"code": "RAM_BUDGET_EXCEEDED", "message": f"Peak RAM {peak_ram:.2f} GB > {RAM_LIMIT_GB:.2f} GB."})
    elif peak_ram > 8.5:
        warnings.append(f"Peak RAM {peak_ram:.2f} GB leaves < 1.5 GB headroom below 10.0 GB budget.")
    if not cuda_info.get("available"):
        warnings.append("CUDA GPU not available; scVI will fall back to CPU unless resolved.")

    result = {
        "schema_version": "3.0",
        "stage": "00_5_preflight_env_and_budget",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "file": str(RAW_PATH.relative_to(REPO_ROOT)),
        "shape": {"n_obs": n_obs, "n_vars": n_vars, "raw_shape": raw_shape, "nnz_loaded": nnz},
        "obs_columns": obs_cols,
        "var_columns": var_cols,
        "layers_keys": layers_keys,
        "obsm_keys": obsm_keys,
        "candidate_batch_columns": candidate_batch_cols,
        "has_raw": has_raw,
        "raw_count_source": raw_count_source,
        "scale_checks": scale_checks,
        "donor_column": donor_col,
        "n_unique_donors": n_unique_donors,
        "donors_per_disease": {str(k): int(v) for k, v in donors_per_disease.items()},
        "assay_x_disease_donors": assay_x_disease.to_dict(orient="index") if not assay_x_disease.empty else {},
        "study_x_disease_donors": study_x_disease.to_dict(orient="index") if not study_x_disease.empty else {},
        "study_x_assay_donors": study_x_assay.to_dict(orient="index") if not study_x_assay.empty else {},
        "n_unique_cell_types": len(cell_type_counts),
        "cell_type_counts": cell_type_counts,
        "donor_cells_summary": donor_cells_summary,
        "umi_summary": umi_summary,
        "ram_budget": {
            "limit_gb": RAM_LIMIT_GB,
            "baseline_rss_gb": round(ram_baseline, 4),
            "after_csr_float32_rss_gb": round(ram_after_csr, 4),
            "peak_rss_gb": round(peak_ram, 4),
            "within_budget": bool(peak_ram <= RAM_LIMIT_GB),
        },
        "cuda": cuda_info,
        "versions": versions,
        "severity_counts": {
            "BLOCKER": len(blockers),
            "MAJOR": len(warnings),
            "MINOR": 0,
        },
        "blockers": blockers,
        "warnings": warnings,
    }
    PREFLIGHT_JSON.parent.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {PREFLIGHT_JSON.relative_to(REPO_ROOT)}")
    print(f"[OK] Wrote {CROSSTAB_CSV.relative_to(REPO_ROOT)}")
    return 0 if not blockers else 1


if __name__ == "__main__":
    raise SystemExit(main())
