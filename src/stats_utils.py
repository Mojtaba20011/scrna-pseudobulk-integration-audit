"""Lightweight pure-scientific helper functions (numpy/pandas/scipy/statsmodels only).

Shared between pipeline scripts and CI smoke tests (`tests/test_smoke.py`) so CI
does not require heavy single-cell/GPU packages (`anndata`, `scanpy`, `scvi-tools`, `liana`).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.outliers_influence import variance_inflation_factor


def map_true_patient_id(study: str, sample_id: str, donor_id: str) -> str:
    """Collapse confirmed multi-site Williams biopsies (PD161/PD161b, PD164/PD164b/PD164c)."""
    s_study = str(study).strip()
    s_sid = str(sample_id).strip()
    if s_study == "Williams" and s_sid.startswith("PD"):
        stem = re.sub(r"[a-z]+$", "", s_sid)
        return f"Williams_{stem}"
    return str(donor_id).strip()


def design_rank_and_vif(
    df: pd.DataFrame,
    cohort_name: str,
    formula_label: str,
    cat_cols: list[str],
    num_cols: list[str] | None = None,
) -> dict:
    """Compute design-matrix rank, condition number, and per-predictor VIF."""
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


def aggregate_pseudobulk(mat: sp.csr_matrix, unit_codes: np.ndarray, n_units: int) -> np.ndarray:
    """Exact integer count summation per unit using sparse indicator multiplication."""
    n_cells = mat.shape[0]
    agg = sp.csr_matrix(
        (np.ones(n_cells, dtype=np.float32), (unit_codes, np.arange(n_cells))),
        shape=(n_units, n_cells),
    )
    return np.rint((agg @ mat).toarray()).astype(np.int32)


def fit_ols_disease(
    y: np.ndarray,
    meta_df: pd.DataFrame,
    covs: list[str],
    target: str = "disease",
    case_label: str = "periodontitis",
) -> dict:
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
        return {
            "beta": 0.0,
            "se": np.nan,
            "t_stat": np.nan,
            "p_value": 1.0,
            "ci_lo": np.nan,
            "ci_hi": np.nan,
            "n": n,
            "formula": "~ " + " + ".join(used_covs + [target]),
        }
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
