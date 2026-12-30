"""Lightweight CI smoke tests for scrna-pseudobulk-integration-audit (<5s)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from stats_utils import (  # noqa: E402
    aggregate_pseudobulk,
    design_rank_and_vif,
    fit_ols_disease,
    map_true_patient_id,
)


def test_map_true_patient_id_collapses_multibiopsy():
    assert map_true_patient_id("Williams", "PD161", "d1") == "Williams_PD161"
    assert map_true_patient_id("Williams", "PD161b", "d2") == "Williams_PD161"
    assert map_true_patient_id("Williams", "PD164c", "d3") == "Williams_PD164"
    assert map_true_patient_id("Caetano", "35", "Caetano_35") == "Caetano_35"


def test_design_rank_detects_confounding_and_full_rank():
    confounded = pd.DataFrame({
        "Study": ["A", "A", "B", "B", "C", "C"],
        "disease": ["normal", "normal", "perio", "perio", "gingiv", "gingiv"],
    })
    r_bad = design_rank_and_vif(confounded, "toy_bad", "~ Study + disease", ["Study", "disease"])
    assert r_bad["full_rank"] is False

    clean = pd.DataFrame({
        "Study": ["A", "A", "A", "B", "B", "B"],
        "disease": ["normal", "normal", "perio", "normal", "perio", "perio"],
    })
    r_ok = design_rank_and_vif(clean, "toy_ok", "~ Study + disease", ["Study", "disease"])
    assert r_ok["full_rank"] is True


def test_aggregate_pseudobulk_exact_integer_sum():
    mat = sp.csr_matrix(np.array([[1, 2, 0], [3, 0, 4], [5, 6, 7]], dtype=np.float32))
    unit_codes = np.array([0, 0, 1])
    pb = aggregate_pseudobulk(mat, unit_codes, 2)
    assert pb.dtype == np.int32
    assert np.array_equal(pb, np.array([[4, 2, 4], [5, 6, 7]], dtype=np.int32))


def test_clr_sum_zero_and_ols_recovery():
    counts = np.array([[10, 20, 30], [5, 15, 40], [12, 18, 35], [4, 16, 45]], dtype=np.float64) + 0.5
    log_c = np.log(counts)
    clr = log_c - log_c.mean(axis=1, keepdims=True)
    assert np.allclose(clr.sum(axis=1), 0.0, atol=1e-10)

    meta = pd.DataFrame({
        "Study": ["W", "W", "C", "C", "W", "C"],
        "disease": ["normal", "periodontitis", "normal", "periodontitis", "normal", "periodontitis"],
    })
    y = np.array([1.0, 4.0, 1.5, 4.5, 1.2, 4.3])
    res = fit_ols_disease(y, meta, ["Study"])
    assert abs(res["beta"] - 3.0) < 0.2
    assert res["p_value"] < 0.01


def test_report_key_metrics_figures_and_hygiene():
    km = json.loads((REPO_ROOT / "results" / "tables" / "key_metrics.json").read_text(encoding="utf-8"))
    assert km["cohort"]["clean_true_patients"] == 26
    assert km["integration_scib"]["X_scvi"]["total"] > km["integration_scib"]["X_pca_unintegrated"]["total"]

    html = (REPO_ROOT / "results" / "report.html").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "background: transparent;" in html
    assert "border: none;" in html

    # Confirm no exact-zero p-value / FDR cells inside HTML tables (FP counts may legitimately be 0.0)
    for m in re.finditer(r"<td>(0(?:\.0+)?)</td>", html):
        ctx = html[max(0, m.start() - 120) : m.end() + 80]
        assert "FDR" not in ctx and "p-val" not in ctx.lower(), f"Raw zero p-value/FDR token: {ctx}"

    # No em-dashes and no internal course/stage/critic labels in public-facing documents
    assert "\u2014" not in html
    assert "\u2014" not in readme
    for forbidden in [
        "Volume 2",
        "Chapter 15",
        "Bioinformatics Portfolio",
        "bio-metadata-forensics",
        "bio-hypothesis-auditor",
        "reviewer2_critic_report",
    ]:
        assert forbidden not in html, f"Internal label leaked in report.html: {forbidden}"
        assert forbidden not in readme, f"Internal label leaked in README.md: {forbidden}"

    for stem in [
        "fig00_stage01_metadata_forensics",
        "fig01_harmony_vs_scvi_benchmark",
        "fig02_pseudoreplication_vs_pseudobulk",
        "fig03_compositional_and_ccc",
        "fig04_hypothesis_audit_summary",
    ]:
        for ext in (".png", ".svg"):
            p = REPO_ROOT / "results" / "figures" / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 1000, f"Missing or empty figure: {p}"
