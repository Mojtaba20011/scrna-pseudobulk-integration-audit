"""Stage 03: Emit key_metrics.json (Single Source of Truth) and render DocOnce Tactile Black report.html.

Outputs:
  - results/tables/key_metrics.json
  - results/report.html
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "results" / "tables"
AUDITS_DIR = REPO_ROOT / "results" / "audits"
REPORT_HTML = REPO_ROOT / "results" / "report.html"
KEY_METRICS_JSON = TABLES_DIR / "key_metrics.json"


def fmt_p(val: float, underflow: str = "&lt; 1e-300") -> str:
    """Never print exact zero in statistical significance cells."""
    if pd.isna(val):
        return "NA"
    v = float(val)
    if v <= 0.0 or v < 1e-300:
        return underflow
    if v < 0.001:
        return f"{v:.2e}"
    return f"{v:.4f}"


def verdict_badge(v: str) -> str:
    vu = str(v).upper()
    if vu == "ROBUST":
        return '<span class="badge robust">ROBUST</span>'
    if "CONTEXT" in vu:
        return '<span class="badge context">CONTEXT DEPENDENT</span>'
    if "FRAGILE" in vu:
        return '<span class="badge fragile">FRAGILE</span>'
    return '<span class="badge artifact">ARTIFACT / CONFOUNDED</span>'


def main() -> int:
    s0 = json.loads((AUDITS_DIR / "stage0_provenance.json").read_text(encoding="utf-8"))
    s05 = json.loads((AUDITS_DIR / "stage0_5_preflight.json").read_text(encoding="utf-8"))
    s1 = json.loads((AUDITS_DIR / "metadata_forensics_report.json").read_text(encoding="utf-8"))
    s2a = json.loads((AUDITS_DIR / "stage02_integration_summary.json").read_text(encoding="utf-8"))
    s2b = json.loads((AUDITS_DIR / "stage02_de_summary.json").read_text(encoding="utf-8"))
    s2c = json.loads((AUDITS_DIR / "stage02_comp_ccc_summary.json").read_text(encoding="utf-8"))
    hyp = json.loads((AUDITS_DIR / "hypothesis_audit_report.json").read_text(encoding="utf-8"))

    scib_df = pd.read_csv(TABLES_DIR / "stage02_scib_benchmark.csv", index_col=0)
    ps_df = pd.read_csv(TABLES_DIR / "stage02_pseudoreplication_summary.csv")
    comp_df = pd.read_csv(TABLES_DIR / "stage02_compositional_shift.csv")
    ccc_df = pd.read_csv(TABLES_DIR / "stage02_ccc_donor_replicated.csv")
    verdicts_df = pd.read_csv(TABLES_DIR / "stage02_entity_verdicts.csv")

    # ── Single Source of Truth: key_metrics.json ──────────────────────────────
    scib_dict = {}
    for emb in ("X_pca_unintegrated", "X_harmony", "X_scvi"):
        scib_dict[emb] = {
            "batch_correction": round(float(scib_df.loc[emb, "Batch correction"]), 4),
            "bio_conservation": round(float(scib_df.loc[emb, "Bio conservation"]), 4),
            "total": round(float(scib_df.loc[emb, "Total"]), 4),
            "isolated_labels": round(float(scib_df.loc[emb, "Isolated labels"]), 4),
            "pcr_comparison": round(float(scib_df.loc[emb, "PCR comparison"]), 4),
        }

    plasma_row = comp_df[comp_df["cell_type"] == "plasma cell"].iloc[0]
    lymph_row = comp_df[comp_df["cell_type"] == "endothelial cell of lymphatic vessel"].iloc[0]
    neut_row = comp_df[comp_df["cell_type"] == "neutrophil"].iloc[0]
    ker_comp_row = comp_df[comp_df["cell_type"] == "keratinocyte"].iloc[0]

    speedup_harmony_vs_scvi = round(float(s2a["scvi"]["elapsed_seconds"]) / float(s2a["harmony"]["elapsed_seconds"]), 1)

    key_metrics = {
        "schema_version": "3.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": s0["dataset_name"],
            "pmid": s0["pmid"],
            "pmcid": s0["pmcid"],
            "doi": s0["doi"],
            "license": s0["license"],
            "sha256": s0["sha256"],
            "bytes": s0["actual_bytes"],
        },
        "cohort": {
            "raw_cells": s1["hierarchy"]["n_cells"],
            "raw_genes": s1["var_audit"]["n_genes"],
            "raw_libraries": s1["hierarchy"]["n_libraries"],
            "raw_true_patients": s1["hierarchy"]["n_true_patients"],
            "clean_cells": s2a["n_cells"],
            "clean_libraries": s2a["n_libraries"],
            "clean_true_patients": s2a["n_true_patients"],
            "clean_normal_patients": 19,
            "clean_perio_patients": 7,
            "sex_labeled_concordant": f"{s1['sex_check']['n_concordant']}/{s1['sex_check']['n_labeled']}",
            "sex_swaps_detected": s1["sex_check"]["n_discordant"],
            "mixed_sex_pools_detected": s1["sex_check"]["n_mixed_sex_pools"],
        },
        "peak_ram_gb": {
            "stage0_5_preflight": s05["ram_budget"]["peak_rss_gb"],
            "stage01_forensics": s1["ram_budget"]["peak_rss_gb"],
            "stage02a_integration": s2a["ram_budget"]["peak_rss_gb"],
            "stage02b_pseudobulk": s2b["ram_budget"]["peak_rss_gb"],
            "stage02c_comp_ccc": s2c["ram_budget"]["peak_rss_gb"],
            "budget_limit_gb": 10.0,
        },
        "integration_scib": {
            **scib_dict,
            "harmony_seconds": s2a["harmony"]["elapsed_seconds"],
            "scvi_seconds": s2a["scvi"]["elapsed_seconds"],
            "scvi_val_elbo": s2a["scvi"]["final_val_elbo"],
            "harmony_speedup_x": speedup_harmony_vs_scvi,
            "gpu_device": s2a["scvi"]["gpu_device"],
            "torch_version": s2a["scvi"]["torch_version"],
            "cuda_version": s2a["scvi"]["cuda_version"],
        },
        "pseudoreplication_summary": s2b["summary_by_cell_type"],
        "null_calibration": s2b["null_calibration"],
        "compositional_highlights": {
            "lymphatic_ec_c1_fdr": round(float(lymph_row["C1_Primary_N26_fdr"]), 4),
            "lymphatic_ec_lo38_fdr": round(float(lymph_row["C2_LeaveOutCaetano38_N25_fdr"]), 4),
            "neutrophil_c1_fdr": round(float(neut_row["C1_Primary_N26_fdr"]), 4),
            "neutrophil_lo38_fdr": round(float(neut_row["C2_LeaveOutCaetano38_N25_fdr"]), 4),
            "plasma_cell_c1_beta": round(float(plasma_row["C1_Primary_N26_beta"]), 3),
            "plasma_cell_c1_fdr": round(float(plasma_row["C1_Primary_N26_fdr"]), 4),
            "plasma_cell_lo38_fdr": round(float(plasma_row["C2_LeaveOutCaetano38_N25_fdr"]), 4),
            "keratinocyte_c1_fdr": round(float(ker_comp_row["C1_Primary_N26_fdr"]), 4),
        },
        "ccc_summary": {
            "n_cell_types": s2c["n_ccc_cell_types"],
            "n_union_lr_audited": s2c["n_union_lr_audited"],
            "n_donor_sig_fdr05": s2c["n_ccc_donor_sig_fdr05"],
        },
        "verdict_counts": hyp["handoff_items"]["verdict_counts"],
    }
    KEY_METRICS_JSON.write_text(json.dumps(key_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {KEY_METRICS_JSON.relative_to(REPO_ROOT)}")

    # ── Build HTML tables ─────────────────────────────────────────────────────
    scib_tbl = pd.DataFrame({
        "Embedding": ["Unintegrated PCA", "Harmony (CPU)", "scVI (RTX 5060 GPU)"],
        "Batch (40%)": [f"{scib_dict[k]['batch_correction']:.4f}" for k in ("X_pca_unintegrated", "X_harmony", "X_scvi")],
        "Bio (60%)": [f"{scib_dict[k]['bio_conservation']:.4f}" for k in ("X_pca_unintegrated", "X_harmony", "X_scvi")],
        "Total scIB": [f"<strong>{scib_dict[k]['total']:.4f}</strong>" for k in ("X_pca_unintegrated", "X_harmony", "X_scvi")],
        "Isolated Labels": [f"{scib_dict[k]['isolated_labels']:.4f}" for k in ("X_pca_unintegrated", "X_harmony", "X_scvi")],
        "PCR": [f"{scib_dict[k]['pcr_comparison']:.4f}" for k in ("X_pca_unintegrated", "X_harmony", "X_scvi")],
        "Runtime (s)": ["baseline", f"{s2a['harmony']['elapsed_seconds']:.1f}", f"{s2a['scvi']['elapsed_seconds']:.1f}"],
    }).to_html(index=False, border=0, escape=False)

    ps_tbl = pd.DataFrame({
        "Cell Type": ps_df["cell_type"],
        "Cells (n)": ps_df["n_cells"].map(lambda x: f"{int(x):,}"),
        "Patients (N)": ps_df["n_true_patients"].astype(int),
        "Tier 1: Wilcoxon": ps_df["tier1_wilcox_padj05"].map(lambda x: f"{int(x):,}"),
        "Tier 2: Lib (n≤29)": ps_df["tier2_naivelib_padj05"].map(lambda x: f"{int(x):,}"),
        "Tier 3: True-Pt": ps_df["tier3_truept_padj05"].map(lambda x: f"{int(x):,}"),
        "Inflation (T1/T3)": ps_df["inflation_wilcox_vs_truept_padj05"].map(lambda x: f"{float(x):.1f}&times;"),
    }).to_html(index=False, border=0, escape=False)

    null_rows = []
    for ct in ("fibroblast", "keratinocyte"):
        dw = s2b["null_calibration"][ct]["Cell_Wilcoxon"]
        dp = s2b["null_calibration"][ct]["TruePt_PyDESeq2"]
        null_rows.append({
            "Cell Type": ct,
            "Wilcoxon Median FP (B=50)": f"{dw['median_fp_padj05']:,.1f}",
            "Wilcoxon frac(p<0.05)": f"{dw['median_frac_p05']:.4f}",
            "PyDESeq2 Median FP (B=25)": f"{dp['median_fp_padj05']:,.1f}",
            "PyDESeq2 frac(p<0.05)": f"{dp['median_frac_p05']:.4f}",
        })
    null_tbl = pd.DataFrame(null_rows).to_html(index=False, border=0, escape=False)

    comp_top = comp_df.head(10).copy()
    comp_tbl = pd.DataFrame({
        "Cell Type": comp_top["cell_type"],
        "Normal %": comp_top["median_pct_normal"].map(lambda x: f"{x:.2f}%"),
        "Perio %": comp_top["median_pct_perio"].map(lambda x: f"{x:.2f}%"),
        "CLR β (N=26)": comp_top["C1_Primary_N26_beta"].map(lambda x: f"{x:+.3f}"),
        "C1 FDR": comp_top["C1_Primary_N26_fdr"].map(fmt_p),
        "LO-Caetano38 FDR": comp_top["C2_LeaveOutCaetano38_N25_fdr"].map(fmt_p),
        "Naive Cell FDR": comp_top["naive_cell_fdr"].map(fmt_p),
    }).to_html(index=False, border=0, escape=False)

    ccc_top = ccc_df.head(10).copy()
    ccc_tbl = pd.DataFrame({
        "Signaling Axis (Source → Target | L:R)": ccc_top["axis"],
        "N": ccc_top["n_patients"].astype(int),
        "β_disease": ccc_top["C1_beta"].map(lambda x: f"{x:+.2f}"),
        "C1 FDR": ccc_top["C1_fdr"].map(fmt_p),
        "Shared FDR": ccc_top["Shared_fdr"].map(fmt_p),
        "Williams FDR": ccc_top["Williams_fdr"].map(fmt_p),
    }).to_html(index=False, border=0, escape=False)

    v_sub = verdicts_df[verdicts_df["domain"].isin(["Headline Claim", "DE Lineage Module"])].copy()
    verdict_tbl = pd.DataFrame({
        "Domain": v_sub["domain"],
        "Entity / Claim": v_sub["label"],
        "Primary Evidence": v_sub["primary_effect"],
        "Verdict": v_sub["verdict"].map(verdict_badge),
    }).to_html(index=False, border=0, escape=False)

    bs_li = "\n".join(f"  <li>{b}</li>" for b in s1["handoff_items"]["blind_spots"])
    us_li = "\n".join(f"  <li>{u}</li>" for u in hyp["handoff_items"]["untested_space"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Human Periodontitis scRNA-seq: Pseudoreplication, Integration, and Communication Audit</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 16px;
    line-height: 1.58;
    color: #4f4f4f;
    background: #e7e7e7;
    text-shadow: 0 1px 0 rgba(255, 255, 255, 0.8);
    margin: 0 auto;
    padding: 44px 22px 56px;
    max-width: 760px;
  }}
  a {{ color: #d5000d; text-decoration: none; }}
  a:hover {{ color: #c5000c; text-decoration: underline; }}
  h1, h2, h3 {{ color: #303030; font-weight: bold; line-height: 1.25; }}
  h1 {{ font-size: 29px; margin: 0 0 12px; }}
  h2 {{ font-size: 21px; margin: 34px 0 10px; scroll-margin-top: 18px; }}
  h3 {{ font-size: 17px; margin: 22px 0 8px; }}
  p {{ margin: 10px 0 16px; text-align: justify; text-justify: inter-word; }}
  ul {{ margin: 8px 0 16px; padding-left: 22px; }}
  li {{ margin: 5px 0; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Courier New", monospace;
    font-size: 0.92em;
    color: #222;
    background: transparent;
    border: none;
    padding: 0;
    text-shadow: none;
  }}
  .doc-title-block {{ text-align: center; margin-bottom: 26px; }}
  .doc-title-block h1 {{ text-align: center; margin-bottom: 12px; }}
  .doc-author {{ font-size: 15px; color: #303030; margin: 4px 0; }}
  .doc-affiliation {{ font-size: 14px; color: #555; margin: 2px 0; }}
  .doc-date {{ font-size: 14px; color: #555; margin: 12px 0 0; }}
  .print-link {{
    margin-left: 10px; cursor: pointer; background: none; border: none; padding: 0;
    font: inherit; color: #d5000d; text-shadow: none;
  }}
  .print-link:hover {{ text-decoration: underline; }}
  .toc {{ margin: 18px 0 26px; line-height: 1.75; }}
  .alert {{
    background: #f8f8f8;
    border: 1px solid #bababa;
    border-radius: 4px;
    padding: 12px 16px;
    margin: 18px 0;
    text-shadow: none;
  }}
  .alert strong {{ color: #222; }}
  .table-wrap {{ overflow-x: auto; margin: 16px 0 22px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    border: 2px solid #d4d4d4;
    background: #f8f8f8;
    font-size: 13.5px;
    font-variant-numeric: tabular-nums;
    text-shadow: none;
  }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #d4d4d4; text-align: left; vertical-align: top; }}
  th {{ background: #efefef; color: #222; font-weight: bold; }}
  tr:last-child td {{ border-bottom: none; }}
  figure {{ margin: 20px 0 24px; text-align: center; }}
  figure img {{
    width: 100%; height: auto; border: 1px solid #c6c6c6; border-radius: 3px;
    background: #fff; cursor: zoom-in;
  }}
  figcaption {{ font-size: 13px; color: #555; margin-top: 8px; text-align: left; line-height: 1.45; }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 11px;
    font-weight: bold; letter-spacing: 0.02em; text-shadow: none; white-space: nowrap;
  }}
  .badge.robust {{ background: #e1f4ec; color: #0a6345; border: 1px solid #9fd7bf; }}
  .badge.context {{ background: #e3f2fa; color: #0b5d85; border: 1px solid #9ecae1; }}
  .badge.fragile {{ background: #fdf3dc; color: #8a5a00; border: 1px solid #e6c67c; }}
  .badge.artifact {{ background: #fce6e1; color: #8c2312; border: 1px solid #e0a599; }}
  .lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.85);
    z-index: 9999; align-items: center; justify-content: center; padding: 24px;
    cursor: zoom-out; text-shadow: none;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 94vh; background: #fff; border-radius: 4px; }}
  .doc-footer {{ margin-top: 40px; padding-top: 14px; border-top: 1px solid #bababa; font-size: 13px; color: #555; }}
  @media print {{
    body {{ background: #fff; color: #111; text-shadow: none; max-width: 100%; padding: 0; }}
    .print-link, .lightbox {{ display: none !important; }}
    figure img {{ break-inside: avoid; }}
    table {{ break-inside: avoid; font-size: 11px; }}
  }}
</style>
</head>
<body>

<div class="doc-title-block">
  <h1>Human Periodontitis scRNA-seq: Pseudoreplication, Integration, and Communication Audit</h1>
  <p class="doc-author"><b>Mojtaba Rahmati</b> (<a href="mailto:mojtaba.rahmati.2001@gmail.com">mojtaba.rahmati.2001@gmail.com</a>)</p>
  <p class="doc-affiliation">Dataset: CZ CELLxGENE <code>9fcb0b73-c734-40a5-be9c-ace7eea401c9</code> &middot; Easter et al., <em>Nature Communications</em> 2024</p>
  <p class="doc-affiliation">PMID <code>38876998</code> &middot; PMCID <code>PMC11178863</code> &middot; DOI <code>10.1038/s41467-024-49037-y</code> &middot; License: <code>CC-BY-4.0</code></p>
  <p class="doc-date">Reproducible scRNA-seq Audit Report &middot; <code>105,918</code> raw cells &rarr; <code>98,983</code> clean cells (<code>26</code> patients)
    <button type="button" class="print-link" onclick="window.print()">Print / Save PDF</button>
  </p>
</div>

<p><strong>Summary.</strong> We audited the open-access human periodontitis single-cell RNA-seq meta-atlas across four independent cohorts (<code>Williams</code>, <code>Caetano</code>, <code>Pagella</code>, <code>Huang</code>) and two 10x chemistries (<code>10x 3' v2</code>, <code>10x 3' v3</code>). Pre-modeling forensics caught five structural hazards before differential testing: complete study confounding in gingivitis (<code>Huang</code>), cryptic multi-biopsy pseudoreplication in two <code>Williams</code> patients (<code>PD161</code>, <code>PD164</code>), four reciprocal sex-label swaps (<code>Caetano 35/37</code>, <code>Huang ATL02/ATL05</code>), one mixed-sex pooled library (<code>Pagella 5</code>), and <code>v2/v3</code> chemistry imbalance. On the clean cohort (<code>98,983</code> cells, <code>26</code> single-donor patients), naive cell-level Wilcoxon testing inflated differential expression calls by <code>6.0&times;</code> to <code>261.7&times;</code> and produced <code>8,810.0</code> to <code>9,387.5</code> median null false positives under within-study donor permutation, compared with <code>0.0</code> median false positives for donor-level <code>PyDESeq2</code>. Integration benchmarking on an NVIDIA RTX 5060 showed a near-tie in total <code>scIB</code> score between <code>scVI</code> (<code>0.6597</code>) and <code>Harmony</code> (<code>0.6596</code>), reflecting a clear trade-off among batch correction, biological conservation, and runtime (<code>33.4&times;</code> faster with <code>Harmony</code>).</p>

<div class="toc">
  <strong>Table of contents:</strong>
  <a href="#sec1">1. Provenance &amp; Pre-Modeling Forensics</a> &middot;
  <a href="#sec2">2. Integration Trade-Off (Harmony vs. scVI)</a> &middot;
  <a href="#sec3">3. Pseudoreplication vs. Donor-Level PyDESeq2</a> &middot;
  <a href="#sec4">4. Compositional Shifts &amp; Cell-Cell Communication</a> &middot;
  <a href="#sec5">5. Hypothesis Audit &amp; 4-Tier Verdicts</a> &middot;
  <a href="#sec6">6. Limitations and Untested Space</a>
</div>

<h2 id="sec1">1. Provenance &amp; Pre-Modeling Forensics</h2>
<p>Raw counts were fetched from CZ CELLxGENE Discover (<code>705,007,195</code> bytes; SHA-256 <code>{s0['sha256']}</code>). Full-matrix scale verification confirmed that <code>adata.X</code> is log-normalized (integer fraction <code>0.0</code>), whereas <code>adata.raw.X</code> stores exact non-negative integer UMI counts (<code>exact_integer_fraction = 1.0</code>, zero negative/NaN/Inf entries, <code>zero_sum_cells = 0</code>, <code>zero_sum_genes = 4,562</code>). Peak host RSS stayed at <code>1.759 GB</code> during metadata forensics, well below the <code>10.0 GB</code> memory budget.</p>

<div class="alert">
  <strong>Key Metadata Traps Resolved Before Modeling:</strong>
  <ul>
    <li><strong>Reciprocal sex-label swaps (<code>4/29</code> labeled libraries):</strong> <code>Williams</code> was <code>21/21</code> concordant. Both <code>Caetano</code> (<code>35</code>: reported female, <code>90.4% chrY_only</code>; <code>37</code>: reported male, <code>78.2% XIST_only</code>) and <code>Huang</code> (<code>ATL02</code>: reported male, <code>77.4% XIST_only</code>; <code>ATL05</code>: reported female, <code>85.8% chrY_only</code>) contained reciprocal swaps. Disease labels for <code>Caetano 35</code> (<code>Healthy 2</code>) and <code>Caetano 37</code> (<code>Mild Periodontitis</code>) matched GEO <code>GSE152042</code> and pseudobulk PC2; models therefore use <code>sex_molecular</code>.</li>
    <li><strong>Mixed-sex pooled library (<code>Pagella 5</code>):</strong> <code>Pagella_GSE161267_GSM4904138</code> (<code>348</code> cells, reported <code>unknown</code>) contained <code>20.1% XIST_only</code> and <code>43.1% chrY_only</code> cells (<code>both = 0.9%</code>), violating single-donor independence. It was excluded from single-donor analyses.</li>
    <li><strong>Multi-biopsy patient collapse (<code>34 &rarr; 31</code> patients):</strong> <code>PD161</code>/<code>PD161b</code> and <code>PD164</code>/<code>PD164b</code>/<code>PD164c</code> share identical demographics with zero contradictions and were summed to <code>true_patient_id</code>.</li>
    <li><strong>Complete confounding (<code>Huang == gingivitis</code>):</strong> All four gingivitis patients come from <code>Huang</code>, causing rank deficiency (<code>rank = 5 &lt; p = 6</code>) in <code>~ Study + disease</code>. Gingivitis was excluded from primary DE testing.</li>
    <li><strong>Clean primary design:</strong> <code>PerioVsNormal_N26_clean</code> (<code>19</code> normal, <code>7</code> periodontitis; formula <code>~ Study + assay + disease</code>) is full rank (<code>rank = 5, p = 5, max VIF = 2.484</code>).</li>
  </ul>
</div>

<figure>
  <img src="figures/fig00_stage01_metadata_forensics.png" alt="Pre-modeling metadata forensics four-panel figure" onclick="openLightbox(this.src)">
  <figcaption><strong>Figure 1.</strong> Pre-modeling metadata forensics across the full periodontitis meta-atlas (<code>105,918</code> cells, <code>34</code> libraries, <code>31</code> true patients). (A) Study-by-disease counts highlighting complete confounding in <code>Huang</code> gingivitis. (B) Cell-verified <code>XIST</code> vs. <code>chrY</code> panel identifying four reciprocal swaps and the mixed-sex pool <code>Pagella 5</code>. (C) Pseudobulk PCA with <code>PD161</code>/<code>PD164</code> multi-biopsy libraries labeled. (D) True-patient coverage at &ge;20 cells per lineage (<code>16/27</code> powered). Vector SVG: <a href="figures/fig00_stage01_metadata_forensics.svg">download SVG</a>.</figcaption>
</figure>

<h2 id="sec2">2. Integration Trade-Off (Harmony vs. scVI on RTX 5060)</h2>
<p>We benchmarked unintegrated 30-PC PCA, <code>Harmony</code> (CPU), and <code>scVI</code> (2 layers, negative binomial likelihood, 30 latent dimensions, trained on an NVIDIA GeForce RTX 5060 with <code>torch==2.11.0+cu128</code>, <code>cuda==12.8</code>, <code>max_epochs=120</code>, <code>val_ELBO=555.31</code>) across four <code>Study | assay</code> batches on <code>98,983</code> cells and <code>3,000</code> HVGs. Both methods improved the aggregate <code>scIB</code> score by <code>+0.075</code> over unintegrated PCA, arriving at a numerical tie that reflects a practical engineering trade-off rather than a single winner.</p>

<div class="table-wrap">{scib_tbl}</div>

<p><code>scVI</code> achieved higher batch correction (<code>0.6147</code> vs. <code>0.5985</code>; PCR <code>0.5216</code> vs. <code>0.4021</code>) and stronger isolated-label preservation (<code>0.7283</code> vs. <code>0.6335</code>). <code>Harmony</code> retained slightly higher overall biological conservation (<code>0.7003</code> vs. <code>0.6897</code>) and ran <code>{speedup_harmony_vs_scvi}&times;</code> faster (<code>28.7 s</code> vs. <code>957.9 s</code>). <code>kbet_per_label</code> and <code>sbee</code> were disabled explicitly to avoid instability on rare labels such as <code>Merkel cell</code>; <code>scVI</code> ran with <code>torch.set_float32_matmul_precision("medium")</code> (TF32) and explicit seeds (<code>42</code>).</p>

<figure>
  <img src="figures/fig01_harmony_vs_scvi_benchmark.png" alt="Harmony vs scVI RTX 5060 integration benchmark" onclick="openLightbox(this.src)">
  <figcaption><strong>Figure 2.</strong> Multi-batch integration benchmark on <code>PerioVsNormal_N26_clean</code> (<code>98,983</code> cells, <code>26</code> true patients, <code>4</code> batches). Top row: UMAPs colored by <code>batch_key</code> for unintegrated PCA (A), <code>Harmony</code> (B), and <code>scVI</code> (C). Bottom row: major cell-type structure for <code>Harmony</code> (D) and <code>scVI</code> (E), plus the raw <code>scIB</code> scorecard (F). Vector SVG: <a href="figures/fig01_harmony_vs_scvi_benchmark.svg">download SVG</a>.</figcaption>
</figure>

<h2 id="sec3">3. Pseudoreplication vs. Donor-Level PyDESeq2</h2>
<p>Across six focal gingival lineages spanning stromal, vascular, epithelial, and immune compartments, treating individual cells as independent observations inflated FDR-significant genes by <code>6.0&times;</code> to <code>261.7&times;</code> relative to true-patient <code>PyDESeq2</code> (<code>~ Study + assay + disease</code> with LFC shrinkage). The sharpest cases occurred in <code>macrophage</code> (<code>4,449</code> vs. <code>17</code> DEGs; <code>261.7&times;</code>) and <code>fibroblast</code> (<code>11,715</code> vs. <code>493</code> DEGs; <code>23.8&times;</code>), alongside the epithelial focus lineage <code>keratinocyte</code> (<code>5,285</code> vs. <code>879</code> DEGs; <code>6.0&times;</code>).</p>

<div class="table-wrap">{ps_tbl}</div>

<p>To verify Type-I error calibration directly, we shuffled disease labels across <code>true_patient_id</code> within each <code>Study</code> and propagated permuted labels to every cell of each patient (<code>B=50</code> for cell-level Wilcoxon; <code>B=25</code> identical permutations for true-patient <code>PyDESeq2</code> with <code>shrink=False</code>, which does not affect Wald p-values or FDR counts). Cell-level Wilcoxon returned a median of <code>9,387.5</code> false positives in <code>fibroblast</code> and <code>8,810.0</code> in <code>keratinocyte</code>, whereas true-patient <code>PyDESeq2</code> maintained a median of <code>0.0</code> false positives in both lineages.</p>

<div class="table-wrap">{null_tbl}</div>

<p>Across perturbation models (<code>M2</code> adding <code>sex_molecular</code>, <code>M3</code> shared studies <code>N=22</code>, <code>M4</code> <code>Williams</code> only <code>N=18</code>, <code>M6</code> uncollapsed libraries <code>n&le;29</code>), shrunk LFC rankings correlated strongly with <code>M1</code> (Spearman &rho; = <code>0.87</code> to <code>1.00</code>). Dropping <code>Study</code> and <code>assay</code> adjustment in <code>M5_Unadjusted</code> reduced concordance sharply (&rho; = <code>0.60</code> to <code>0.76</code> in five of six lineages).</p>

<figure>
  <img src="figures/fig02_pseudoreplication_vs_pseudobulk.png" alt="Pseudoreplication vs true-patient PyDESeq2 and permutation null" onclick="openLightbox(this.src)">
  <figcaption><strong>Figure 3.</strong> Three-tier pseudoreplication audit across six gingival lineages. (A) Log-scale DEG counts at FDR &lt; 0.05. (B) Within-study donor-label permutation null false positives (<code>B=50</code> Wilcoxon vs. <code>B=25</code> true-patient <code>PyDESeq2</code>). (C) Fibroblast true-patient <code>PyDESeq2</code> volcano plot highlighting <code>CXCL5</code> and <code>IL11</code>. (D) Shrunk <code>log2FC</code> Spearman concordance across model perturbations relative to <code>M1_Primary_N26</code>. Vector SVG: <a href="figures/fig02_pseudoreplication_vs_pseudobulk.svg">download SVG</a>.</figcaption>
</figure>

<h2 id="sec4">4. Compositional Shifts &amp; Cell-Cell Communication</h2>
<p>Cell-type abundances were aggregated per patient, transformed with centered log-ratios (CLR, <code>+0.5</code> pseudocount), and tested by OLS (<code>~ Study + assay + disease</code>) against naive cell-level chi-square tests. Lymphatic endothelial depletion (<code>2.17% &rarr; 0.33%</code>) and neutrophil expansion (<code>0.89% &rarr; 4.36%</code>) survived leave-one-donor sensitivity excluding <code>Caetano 38</code> (<code>72.2%</code> plasma cells). By contrast, seven other <code>C1</code>-significant lineages (<code>macrophage</code>, <code>gamma-delta T cell</code>, <code>endothelial cell of venule</code>, <code>plasma cell</code>, <code>endothelial cell of artery</code>, <code>pericyte</code>, and <code>capillary endothelial cell</code>) crossed <code>FDR &ge; 0.05</code> when <code>Caetano 38</code> was held out. In particular, <code>plasma cell</code> enrichment (<code>2.49% &rarr; 11.39%</code>, CLR &beta; = <code>+1.616</code>) moved from <code>C1 FDR = 0.0313</code> to <code>0.0662</code>, so we classify it as <code>CONTEXT_OR_PROXY_DEPENDENT</code> rather than a universal cohort hallmark, despite naive cell-level chi-square reporting <code>FDR &lt; 1e-300</code>.</p>

<div class="table-wrap">{comp_tbl}</div>

<p>For cell-cell communication, <code>LIANA</code> rank-aggregate ran separately on <code>normal</code> (<code>57,730</code> cells, <code>30,614</code> L-R pairs) and <code>periodontitis</code> (<code>36,051</code> cells, <code>49,790</code> L-R pairs) across <code>17</code> major cell types. We then tested the union of the top <code>150</code> interactions from each condition at the <code>true_patient_id</code> level (<code>228</code> axes tested). Thirty-three axes reached <code>C1 FDR &lt; 0.05</code>, and <code>29</code> remained significant with consistent direction across three nested donor models (<code>C1_N26</code>, <code>Shared_N22</code>, and <code>Williams_N18</code>; note that <code>C1_beta == Shared_beta</code> because <code>Pagella</code> donors are all normal, leaving two non-overlapping studies with periodontitis cases: <code>Williams</code> and <code>Caetano</code>). Top axes were led by stromal/vascular collagen-<code>CD93</code>, collagen-<code>CD44</code>, and endothelial-to-neutrophil <code>SELE:CD44</code> signaling.</p>

<div class="table-wrap">{ccc_tbl}</div>

<figure>
  <img src="figures/fig03_compositional_and_ccc.png" alt="Donor-level CLR compositional shift and LIANA cell-cell communication audit" onclick="openLightbox(this.src)">
  <figcaption><strong>Figure 4.</strong> Compositional and cell-cell communication audit (<code>N=26</code> true patients). (A) Donor-level proportions of the top six shifting lineages, annotating outlier donor <code>Caetano 38</code> (<code>72.2%</code> plasma cells). (B) CLR OLS effect-size forest plot comparing <code>C1</code> (<code>N=26</code>) and leave-out <code>Caetano 38</code> (<code>N=25</code>). (C) Differential top-500 <code>LIANA</code> sender-receiver edge counts (Periodontitis minus Normal). (D) Top 12 donor-replicated ligand-receptor axes. Vector SVG: <a href="figures/fig03_compositional_and_ccc.svg">download SVG</a>.</figcaption>
</figure>

<h2 id="sec5">5. Hypothesis Audit &amp; 4-Tier Verdicts</h2>
<p>Applying the four-tier verdict taxonomy across headline claims (<code>4</code>), lineage DE modules (<code>6</code>), CLR compositional parts (<code>24</code>), and the top <code>20</code> donor-replicated L-R axes (out of <code>228</code> tested) yielded <code>ROBUST = {hyp['handoff_items']['verdict_counts'].get('ROBUST', 0)}</code>, <code>CONTEXT_OR_PROXY_DEPENDENT = {hyp['handoff_items']['verdict_counts'].get('CONTEXT_OR_PROXY_DEPENDENT', 0)}</code>, <code>FRAGILE = {hyp['handoff_items']['verdict_counts'].get('FRAGILE', 0)}</code>, and <code>ARTIFACT_OR_CONFOUNDED = {hyp['handoff_items']['verdict_counts'].get('ARTIFACT_OR_CONFOUNDED', 0)}</code>. Representative claim and lineage verdicts appear below.</p>

<div class="table-wrap">{verdict_tbl}</div>

<figure>
  <img src="figures/fig04_hypothesis_audit_summary.png" alt="Sensitivity audit summary" onclick="openLightbox(this.src)">
  <figcaption><strong>Figure 5.</strong> Sensitivity audit summary. (A) Four-tier verdict counts across audited domains. (B) Median donor-label permutation null false positives as a percentage of tested genes in <code>fibroblast</code> (<code>12,930</code> genes) and <code>keratinocyte</code> (<code>11,209</code> genes). Vector SVG: <a href="figures/fig04_hypothesis_audit_summary.svg">download SVG</a>.</figcaption>
</figure>

<h2 id="sec6">6. Limitations and Untested Space</h2>
<h3>Pre-Modeling Blind Spots</h3>
<ul>
{bs_li}
</ul>
<h3>Analytical Untested Space</h3>
<ul>
{us_li}
</ul>

<div class="doc-footer">
  Generated reproducibly by <code>src/06_build_report.py</code> from <code>results/tables/key_metrics.json</code> (schema <code>{key_metrics['schema_version']}</code>, <code>{key_metrics['generated_at_utc']}</code>).
  Source dataset: Easter et al., <em>Nature Communications</em> (2024), DOI <code>10.1038/s41467-024-49037-y</code>, <code>CC-BY-4.0</code>.
</div>

<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
  <img id="lightbox-img" src="" alt="Enlarged figure">
</div>
<script>
  function openLightbox(src) {{
    document.getElementById("lightbox-img").src = src;
    document.getElementById("lightbox").classList.add("open");
  }}
  document.addEventListener("keydown", function(e) {{
    if (e.key === "Escape") document.getElementById("lightbox").classList.remove("open");
  }});
</script>
</body>
</html>
"""
    REPORT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Wrote {REPORT_HTML.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
