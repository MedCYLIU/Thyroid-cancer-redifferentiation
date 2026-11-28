"""Reconstruct analysis scores and calculate post hoc diagnostics for S6–S11.

Run from any directory. Inputs are read from ../analysis; tables and
integrity checks are written beside this script. Plotting is handled by
../plot_figures.py.
"""

from pathlib import Path
import json
import hashlib
import itertools

HERE = Path(__file__).resolve().parent
BASE = HERE.parent

import numpy as np
import pandas as pd
from scipy import stats, linalg

A = BASE / "analysis"
T = HERE / "tables"
T.mkdir(exist_ok=True)
SEED = 20261124
RNG = np.random.default_rng(SEED)
MOD = json.loads((A / "modules.json").read_text())
EP = ["TSHR", "MHC_II", "CIITA", "MHC_I"]
COHORTS = ["GSE33630", "GSE65144", "GSE76039", "GSE193581"]
source_hashes = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in A.iterdir()
    if p.is_file()
}
audit = []


def check(name, ok, detail=None):
    audit.append({"check": name, "pass": bool(ok), "detail": detail})


def compare(name, actual, expected, tol=1e-10):
    x = np.asarray(actual, dtype=float)
    y = np.asarray(expected, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    err = float(np.max(np.abs(x[finite] - y[finite]))) if np.any(finite) else 0.0
    check(
        name,
        x.shape == y.shape
        and np.array_equal(np.isnan(x), np.isnan(y))
        and np.allclose(x, y, atol=tol, rtol=0, equal_nan=True),
        {"n_values": int(x.size), "max_absolute_error": err},
    )


def rho(x, y):
    """Spearman correlation for finite pairs, requiring nonconstant data."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]
    return (
        float(stats.spearmanr(x, y).statistic)
        if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
        else np.nan
    )


def partial(x, y, hist, proxy, mode):
    """Correlate rank residuals after fitting the selected covariates."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    columns = [np.ones(len(x))]
    if mode in ("Histology only", "Combined"):
        d = pd.get_dummies(pd.Series(hist), drop_first=True, dtype=float).to_numpy()
        if d.shape[1]:
            columns.extend(d.T)
    if mode in ("Immune proxy only", "Combined"):
        columns.append(stats.rankdata(proxy))
    design = np.column_stack(columns)
    rank = np.linalg.matrix_rank(design)
    if len(x) <= rank + 2:
        return np.nan
    q = linalg.orth(design)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - q @ (q.T @ rx)
    ry = ry - q @ (q.T @ ry)
    return (
        float(np.corrcoef(rx, ry)[0, 1])
        if min(np.std(rx), np.std(ry)) > 1e-10
        else np.nan
    )


def save_table(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(T / f"{name}.csv", index=False, na_rep="NA")
    return df


# Independent reconstruction; no original analysis functions are imported.
B = pd.read_csv(A / "bulk_sample_scores.csv")
BR = pd.read_csv(A / "bulk_correlations.csv")
AR = pd.read_csv(A / "bulk_adjusted_sensitivity.csv")
SC = pd.read_csv(A / "single_cell_pseudobulk_scores.csv")
SR = pd.read_csv(A / "single_cell_correlations.csv")
COUNTS = pd.read_csv(A / "GSE193581_pseudobulk_counts.csv")
PAIR = pd.read_csv(A / "paired_compartment_values.csv")
GENES = {}
SCORES = {}
META = {}
for cohort in COHORTS[:3]:
    raw = pd.read_csv(A / f"{cohort}_expression.csv", index_col="sample")
    meta = pd.read_csv(A / f"{cohort}_metadata.csv", index_col="sample")
    z = raw.apply(lambda x: stats.zscore(x, ddof=1))
    score = meta.copy()
    for m, gs in MOD.items():
        score[m] = z[gs].mean(axis=1)
    score["TSHR"] = raw.TSHR
    score["CIITA"] = raw.CIITA
    reported = B[B.cohort == cohort].set_index("sample")
    compare(
        cohort + "/all_sample_module_scores",
        score[list(MOD) + ["TSHR", "CIITA"]],
        reported.loc[score.index, list(MOD) + ["TSHR", "CIITA"]],
    )
    tumor = score.histology != "Normal"
    GENES[cohort] = z.loc[tumor].copy()
    SCORES[cohort] = score.loc[tumor].copy()
    META[cohort] = meta.loc[tumor].copy()
    for _, r in BR[BR.cohort == cohort].iterrows():
        s = (
            score[tumor]
            if r["subset"] == "All tumors"
            else score[score.histology == r["subset"]]
        )
        compare(
            f'{cohort}/{r["subset"]}/{r.endpoint}/rho',
            rho(s.Thyroid_function, s[r.endpoint]),
            r.rho,
        )
        vv = [rho(s.Thyroid_function.drop(i), s[r.endpoint].drop(i)) for i in s.index]
        compare(
            f'{cohort}/{r["subset"]}/{r.endpoint}/LOO',
            [np.nanmin(vv), np.nanmax(vv)],
            [r.loo_low, r.loo_high],
        )
    for _, r in AR[AR.cohort == cohort].iterrows():
        s = (
            score[tumor]
            if r["subset"] == "All tumors"
            else score[score.histology == r["subset"]]
        )
        compare(
            f'{cohort}/{r["subset"]}/{r.endpoint}/partial',
            partial(
                s.Thyroid_function,
                s[r.endpoint],
                s.histology,
                s.Immune_proxy,
                "Combined",
            ),
            r.partial_rho,
        )

gene_cols = [
    g for g in COUNTS if g not in ["sample", "celltype", "n_cells", "library_UMI"]
]
L = np.log2(COUNTS[gene_cols].div(COUNTS.library_UMI, axis=0) * 1e6 + 1)
reconstructed = COUNTS[["sample", "celltype", "n_cells", "library_UMI"]].copy()
for m, gs in MOD.items():
    reconstructed[m] = L[gs].mean(axis=1)
for g in ["TSHR", "CIITA"]:
    reconstructed[g] = L[g]
compare(
    "single_cell/all_module_scores",
    reconstructed[list(MOD) + ["TSHR", "CIITA"]],
    SC[list(MOD) + ["TSHR", "CIITA"]],
)
eligible = (
    (COUNTS.celltype == "Malignant cell")
    & (COUNTS.n_cells >= 30)
    & ~COUNTS["sample"].isin(["PTC03", "ATC08"])
)
primary = reconstructed.loc[eligible].copy().set_index("sample")
primary["histology"] = primary.index.str.extract("^(PTC|ATC)", expand=False)
check(
    "single_cell/eligible_unique_donors",
    len(primary) == 11 and primary.index.is_unique,
    primary.index.tolist(),
)
GENES["GSE193581"] = L.loc[eligible].set_axis(primary.index)
SCORES["GSE193581"] = primary
META["GSE193581"] = primary[["histology"]]
for _, r in SR.iterrows():
    s = (
        primary
        if r["subset"] == "All untreated"
        else primary[primary.histology == r["subset"]]
    )
    compare(
        f'SC/{r["subset"]}/{r.endpoint}/rho',
        rho(s.Thyroid_function, s[r.endpoint]),
        r.rho,
    )
    v = [rho(s.Thyroid_function.drop(i), s[r.endpoint].drop(i)) for i in s.index]
    compare(
        f'SC/{r["subset"]}/{r.endpoint}/LOO',
        [np.nanmin(v), np.nanmax(v)],
        [r.loo_low, r.loo_high],
    )
    if len(s) < 8:
        check(
            f'SC/{r["subset"]}/{r.endpoint}/small_group_no_inference',
            pd.isna(r.p) and pd.isna(r.q) and pd.isna(r.ci_low) and pd.isna(r.ci_high),
        )
for file in [
    "bulk_correlations.csv",
    "single_cell_correlations.csv",
    "paired_compartment_results.csv",
]:
    d = pd.read_csv(A / file)
    for family, g in d.groupby("family"):
        x = g[g.p.notna()]
        if len(x):
            compare(
                file + "/" + family + "/BH",
                stats.false_discovery_control(x.p.to_numpy()),
                x.q.to_numpy(),
            )

# Reconcile all selected-cell exports to their pseudobulk rows and QC totals.
qc = {r["sample"]: r for r in json.loads((A / "GSE193581_qc.json").read_text())}
raw_cell_total = 0
for f in sorted(A.glob("*_selected_cell_counts.csv.gz")):
    donor = f.name.split("_selected")[0]
    cells = pd.read_csv(f)
    raw_cell_total += len(cells)
    check(donor + "/released_cell_count", len(cells) == qc[donor]["annotated_cells"])
    for ct, g in cells.groupby("celltype"):
        row = COUNTS[(COUNTS["sample"] == donor) & (COUNTS.celltype == ct)]
        check(donor + "/" + ct + "/one_pseudobulk_row", len(row) == 1)
        if len(row):
            compare(
                donor + "/" + ct + "/all_exported_gene_sums",
                g[gene_cols].sum().to_numpy(),
                row.iloc[0][gene_cols].to_numpy(),
            )
            compare(
                donor + "/" + ct + "/library_sum",
                g.library_UMI.sum(),
                row.iloc[0].library_UMI,
            )
            compare(donor + "/" + ct + "/cell_count", len(g), row.iloc[0].n_cells)
check("all_annotated_cells", raw_cell_total == 71831, raw_cell_total)

# S6: member versus remainder, never member versus an inclusive module.
rows = []
for cohort in COHORTS:
    ge = GENES[cohort]
    for module in ["Thyroid_function", "MHC_II"]:
        for gene in MOD[module]:
            remainder = [g for g in MOD[module] if g != gene]
            rows.append(
                {
                    "cohort": cohort,
                    "module": module,
                    "gene": gene,
                    "n_donors": len(ge),
                    "rho_member_vs_remainder": rho(
                        ge[gene], ge[remainder].mean(axis=1)
                    ),
                }
            )
S6 = save_table("S6_module_coherence", rows)
# S7: deletion of module members; all genes, endpoints and cohorts retained.
rows = []
for cohort in COHORTS:
    ge = GENES[cohort]
    sc = SCORES[cohort]
    for gene in MOD["Thyroid_function"]:
        x = ge[[g for g in MOD["Thyroid_function"] if g != gene]].mean(axis=1)
        for ep in EP:
            full = rho(sc.Thyroid_function, sc[ep])
            new = rho(x, sc[ep])
            rows.append(
                {
                    "cohort": cohort,
                    "omitted_gene": gene,
                    "endpoint": ep,
                    "n_donors": len(sc),
                    "full_rho": full,
                    "omitted_gene_rho": new,
                    "delta_rho": new - full,
                }
            )
S7 = save_table("S7_leave_one_gene_out", rows)
# S8: patient influence; scores remain fixed at their original normalization.
rows = []
for cohort in COHORTS:
    s = SCORES[cohort]
    for ep in EP:
        full = rho(s.Thyroid_function, s[ep])
        for donor in s.index:
            keep = s.index != donor
            estimate = rho(s.loc[keep, "Thyroid_function"], s.loc[keep, ep])
            rows.append(
                {
                    "cohort": cohort,
                    "omitted_donor": donor,
                    "histology": s.loc[donor, "histology"],
                    "endpoint": ep,
                    "full_n": len(s),
                    "full_rho": full,
                    "loo_rho": estimate,
                    "delta_rho": estimate - full,
                }
            )
S8 = save_table("S8_leave_one_donor_out", rows)
# The archived S8 plot consumed 436 uniform draws before bootstrapping.
# Retain that stream advancement to reproduce the published S9 intervals.
legacy_jitter_draws = len(S8[S8.cohort != "GSE193581"])
RNG.uniform(-0.17, 0.17, legacy_jitter_draws)

# S9: rank correlations with separate and combined covariate adjustment.
rows = []
modes = ["Unadjusted", "Histology only", "Immune proxy only", "Combined"]
NBOOT = 2000
for cohort in COHORTS[:3]:
    s = SCORES[cohort]
    n = len(s)
    hist = s.histology.to_numpy()
    proxy = s.Immune_proxy.to_numpy()
    x = s.Thyroid_function.to_numpy()
    # Identical donor resamples across all endpoints/models within each cohort.
    draws = RNG.integers(0, n, (NBOOT, n))
    for ep in EP:
        y = s[ep].to_numpy()
        for mode in modes:
            estimate = (
                rho(x, y) if mode == "Unadjusted" else partial(x, y, hist, proxy, mode)
            )
            vals = []
            for ix in draws:
                v = (
                    rho(x[ix], y[ix])
                    if mode == "Unadjusted"
                    else partial(x[ix], y[ix], hist[ix], proxy[ix], mode)
                )
                if np.isfinite(v):
                    vals.append(v)
            ci = (
                np.quantile(vals, [0.025, 0.975])
                if len(vals) > NBOOT * 0.8
                else [np.nan, np.nan]
            )
            rows.append(
                {
                    "cohort": cohort,
                    "endpoint": ep,
                    "adjustment": mode,
                    "n_donors": n,
                    "estimate": estimate,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "finite_bootstraps": len(vals),
                    "bootstrap_draws": NBOOT,
                    "seed": SEED,
                }
            )
S9 = save_table("S9_adjustment_components", rows)
# S10: same donors, same genes, explicit paired differences.
rows = []
for _, r in PAIR.iterrows():
    a = COUNTS.index[
        (COUNTS["sample"] == r["sample"]) & (COUNTS.celltype == "Malignant cell")
    ][0]
    b = COUNTS.index[
        (COUNTS["sample"] == r["sample"]) & (COUNTS.celltype == r.immune_compartment)
    ][0]
    differences = L.loc[b, MOD["MHC_II"]] - L.loc[a, MOD["MHC_II"]]
    compare(
        f'{r["sample"]}/{r.immune_compartment}/paired_module_difference',
        differences.mean(),
        r.MHC_II_immune - r.MHC_II_malignant,
    )
    for gene, delta in differences.items():
        rows.append(
            {
                "donor": r["sample"],
                "histology": r.histology,
                "immune_compartment": r.immune_compartment,
                "gene": gene,
                "immune_log2CPM": L.loc[b, gene],
                "malignant_log2CPM": L.loc[a, gene],
                "difference": delta,
            }
        )
S10 = save_table("S10_gene_resolved_paired_differences", rows)
pr = pd.read_csv(A / "paired_compartment_results.csv")
for ct in ["Myeloid cell", "B cell"]:
    d = PAIR[PAIR.immune_compartment == ct]
    delta = (d.MHC_II_immune - d.MHC_II_malignant).to_numpy()
    r = pr[pr.comparison == ct + " minus malignant"].iloc[0]
    compare(ct + "/paired_median", np.median(delta), r.median_difference_log2CPM)
    compare(ct + "/positive_pairs", np.sum(delta > 0), r.positive_pairs)
    if len(delta) >= 8:
        ranks = stats.rankdata(abs(delta))
        obs = abs(np.dot(np.sign(delta), ranks))
        exact = np.mean(
            [
                abs(np.dot(s, ranks)) >= obs - 1e-12
                for s in itertools.product([-1, 1], repeat=len(delta))
            ]
        )
        compare(ct + "/enumerated_signed_rank_p", exact, r.p)
    else:
        check(
            ct + "/no_small_sample_inference",
            pd.isna(r.p) and pd.isna(r.q) and pd.isna(r.ci_low) and pd.isna(r.ci_high),
        )
# S11: accounting of captured cells and transcripts, without purity inference.
types = [
    "Malignant cell",
    "Myeloid cell",
    "B cell",
    "T cell",
    "NK cell",
    "Fibroblast",
    "Endothelial cell",
    "Epithelial cell",
]
rows = []
for donor in primary.index:
    d = (
        COUNTS[(COUNTS["sample"] == donor) & COUNTS.celltype.isin(types)]
        .copy()
        .set_index("celltype")
    )
    total_cells = d.n_cells.sum()
    total_counts = d[MOD["MHC_II"]].sum().sum()
    check(
        donor + "/composition_total_cells", total_cells == qc[donor]["annotated_cells"]
    )
    for ct in types:
        nc = int(d.loc[ct, "n_cells"]) if ct in d.index else 0
        umi = int(d.loc[ct, MOD["MHC_II"]].sum()) if ct in d.index else 0
        rows.append(
            {
                "donor": donor,
                "histology": primary.loc[donor, "histology"],
                "celltype": ct,
                "n_cells": nc,
                "donor_total_cells": int(total_cells),
                "MHC_II_gene_UMI_sum": umi,
                "donor_total_MHC_II_UMI": int(total_counts),
                "captured_cell_fraction": nc / total_cells,
                "captured_MHC_II_UMI_fraction": (
                    umi / total_counts if total_counts else np.nan
                ),
            }
        )
S11 = save_table("S11_cell_and_transcript_contributions", rows)
compare(
    "S11/cell_fractions_sum",
    S11.groupby("donor").captured_cell_fraction.sum(),
    np.ones(11),
)
compare(
    "S11/transcript_fractions_sum",
    S11.groupby("donor").captured_MHC_II_UMI_fraction.sum(),
    np.ones(11),
)

# Report numerical summaries and integrity checks; do not generate manuscript text.
max_gene = S7.iloc[S7.delta_rho.abs().argmax()]
sc_influence = S8[S8.cohort == "GSE193581"]
max_sc = sc_influence.iloc[sc_influence.delta_rho.abs().argmax()]
myeloid = S11[S11.celltype == "Myeloid cell"]
unchanged = all(
    hashlib.sha256((A / name).read_bytes()).hexdigest() == value
    for name, value in source_hashes.items()
)
check("all_source_files_unchanged", unchanged, {"n_source_files": len(source_hashes)})
report = {
    "all_checks_pass": all(c["pass"] for c in audit),
    "n_checks": len(audit),
    "checks": audit,
    "statistics": {
        "S6_rows": len(S6),
        "S7_rows": len(S7),
        "S8_rows": len(S8),
        "S9_rows": len(S9),
        "S10_rows": len(S10),
        "S11_rows": len(S11),
        "bulk_donor_deletions": int((S8.cohort != "GSE193581").sum()),
        "single_cell_donor_deletions": len(sc_influence),
        "largest_gene_omission": max_gene.to_dict(),
        "largest_single_cell_donor_omission": max_sc.to_dict(),
        "myeloid_median_captured_MHC_II_UMI_fraction": float(
            myeloid.captured_MHC_II_UMI_fraction.median()
        ),
        "myeloid_median_captured_cell_fraction": float(
            myeloid.captured_cell_fraction.median()
        ),
        "seed": SEED,
        "bootstrap_draws": NBOOT,
        "legacy_uniform_draws": legacy_jitter_draws,
        "new_hypothesis_tests": 0,
    },
}
(HERE / "independent_statistics_audit.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(
    json.dumps(
        {
            "all_checks_pass": report["all_checks_pass"],
            "n_checks": report["n_checks"],
            "failed": [c for c in audit if not c["pass"]],
            "statistics": report["statistics"],
        },
        indent=2,
        ensure_ascii=False,
    )
)
if not report["all_checks_pass"]:
    raise SystemExit("One or more analysis checks failed.")
