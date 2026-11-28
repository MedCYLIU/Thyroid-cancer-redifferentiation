"""Independent numerical checks; does not import or modify the analysis pipeline."""

from pathlib import Path
import json
import itertools

HERE = Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from scipy import stats, linalg

A = HERE / "analysis"
required_inputs = [
    A / "modules.json",
    A / "GSE193581_pseudobulk_counts.csv",
    A / "bulk_correlations.csv",
    A / "bulk_adjusted_sensitivity.csv",
    A / "single_cell_correlations.csv",
    A / "paired_compartment_results.csv",
]
required_inputs.extend(
    A / f"{gse}_{kind}.csv"
    for gse in ["GSE33630", "GSE65144", "GSE76039"]
    for kind in ["expression", "metadata"]
)
missing_inputs = [
    str(path.relative_to(HERE)) for path in required_inputs if not path.is_file()
]
if missing_inputs:
    raise FileNotFoundError("Missing verification inputs: " + ", ".join(missing_inputs))
modules = json.loads((A / "modules.json").read_text(encoding="utf-8"))
endpoints = ["TSHR", "MHC_II", "CIITA", "MHC_I"]
checks = []


def checked(label, actual, expected, tolerance=1e-10):
    """Record an absolute-error comparison without changing the source table."""
    error = abs(float(actual) - float(expected))
    checks.append(
        {
            "check": label,
            "recomputed": float(actual),
            "reported": float(expected),
            "absolute_error": error,
            "pass": bool(error < tolerance),
        }
    )


# Reconstruct scores directly from extracted expression matrices and cell-count sums.
for accession in ["GSE33630", "GSE65144", "GSE76039"]:
    raw = pd.read_csv(A / f"{accession}_expression.csv", index_col="sample")
    meta = pd.read_csv(A / f"{accession}_metadata.csv", index_col="sample")
    gene_standardized = raw.apply(lambda col: stats.zscore(col, ddof=1))
    scores = meta.copy()
    for name, genes in modules.items():
        scores[name] = gene_standardized.loc[:, genes].sum(axis=1) / len(genes)
    scores["TSHR"], scores["CIITA"] = raw.TSHR, raw.CIITA
    reported = pd.read_csv(A / "bulk_correlations.csv")
    for _, row in reported.loc[reported.cohort.eq(accession)].iterrows():
        chosen = (
            scores.loc[scores.histology.ne("Normal")]
            if row["subset"] == "All tumors"
            else scores.loc[scores.histology.eq(row["subset"])]
        )
        estimate = stats.spearmanr(
            chosen.Thyroid_function, chosen[row.endpoint]
        ).statistic
        checked(f'{accession}/{row["subset"]}/{row.endpoint}/rho', estimate, row.rho)
    adjusted = pd.read_csv(A / "bulk_adjusted_sensitivity.csv")
    for _, row in adjusted.loc[adjusted.cohort.eq(accession)].iterrows():
        chosen = (
            scores.loc[scores.histology.ne("Normal")]
            if row["subset"] == "All tumors"
            else scores.loc[scores.histology.eq(row["subset"])]
        )
        design = np.column_stack(
            [
                np.ones(len(chosen)),
                stats.rankdata(chosen.Immune_proxy),
                pd.get_dummies(chosen.histology, drop_first=True).to_numpy(dtype=float),
            ]
        )
        # Orthogonal projection is an independent implementation of rank residualization.
        basis = linalg.orth(design)
        projection = np.eye(len(chosen)) - basis @ basis.T
        residual_x = projection @ stats.rankdata(chosen.Thyroid_function)
        residual_y = projection @ stats.rankdata(chosen[row.endpoint])
        estimate = stats.pearsonr(residual_x, residual_y).statistic
        checked(
            f'{accession}/{row["subset"]}/{row.endpoint}/adjusted rho',
            estimate,
            row.partial_rho,
        )

counts = pd.read_csv(A / "GSE193581_pseudobulk_counts.csv")
sc = counts[["sample", "celltype", "n_cells"]].copy()
for name, genes in modules.items():
    # Calculate gene values separately from the analysis implementation.
    values = [np.log2(1 + 1_000_000 * counts[g] / counts.library_UMI) for g in genes]
    sc[name] = np.vstack(values).mean(axis=0)
for gene in ["TSHR", "CIITA"]:
    sc[gene] = np.log2(1 + 1_000_000 * counts[gene] / counts.library_UMI)
sc["histology"] = sc["sample"].str.extract(r"^(PTC|ATC)", expand=False)
sc["eligible"] = ~sc["sample"].isin(["PTC03", "ATC08", "NORM03"]) & sc.n_cells.ge(30)
primary = sc.loc[sc.eligible & sc.celltype.eq("Malignant cell")]
assert primary["sample"].is_unique
assert primary.histology.notna().all()
for _, row in pd.read_csv(A / "single_cell_correlations.csv").iterrows():
    chosen = (
        primary
        if row["subset"] == "All untreated"
        else primary.loc[primary.histology.eq(row["subset"])]
    )
    checked(
        f'GSE193581/{row["subset"]}/{row.endpoint}/rho',
        stats.spearmanr(chosen.Thyroid_function, chosen[row.endpoint]).statistic,
        row.rho,
    )

# Validate every reported adjusted p value with SciPy's independent BH implementation.
for filename in [
    "bulk_correlations.csv",
    "single_cell_correlations.csv",
    "paired_compartment_results.csv",
]:
    table = pd.read_csv(A / filename)
    for family, group in table.groupby("family"):
        eligible = group.loc[group.p.notna()]
        if eligible.empty:
            continue
        alternative = stats.false_discovery_control(eligible.p.to_numpy(), method="bh")
        for (index, row), q in zip(eligible.iterrows(), alternative):
            checked(f"{filename}/{family}/row{index}/BH", q, row.q)

paired_results = []
reported_pairs = pd.read_csv(A / "paired_compartment_results.csv")
for compartment in ["Myeloid cell", "B cell"]:
    immune = sc.loc[sc.eligible & sc.celltype.eq(compartment), ["sample", "MHC_II"]]
    pairs = primary[["sample", "MHC_II"]].merge(
        immune, on="sample", suffixes=("_tumor", "_immune"), validate="one_to_one"
    )
    difference = pairs.MHC_II_immune.to_numpy() - pairs.MHC_II_tumor.to_numpy()
    row = reported_pairs.loc[
        reported_pairs.comparison.eq(compartment + " minus malignant")
    ].iloc[0]
    checked(
        f"{compartment}/paired median",
        np.median(difference),
        row.median_difference_log2CPM,
    )
    output = {
        "compartment": compartment,
        "n_pairs": len(difference),
        "positive_pairs": int(sum(difference > 0)),
        "median_module_score_difference": float(np.median(difference)),
    }
    if len(difference) >= 8:
        # Exact enumeration of signed-rank allocations, avoiding scipy.wilcoxon.
        ranks = stats.rankdata(abs(difference))
        observed = abs(np.dot(np.sign(difference), ranks))
        absolute_sums = np.array(
            [
                abs(np.dot(signs, ranks))
                for signs in itertools.product([-1, 1], repeat=len(ranks))
            ]
        )
        exact_p = np.mean(absolute_sums >= observed - 1e-12)
        checked(f"{compartment}/exact signed-rank p", exact_p, row.p)
        output["enumerated_two_sided_signed_rank_p"] = float(exact_p)
        # Exact nonparametric-bootstrap median quantiles for this odd sample size.
        ordered = np.sort(difference)
        cdf = stats.binom.sf(
            len(difference) // 2,
            len(difference),
            np.arange(1, len(difference) + 1) / len(difference),
        )
        output["exact_bootstrap_median_interval"] = [
            float(ordered[np.searchsorted(cdf, q)]) for q in [0.025, 0.975]
        ]
        output["reported_2000_draw_interval"] = [float(row.ci_low), float(row.ci_high)]
    else:
        output["no_inference_pass"] = bool(
            pd.isna(row.p)
            and pd.isna(row.q)
            and pd.isna(row.ci_low)
            and pd.isna(row.ci_high)
        )
    paired_results.append(output)

# One independent Monte Carlo sanity check of the primary, n=11 TSHR association.
rank_x = stats.rankdata(primary.Thyroid_function.to_numpy())
rank_y = stats.rankdata(primary.TSHR.to_numpy())


def correlation_with_fixed_x(permuted_y, axis=-1):
    return stats.pearsonr(permuted_y, rank_x, axis=axis).statistic


permutation = stats.permutation_test(
    (rank_y,),
    correlation_with_fixed_x,
    permutation_type="pairings",
    vectorized=True,
    n_resamples=49999,
    batch=1000,
    alternative="two-sided",
    random_state=np.random.default_rng(23112026),
)
reported_sc = pd.read_csv(A / "single_cell_correlations.csv")
root_p = reported_sc.loc[
    reported_sc["subset"].eq("All untreated") & reported_sc.endpoint.eq("TSHR"), "p"
].iloc[0]

output = {
    "verification_scope": "Independent recomputation from extracted expression/count tables; no pipeline functions imported. This does not independently re-call the original raw-sequence pipeline.",
    "numerical_checks": checks,
    "all_numerical_checks_pass": all(c["pass"] for c in checks),
    "paired_compartment_checks": paired_results,
    "independent_permutation_sanity_check": {
        "endpoint": "TSHR",
        "n": len(primary),
        "independent_resamples": 49999,
        "independent_p": float(permutation.pvalue),
        "original_10000_permutation_p": float(root_p),
        "note": "Different seeds/resample counts and equal-tail vs absolute-statistic two-sided conventions need not yield identical Monte Carlo p values.",
    },
    "primary_donors": primary[["sample", "histology", "n_cells"]].to_dict("records"),
}
(HERE / "independent_statistics_recalculation.json").write_text(
    json.dumps(output, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {
            "checks": len(checks),
            "all_pass": output["all_numerical_checks_pass"],
            "pairs": paired_results,
            "permutation": output["independent_permutation_sanity_check"],
        },
        indent=2,
    )
)
if not output["all_numerical_checks_pass"] or not all(
    item.get("no_inference_pass", True) for item in paired_results
):
    raise SystemExit(
        "Independent statistical verification failed; see the recalculation report."
    )
