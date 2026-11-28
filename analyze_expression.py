"""Reproduce cohort-level scores, associations, and sensitivity estimates."""

from pathlib import Path
import json
import platform
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, wilcoxon

W = Path(__file__).resolve().parent
warnings.filterwarnings("ignore", category=RuntimeWarning)
A = W / "analysis"
RNG = np.random.default_rng(20261122)
required_inputs = [
    A / "modules.json",
    A / "GSE193581_pseudobulk_counts.csv",
    W / "data_discovery/GSE76039_donor_map.json",
]
required_inputs.extend(
    A / f"{gse}_{kind}.csv"
    for gse in ["GSE33630", "GSE65144", "GSE76039"]
    for kind in ["expression", "metadata"]
)
missing_inputs = [
    str(path.relative_to(W)) for path in required_inputs if not path.is_file()
]
if missing_inputs:
    raise FileNotFoundError("Missing analysis inputs: " + ", ".join(missing_inputs))
MODULES = json.loads((A / "modules.json").read_text(encoding="utf-8"))
ENDPOINTS = ["TSHR", "MHC_II", "CIITA", "MHC_I"]
N_BOOT = 2000
N_PERM = 10000


def corr(x, y):
    """Return Spearman correlation, or NaN for a constant variable."""
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def bootstrap_rho(x, y):
    """Resample paired observations to estimate the percentile interval."""
    idx = RNG.integers(0, len(x), size=(N_BOOT, len(x)))
    a = rankdata(x[idx], axis=1)
    b = rankdata(y[idx], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    v = np.sum(a * b, axis=1) / np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    v = v[np.isfinite(v)]
    return (
        list(np.quantile(v, [0.025, 0.975]))
        if len(v) > N_BOOT * 0.8
        else [np.nan, np.nan]
    )


def stat(x, y, inference=True):
    """Calculate correlation, leave-one-out bounds, and eligible inference."""
    x = np.array(x, float)
    y = np.array(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]
    n = len(x)
    r = corr(x, y)
    out = {
        "n": n,
        "rho": r,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "p": np.nan,
        "loo_low": np.nan,
        "loo_high": np.nan,
    }
    if not np.isfinite(r):
        return out
    if n >= 4:
        loo = [corr(np.delete(x, k), np.delete(y, k)) for k in range(n)]
        out["loo_low"] = float(np.nanmin(loo))
        out["loo_high"] = float(np.nanmax(loo))
    if n >= 8 and inference:
        out["ci_low"], out["ci_high"] = bootstrap_rho(x, y)
        a = rankdata(x)
        b = rankdata(y)
        a -= a.mean()
        b -= b.mean()
        perms = np.array([RNG.permutation(b) for _ in range(N_PERM)])
        rs = perms @ a / (np.linalg.norm(a) * np.linalg.norm(b))
        out["p"] = (int(np.sum(np.abs(rs) >= abs(r) - 1e-12)) + 1) / (N_PERM + 1)
    return out


def bh(df, col="p"):
    """Apply Benjamini-Hochberg adjustment within each analysis family."""
    df = df.copy()
    df["q"] = np.nan
    for _, ix in df.groupby("family").groups.items():
        ix = [i for i in ix if pd.notna(df.loc[i, col])]
        if not ix:
            continue
        p = df.loc[ix, col].values
        order = np.argsort(p)
        q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[
            ::-1
        ]
        df.loc[np.array(ix)[order], "q"] = np.minimum(q, 1)
    return df


def partial_rho(x, y, z):
    """Correlate rank residuals after adjustment for the supplied covariates."""
    if len(x) <= z.shape[1] + 3:
        return np.nan
    a = rankdata(x)
    b = rankdata(y)
    Z = np.column_stack([np.ones(len(x)), z])
    a = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    b = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
    return (
        float(np.corrcoef(a, b)[0, 1]) if min(np.std(a), np.std(b)) > 1e-10 else np.nan
    )


def partial_stat(df, target):
    """Estimate histology- and immune-proxy-adjusted rank correlation."""
    x = df.Thyroid_function.values
    y = df[target].values
    hist = pd.get_dummies(df.histology, drop_first=True, dtype=float).values

    def z_for(index):
        return np.column_stack([rankdata(df.Immune_proxy.values[index]), hist[index]])

    idx = np.arange(len(df))
    r = partial_rho(x, y, z_for(idx))
    ci = [np.nan, np.nan]
    if len(df) >= 8 and np.isfinite(r):
        vals = []
        for _ in range(N_BOOT):
            ix = RNG.integers(0, len(df), len(df))
            v = partial_rho(x[ix], y[ix], z_for(ix))
            if np.isfinite(v):
                vals.append(v)
        if len(vals) > N_BOOT * 0.8:
            ci = np.quantile(vals, [0.025, 0.975])
    return {
        "n": len(df),
        "partial_rho": r,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "covariates": "rank immune proxy; histology if pooled",
        "interpretation": "sensitivity estimate; immune expression proxy is not tumor purity",
    }


bulk_results = []
partial_results = []
bulk_all = []
for gse in ["GSE33630", "GSE65144", "GSE76039"]:
    expression = pd.read_csv(A / f"{gse}_expression.csv", index_col="sample")
    metadata = pd.read_csv(A / f"{gse}_metadata.csv").set_index("sample")
    z = (expression - expression.mean()) / expression.std(ddof=1)
    score = metadata.copy()
    for module, genes in MODULES.items():
        available = [g for g in genes if g in z and z[g].notna().all()]
        assert len(available) >= 0.75 * len(genes), (gse, module, available)
        score[module] = z[available].mean(axis=1)
    for gene in ["TSHR", "CIITA"]:
        score[gene] = expression[gene]
    score["cohort"] = gse
    bulk_all.append(score.reset_index())
    tumor = score.loc[score.histology != "Normal"]
    subsets = {"All tumors": tumor}
    if tumor.histology.nunique() > 1:
        subsets.update(
            {
                h: tumor.loc[tumor.histology == h]
                for h in sorted(tumor.histology.unique())
            }
        )
    for subset, s in subsets.items():
        for endpoint in ENDPOINTS:
            result = {
                "cohort": gse,
                "subset": subset,
                "endpoint": endpoint,
                "family": (
                    "bulk_primary" if subset == "All tumors" else "bulk_histology"
                ),
            }
            result.update(stat(s.Thyroid_function, s[endpoint]))
            bulk_results.append(result)
            pr = {"cohort": gse, "subset": subset, "endpoint": endpoint}
            pr.update(partial_stat(s, endpoint))
            partial_results.append(pr)
bh(pd.DataFrame(bulk_results)).to_csv(A / "bulk_correlations.csv", index=False)
pd.DataFrame(partial_results).to_csv(A / "bulk_adjusted_sensitivity.csv", index=False)
pd.concat(bulk_all, ignore_index=True).to_csv(A / "bulk_sample_scores.csv", index=False)
advanced = bulk_all[-1].set_index("sample")
donor_map = pd.DataFrame(
    json.loads(
        (W / "data_discovery/GSE76039_donor_map.json").read_text(encoding="utf-8")
    )
).set_index("GSM")
assert donor_map.PATIENT_ID.is_unique and set(advanced.index) == set(donor_map.index)
selected = advanced.loc[
    donor_map.index[
        (donor_map.SAMPLE_TYPE == "Primary")
        & (donor_map.SAMPLE_TYPE_DETAIL != "Primary (residual)")
    ]
]
advanced_sensitivity = []
for subset, s in [("All primary", selected)] + [
    (h, selected.loc[selected.histology == h]) for h in ["ATC", "PDTC"]
]:
    for endpoint in ENDPOINTS:
        result = {"cohort": "GSE76039", "subset": subset, "endpoint": endpoint}
        result.update(stat(s.Thyroid_function, s[endpoint]))
        result.pop("p")
        advanced_sensitivity.append(result)
pd.DataFrame(advanced_sensitivity).to_csv(
    A / "advanced_primary_only_sensitivity.csv", index=False
)

sc = pd.read_csv(A / "GSE193581_pseudobulk_counts.csv")
genes = [
    g for g in sc.columns if g not in ["sample", "celltype", "n_cells", "library_UMI"]
]
sc["histology"] = sc["sample"].map(
    lambda s: (
        "PTC" if s.startswith("PTC") else "ATC" if s.startswith("ATC") else "Normal"
    )
)
sc["treated"] = sc["sample"].isin(["PTC03", "ATC08", "NORM03"])
logcpm = np.log2(sc[genes].div(sc.library_UMI, axis=0) * 1e6 + 1)
scores = sc[
    ["sample", "celltype", "n_cells", "library_UMI", "histology", "treated"]
].copy()
for module, gg in MODULES.items():
    scores[module] = logcpm[gg].mean(axis=1)
for gene in ["TSHR", "CIITA"]:
    scores[gene] = logcpm[gene]
scores.to_csv(A / "single_cell_pseudobulk_scores.csv", index=False)
primary = scores.loc[
    (scores.celltype == "Malignant cell") & (scores.n_cells >= 30) & ~scores.treated
].copy()
primary.to_csv(A / "single_cell_primary_donors.csv", index=False)
assert primary["sample"].is_unique
subsets = {"All untreated": primary}
subsets.update({h: primary.loc[primary.histology == h] for h in ["PTC", "ATC"]})
sc_results = []
for subset, s in subsets.items():
    for endpoint in ENDPOINTS:
        r = {
            "cohort": "GSE193581",
            "subset": subset,
            "endpoint": endpoint,
            "family": (
                "single_cell_primary"
                if subset == "All untreated"
                else "single_cell_histology"
            ),
        }
        r.update(stat(s.Thyroid_function, s[endpoint]))
        sc_results.append(r)
bh(pd.DataFrame(sc_results)).to_csv(A / "single_cell_correlations.csv", index=False)

paired = []
pairs = []
for compartment in ["Myeloid cell", "B cell"]:
    other = scores.loc[
        (scores.celltype == compartment) & (scores.n_cells >= 30) & ~scores.treated
    ]
    joined = primary[["sample", "histology", "MHC_II"]].merge(
        other[["sample", "MHC_II"]], on="sample", suffixes=("_malignant", "_immune")
    )
    d = joined.MHC_II_immune.values - joined.MHC_II_malignant.values
    joined["immune_compartment"] = compartment
    pairs.append(joined)
    ci = [np.nan, np.nan]
    if len(d) >= 8:
        bt = RNG.choice(d, (N_BOOT, len(d)), replace=True)
        ci = np.quantile(np.median(bt, axis=1), [0.025, 0.975])
    paired.append(
        {
            "comparison": compartment + " minus malignant",
            "n_pairs": len(d),
            "median_difference_log2CPM": float(np.median(d)),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "positive_pairs": int((d > 0).sum()),
            "p": (
                float(wilcoxon(d, alternative="two-sided", method="auto").pvalue)
                if len(d) >= 8
                else np.nan
            ),
            "family": "paired_compartments",
        }
    )
bh(pd.DataFrame(paired)).to_csv(A / "paired_compartment_results.csv", index=False)
pd.concat(pairs).to_csv(A / "paired_compartment_values.csv", index=False)

sens = []
for label, selection in [
    (
        "Malignant minimum 50 cells",
        (scores.celltype == "Malignant cell")
        & (scores.n_cells >= 50)
        & ~scores.treated,
    ),
    (
        "Malignant minimum 100 cells",
        (scores.celltype == "Malignant cell")
        & (scores.n_cells >= 100)
        & ~scores.treated,
    ),
    (
        "Include two pretreated tumors",
        (scores.celltype == "Malignant cell") & (scores.n_cells >= 30),
    ),
    (
        "All epithelial minimum 30 cells",
        (scores.celltype == "All epithelial sensitivity")
        & (scores.n_cells >= 30)
        & ~scores.treated
        & (scores.histology != "Normal"),
    ),
]:
    s = scores.loc[selection]
    for endpoint in ENDPOINTS:
        r = {"analysis": label, "endpoint": endpoint}
        r.update(stat(s.Thyroid_function, s[endpoint]))
        sens.append(r)
base = sc.loc[(sc.celltype == "Malignant cell") & (sc.n_cells >= 30) & ~sc.treated]
alt = np.log2(base[genes].div(base.library_UMI - base.TG, axis=0) * 1e6 + 1)
x = alt[[g for g in MODULES["Thyroid_function"] if g != "TG"]].mean(axis=1)
for endpoint in ENDPOINTS:
    y = alt[MODULES[endpoint]].mean(axis=1) if endpoint in MODULES else alt[endpoint]
    r = {
        "analysis": "Exclude TG from module and library denominator",
        "endpoint": endpoint,
    }
    r.update(stat(x, y))
    sens.append(r)
# Sensitivities are estimates with bootstrap CIs, not a second significance search.
sensitivity = pd.DataFrame(sens).drop(columns="p")
sensitivity.to_csv(A / "single_cell_sensitivity.csv", index=False)

summary = {
    "analysis_date": "2026-11-23",
    "seed": 20261122,
    "bootstrap_draws": N_BOOT,
    "permutations": N_PERM,
    "software": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    },
    "primary_sc_donors": len(primary),
    "primary_sc_histology": primary.histology.value_counts().to_dict(),
    "all_annotated_cells": int(
        sc.loc[sc.celltype != "All epithelial sensitivity", "n_cells"].sum()
    ),
    "bulk_samples": {
        g: len(pd.read_csv(A / f"{g}_metadata.csv"))
        for g in ["GSE33630", "GSE65144", "GSE76039"]
    },
    "analysis_type": "Exploratory observational secondary reanalysis; no causal, treatment or prognostic inference",
}
(A / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(pd.read_csv(A / "bulk_correlations.csv").to_string(index=False))
print(pd.read_csv(A / "single_cell_correlations.csv").to_string(index=False))
print(pd.read_csv(A / "paired_compartment_results.csv").to_string(index=False))
