"""Render Figure 5 and Figures S1–S11 from frozen analysis tables.

No statistical estimates, intervals or sample selections are recomputed.
Paths default to this repository, independently of the working directory.
"""

from pathlib import Path
from datetime import date
import sys, json, hashlib, math, argparse

SCRIPT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--data-root",
    type=Path,
    default=SCRIPT,
    help="Repository root containing analysis/ and posthoc/tables/",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=SCRIPT / "figures",
    help="Destination for figures, previews and integrity report (default: figures/ beside this script)",
)
args = parser.parse_args()
O = args.output_dir.resolve()
O.mkdir(parents=True, exist_ok=True)
BASE = args.data_root.resolve()
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

A = BASE / "analysis"
T = BASE / "posthoc/tables"
P = O / "previews"
P.mkdir(parents=True, exist_ok=True)
WIDTH = 170 / 25.4
COL = {"PTC": "#202020", "PDTC": "#DE2C83", "ATC": "#138F90", "Normal": "#B8BCC0"}
TEAL = "#138F90"
RAW = "#202020"
MARK = {"PTC": "o", "PDTC": "s", "ATC": "^"}
EP = ["TSHR", "MHC_II", "CIITA", "MHC_I"]
EL = {"TSHR": "TSHR", "MHC_II": "MHC-II", "CIITA": "CIITA", "MHC_I": "MHC-I"}
COHORTS = ["GSE33630", "GSE65144", "GSE76039", "GSE193581"]
MOD = json.loads((A / "modules.json").read_text())
CMAP = LinearSegmentedColormap.from_list(
    "muted_signed", ["#6FAFB0", "#FAFAF8", "#D88EB3"]
)
SEQ = LinearSegmentedColormap.from_list(
    "teal_expression", ["#F5FAFA", "#138F90", "#075354"]
)
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.95,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#202020",
        "axes.labelcolor": "#202020",
        "axes.edgecolor": "#202020",
    }
)
SOURCES = {
    "analysis/modules.json": hashlib.sha256(
        (A / "modules.json").read_bytes()
    ).hexdigest()
}
AUDIT = []


def read(path):
    SOURCES[path.relative_to(BASE).as_posix()] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    return pd.read_csv(path)


B = read(A / "bulk_sample_scores.csv")
R = read(A / "bulk_correlations.csv")
AD = read(A / "bulk_adjusted_sensitivity.csv")
C = read(A / "single_cell_primary_donors.csv")
CR = read(A / "single_cell_correlations.csv")
PAIR = read(A / "paired_compartment_values.csv")
PR = read(A / "paired_compartment_results.csv")


def panel(ax, letter, label=None):
    ax.set_title(label or "", loc="left", pad=9, fontsize=10)
    ax.text(
        -0.14,
        1.035,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        weight="bold",
        ha="right",
        va="bottom",
    )


def clean(ax):
    ax.grid(False)
    ax.tick_params(length=3, width=0.95)


def hist_handles(order=("PTC", "PDTC", "ATC")):
    return [
        Line2D([], [], lw=0, marker=MARK[h], color=COL[h], ms=5, label=h) for h in order
    ]


def scatter(ax, d, ep):
    for h in ["PTC", "PDTC", "ATC"]:
        q = d[d.histology == h]
        if len(q):
            ax.scatter(
                q.Thyroid_function,
                q[ep],
                s=29,
                marker=MARK[h],
                facecolor=COL[h],
                edgecolor="white",
                linewidth=0.45,
                zorder=3,
                label=h,
            )
    clean(ax)


def export(fig, name, counts=None):
    # Exclude automatically proposed ticks outside view limits, without changing limits.
    for ax in fig.axes:
        if ax.get_xscale() == "linear":
            lo, hi = sorted(ax.get_xlim())
            ticks = ax.get_xticks()
            labels = ax.get_xticklabels()
            keep = [i for i, t in enumerate(ticks) if lo - 1e-10 <= t <= hi + 1e-10]
            if len(keep) != len(ticks):
                ax.set_xticks(
                    [ticks[i] for i in keep], [labels[i].get_text() for i in keep]
                )
        if ax.get_yscale() == "linear":
            lo, hi = sorted(ax.get_ylim())
            ticks = ax.get_yticks()
            labels = ax.get_yticklabels()
            keep = [i for i, t in enumerate(ticks) if lo - 1e-10 <= t <= hi + 1e-10]
            if len(keep) != len(ticks):
                ax.set_yticks(
                    [ticks[i] for i in keep], [labels[i].get_text() for i in keep]
                )
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(ren).transformed(fig.transFigure.inverted())
        if box.x0 < -0.004 or box.y0 < -0.004 or box.x1 > 1.004 or box.y1 > 1.004:
            outside.append({"text": text.get_text(), "bounds": list(box.bounds)})
    for fmt in ["pdf", "svg", "png"]:
        fig.savefig(O / f"{name}.{fmt}", dpi=600)
    with Image.open(O / f"{name}.png") as im:
        im.save(O / f"{name}.tiff", compression="tiff_lzw", dpi=(600, 600))
        im.thumbnail((1700, 2000))
        im.save(P / f"{name}.png")
    AUDIT.append(
        {
            "figure": name,
            "dimensions_mm": list(fig.get_size_inches() * 25.4),
            "outside_text": outside,
            "data_counts": counts,
            "all_statistics": "read from frozen CSV; not recomputed",
        }
    )
    plt.close(fig)


def forest_axis(ax):
    ax.axvline(0, color="#A3A3A3", ls=(0, (2, 2)), lw=0.8, zorder=0)
    ax.set_xlim(-1.04, 1.04)
    ax.set_xticks([-1, 0, 1])
    clean(ax)


def heat(ax, mat, limit, dec=2):
    im = ax.imshow(mat, cmap=CMAP, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(np.arange(mat.shape[1]) - 0.5, minor=True)
    ax.set_yticks(np.arange(mat.shape[0]) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.8)
    ax.tick_params(which="both", length=0)
    for (y, x), v in np.ndenumerate(mat.to_numpy()):
        txt = f"{v:.{dec}f}" if abs(v) >= 0.5 * 10 ** (-dec) else f"{0:.{dec}f}"
        ax.text(x, y, txt, ha="center", va="center", fontsize=10, color="#17252E")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


# Figure 5: retain A-F mapping, data, pooled associations and paired interval.
fig = plt.figure(figsize=(WIDTH, 5.22))
axes = [
    fig.add_axes([x, y, w, 0.292])
    for y in [0.615, 0.125]
    for x, w in [(0.105, 0.203), (0.426, 0.225), (0.777, 0.205)]
]
bulk = B[(B.cohort == "GSE76039") & (B.histology != "Normal")]
for i, ep, yl, lim, ticks in [
    (0, "TSHR", "TSHR\n(log2 intensity)", (1, 14.9), [2, 6, 10, 14]),
    (1, "MHC_II", "MHC-II\n(mean z-score)", (-1.8, 1.9), [-1, 0, 1]),
]:
    ax = axes[i]
    scatter(ax, bulk, ep)
    ax.set_xlim(-1.25, 1.75)
    ax.set_xticks([-1, 0, 1])
    ax.set_ylim(*lim)
    ax.set_yticks(ticks)
    ax.set_ylabel(yl, labelpad=2)
    ax.set_xlabel("Thyroid-function score\n(mean z-score)", labelpad=3, fontsize=9.5)
    rr = R[
        (R.cohort == "GSE76039") & (R.subset == "All tumors") & (R.endpoint == ep)
    ].iloc[0]
    ax.text(
        0.04,
        0.97,
        f"Pooled ρ = {rr.rho:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    panel(ax, chr(65 + i))
fig.legend(
    handles=hist_handles(),
    loc="upper center",
    bbox_to_anchor=(0.48, 1.005),
    frameon=False,
    ncol=3,
    handletextpad=0.35,
    columnspacing=1.2,
)
ax = axes[2]
forest = []
for k, cohort in enumerate(COHORTS[:3]):
    raw = R[
        (R.cohort == cohort) & (R.subset == "All tumors") & (R.endpoint == "MHC_II")
    ].iloc[0]
    adj = AD[
        (AD.cohort == cohort) & (AD.subset == "All tumors") & (AD.endpoint == "MHC_II")
    ].iloc[0]
    y = 2.55 - k
    ax.text(
        -0.98,
        y + 0.25,
        cohort,
        fontsize=9,
        va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
    )
    for row, yy, color, m, key in [
        (raw, y + 0.015, RAW, "o", "rho"),
        (adj, y - 0.18, TEAL, "D", "partial_rho"),
    ]:
        ax.hlines(yy, row.ci_low, row.ci_high, lw=1.2, color=color)
        ax.plot(row[key], yy, m, color=color, ms=4.5, mew=0.4, mec="white")
        forest.append(
            {
                "cohort": cohort,
                "type": key,
                "estimate": float(row[key]),
                "low": float(row.ci_low),
                "high": float(row.ci_high),
            }
        )
forest_axis(ax)
ax.set_ylim(0.1, 3.06)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("MHC-II correlation", fontsize=9.5)
panel(ax, "C")
ax.legend(
    handles=[
        Line2D([], [], lw=0, marker=m, color=c, label=l, ms=4.5)
        for m, c, l in [("o", RAW, "Raw"), ("D", TEAL, "Adjusted")]
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.22),
    ncol=2,
    frameon=False,
    fontsize=9,
    handlelength=0.8,
    handletextpad=0.3,
    columnspacing=0.6,
)
for i, ep, yl, lim, ticks in [
    (3, "TSHR", "TSHR\n(log2[CPM + 1])", (-0.5, 11.4), [0, 4, 8]),
    (4, "MHC_II", "MHC-II\n(mean log2[CPM + 1])", (1.4, 10.3), [2, 4, 6, 8]),
]:
    ax = axes[i]
    scatter(ax, C, ep)
    ax.set_xlim(0, 7.3)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_ylim(*lim)
    ax.set_yticks(ticks)
    ax.set_ylabel(yl, labelpad=2)
    ax.set_xlabel(
        "Thyroid-function score\n(mean log2[CPM + 1])", fontsize=9.5, labelpad=3
    )
    rr = CR[(CR.subset == "All untreated") & (CR.endpoint == ep)].iloc[0]
    ax.text(
        0.04,
        0.97,
        f"ρ = {rr.rho:.2f}\nq = {rr.q:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    panel(ax, chr(65 + i))
ax = axes[5]
pairs = PAIR[PAIR.immune_compartment == "Myeloid cell"]
for _, r in pairs.iterrows():
    ax.plot(
        [0, 1], [r.MHC_II_malignant, r.MHC_II_immune], color="#B4B4B4", lw=0.8, zorder=1
    )
    ax.scatter(
        [0, 1],
        [r.MHC_II_malignant, r.MHC_II_immune],
        s=29,
        marker=MARK[r.histology],
        facecolor=COL[r.histology],
        edgecolor="white",
        lw=0.45,
        zorder=3,
    )
ax.set_xticks([0, 1], ["Malignant", "Myeloid"])
ax.tick_params(axis="x", length=0, labelsize=9)
ax.set_xlim(-0.25, 1.25)
ax.set_ylim(1, 16.4)
ax.set_yticks([2, 6, 10, 14])
ax.set_ylabel("MHC-II\n(mean log2[CPM + 1])", labelpad=2)
panel(ax, "F")
rr = PR[PR.comparison == "Myeloid cell minus malignant"].iloc[0]
ax.text(
    0.04,
    0.97,
    f"Δ = {rr.median_difference_log2CPM:.2f}\n95% CI {rr.ci_low:.2f}–{rr.ci_high:.2f}",
    transform=ax.transAxes,
    va="top",
    fontsize=8.8,
)
export(
    fig,
    "Figure_5",
    {
        "bulk": len(bulk),
        "malignant_donors": len(C),
        "paired_donors": len(pairs),
        "forest": forest,
    },
)

# S1: original cohort counts and eligibility.
fig, axs = plt.subplots(
    2, 1, figsize=(WIDTH, 5.85), layout="constrained", height_ratios=[1, 1.22]
)
composition = [
    {"PTC": 49, "ATC": 11, "Normal": 45},
    {"ATC": 12, "Normal": 13},
    {"ATC": 20, "PDTC": 17},
    {"PTC": 7, "ATC": 10, "Normal": 6},
]
bottom = np.zeros(4)
for h in ["Normal", "PTC", "PDTC", "ATC"]:
    v = np.array([d.get(h, 0) for d in composition])
    axs[0].bar(range(4), v, bottom=bottom, color=COL[h], width=0.56, label=h)
    for k, n in enumerate(v):
        if n:
            if k == 3 and h in ["Normal", "PTC"]:
                axs[0].annotate(
                    str(n),
                    xy=(k + 0.28, bottom[k] + n / 2),
                    xytext=(k + 0.43, 4 if h == "Normal" else 16),
                    ha="left",
                    va="center",
                    fontsize=9.5,
                    arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "#777"},
                    color="#202020",
                )
            else:
                axs[0].text(
                    k,
                    bottom[k] + n / 2,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if h != "Normal" else "#202020",
                )
    bottom += v
axs[0].set_xticks(range(4), COHORTS)
axs[0].set_xlim(-0.5, 3.7)
axs[0].set_ylabel("Tissue specimens")
axs[0].set_ylim(0, 121)
axs[0].legend(
    frameon=False,
    ncol=4,
    loc="upper right",
    fontsize=9.5,
    handlelength=1.2,
    columnspacing=0.9,
)
panel(axs[0], "A")
allsc = read(A / "GSE193581_pseudobulk_counts.csv")
counts = allsc[allsc.celltype == "Malignant cell"].set_index("sample").n_cells.to_dict()
samples = [
    "PTC01",
    "PTC02",
    "PTC03",
    "PTC04",
    "PTC05",
    "PTC06",
    "PTC07",
    "ATC08",
    "ATC09",
    "ATC10",
    "ATC11",
    "ATC12",
    "ATC13",
    "ATC14",
    "ATC15",
    "ATC17",
    "ATC18T",
]
vals = np.array([counts.get(s, 0) for s in samples])
colors = [
    COL["PTC" if s.startswith("PTC") else "ATC"] if s in set(C["sample"]) else "#C8C8C8"
    for s in samples
]
axs[1].bar(range(17), np.maximum(vals, 0.5), color=colors, width=0.7)
for k, n in enumerate(vals):
    axs[1].text(k, max(n, 0.5) * 1.18, str(n), ha="center", va="bottom", fontsize=8.5)
axs[1].set_yscale("log")
axs[1].set_ylim(0.3, 14000)
axs[1].axhline(30, color="#707070", ls="--", lw=0.9)
axs[1].text(16.6, 40, "30 cells", ha="right", fontsize=9.5)
axs[1].set_xticks(range(17), samples, rotation=60, ha="right", fontsize=9)
axs[1].set_ylabel("Malignant cells")
panel(axs[1], "B")
export(
    fig,
    "Figure_S1",
    {
        "specimens_by_cohort": list(bottom),
        "malignant_cells_by_specimen": dict(zip(samples, vals.astype(int).tolist())),
    },
)

# S2: all twelve original bulk endpoint/cohort combinations.
fig, axs = plt.subplots(4, 3, figsize=(WIDTH, 7.55), layout="constrained")
for col, cohort in enumerate(COHORTS[:3]):
    d = B[(B.cohort == cohort) & (B.histology != "Normal")]
    for row, ep in enumerate(EP):
        ax = axs[row, col]
        scatter(ax, d, ep)
        rr = R[
            (R.cohort == cohort) & (R.subset == "All tumors") & (R.endpoint == ep)
        ].iloc[0]
        ax.text(
            0.04,
            0.96,
            f"ρ = {rr.rho:.2f}",
            transform=ax.transAxes,
            fontsize=9,
            va="top",
        )
        ax.margins(y=0.22)
        if row == 0:
            ax.set_title(cohort, fontsize=9.5, pad=10)
        if col == 0:
            ax.set_ylabel(EL[ep])
        ax.text(
            -0.17,
            1.035,
            chr(65 + row * 3 + col),
            transform=ax.transAxes,
            fontsize=12,
            weight="bold",
            va="bottom",
        )
fig.supxlabel("Thyroid-function score", fontsize=10)
fig.legend(
    handles=hist_handles(),
    loc="outside upper center",
    ncol=3,
    frameon=False,
    fontsize=9.5,
)
export(fig, "Figure_S2", {"points_per_endpoint": [60, 12, 37], "endpoints": EP})

# S3: load frozen dotplot summary rather than regenerate compartment statistics.
DP = read(A / "compartment_dotplot_summary.csv")
genes = [
    "TG",
    "TPO",
    "SLC5A5",
    "TSHR",
    "CIITA",
    "HLA-DRA",
    "HLA-DRB1",
    "HLA-DPA1",
    "HLA-DPB1",
    "CD74",
    "HLA-A",
    "B2M",
    "TAP1",
    "PTPRC",
    "CD3D",
    "LST1",
    "COL1A1",
    "POSTN",
]
types = [
    "Malignant cell",
    "Epithelial cell",
    "Myeloid cell",
    "B cell",
    "T cell",
    "NK cell",
    "Fibroblast",
    "Endothelial cell",
]
fig = plt.figure(figsize=(WIDTH, 6.05), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1.13, 1])
ax = fig.add_subplot(gs[0, :])
for yi, ct in enumerate(types):
    d = DP[DP.celltype == ct].set_index("gene").reindex(genes)
    im = ax.scatter(
        range(len(genes)),
        np.repeat(yi, len(genes)),
        s=d.mean_detection * 100,
        c=d.mean_logCPM,
        cmap=SEQ,
        vmin=0,
        vmax=14,
        edgecolor="#777",
        linewidth=0.2,
    )
ax.set_yticks(
    range(8),
    [
        ct.replace(" cell", "") + f" ({int(DP[DP.celltype==ct].n_donors.max())})"
        for ct in types
    ],
)
ax.set_xticks(range(18), genes, rotation=60, ha="right", fontsize=9)
ax.set_xlim(-0.6, 17.6)
ax.set_ylim(7.7, -0.7)
ax.spines[["left", "bottom"]].set_visible(False)
ax.tick_params(length=0)
panel(ax, "A")
cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.8)
cb.set_label("Mean log2(CPM + 1)", fontsize=9.5)
ax.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            markersize=np.sqrt(v * 100),
            color="#888",
            mfc="#C5C5C5",
            lw=0,
            label=f"{int(v*100)}%",
        )
        for v in [0.1, 0.5, 0.9]
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 1.03),
    ncol=3,
    frameon=False,
    title="Transcript detected",
    title_fontsize=9.5,
)
for j, ct in enumerate(["Myeloid cell", "B cell"]):
    ax = fig.add_subplot(gs[1, j])
    d = PAIR[PAIR.immune_compartment == ct]
    for _, r in d.iterrows():
        ax.plot([0, 1], [r.MHC_II_malignant, r.MHC_II_immune], color="#BABABA", lw=0.85)
        ax.scatter(
            [0, 1],
            [r.MHC_II_malignant, r.MHC_II_immune],
            s=32,
            marker=MARK[r.histology],
            facecolor=COL[r.histology],
            edgecolor="white",
            lw=0.45,
            zorder=3,
        )
    ax.set_xticks([0, 1], ["Malignant", ct.replace(" cell", "")])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylabel("MHC-II mean log2(CPM + 1)", fontsize=9.5)
    ax.text(
        0.04,
        0.97,
        f"n = {len(d)} pairs",
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
    )
    ax.margins(y=0.16)
    panel(ax, chr(66 + j))
export(fig, "Figure_S3", {"dotplot_rows": len(DP), "myeloid_pairs": 11, "B_pairs": 6})

# S4: retain all precomputed intervals and six sensitivity definitions.
sen = read(A / "single_cell_sensitivity.csv")
lookup = ["Primary"] + sen.analysis.drop_duplicates().tolist()
labels = [
    "Primary ≥30",
    "≥50 cells",
    "≥100 cells",
    "Pretreated included",
    "All epithelial",
    "TG excluded",
]
fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.65), layout="constrained")
for i, ep in enumerate(EP):
    ax = axs.flat[i]
    rows = [CR[(CR.subset == "All untreated") & (CR.endpoint == ep)].iloc[0]] + [
        sen[(sen.analysis == l) & (sen.endpoint == ep)].iloc[0] for l in lookup[1:]
    ]
    for y, r in enumerate(rows):
        ax.plot([r.ci_low, r.ci_high], [y, y], color=TEAL, lw=1.25)
        ax.plot(r.rho, y, "o", color=TEAL, ms=4.5)
    ax.set_yticks(
        range(6), [f"{l} ({int(r.n)})" for l, r in zip(labels, rows)], fontsize=9.2
    )
    ax.set_ylim(5.5, -0.5)
    forest_axis(ax)
    panel(ax, chr(65 + i), EL[ep])
fig.supxlabel("Spearman ρ with thyroid-function score", fontsize=10)
export(fig, "Figure_S4", {"estimates": 24})

# S5: exact all-site vs primary-only sensitivity intervals.
sen = read(A / "advanced_primary_only_sensitivity.csv")
fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.0), layout="constrained")
for i, ep in enumerate(EP):
    ax = axs.flat[i]
    for y, subset in enumerate(["All tumors", "ATC", "PDTC"]):
        r = R[
            (R.cohort == "GSE76039") & (R.subset == subset) & (R.endpoint == ep)
        ].iloc[0]
        ss = "All primary" if subset == "All tumors" else subset
        s = sen[(sen.subset == ss) & (sen.endpoint == ep)].iloc[0]
        for q, off, color, m in [(r, 0.12, RAW, "o"), (s, -0.12, TEAL, "D")]:
            ax.plot([q.ci_low, q.ci_high], [y + off, y + off], color=color, lw=1.15)
            ax.plot(q.rho, y + off, m, color=color, ms=4.5)
    ax.set_yticks(range(3), ["All (37/29)", "ATC (20/17)", "PDTC (17/12)"])
    ax.set_ylim(2.48, -0.48)
    forest_axis(ax)
    panel(ax, chr(65 + i), EL[ep])
fig.supxlabel("Spearman ρ with thyroid-function score", fontsize=10)
fig.legend(
    handles=[
        Line2D([], [], marker=m, color=c, lw=0, label=l)
        for m, c, l in [("o", RAW, "All sites"), ("D", TEAL, "Primary only")]
    ],
    loc="outside upper center",
    ncol=2,
    frameon=False,
)
export(fig, "Figure_S5", {"estimates": 24})

# S6: fixed signed range; restrained tiles, larger exact numeric labels.
s6 = read(T / "S6_module_coherence.csv")
fig, axs = plt.subplots(
    1, 2, figsize=(WIDTH, 4.1), layout="constrained", width_ratios=[1, 1.06]
)
for i, module in enumerate(["Thyroid_function", "MHC_II"]):
    ax = axs[i]
    m = (
        s6[s6.module == module]
        .pivot(index="gene", columns="cohort", values="rho_member_vs_remainder")
        .reindex(index=MOD[module], columns=COHORTS)
    )
    im = heat(ax, m, 1)
    ax.set_xticks(range(4), COHORTS, rotation=55, ha="right", fontsize=9)
    ax.set_yticks(range(len(m)), m.index, fontsize=9.5)
    panel(ax, chr(65 + i), "Thyroid function" if i == 0 else "MHC-II")
fig.colorbar(
    im,
    ax=axs,
    orientation="horizontal",
    fraction=0.045,
    pad=0.02,
    shrink=0.7,
    label="Gene–remainder Spearman ρ",
    ticks=[-1, 0, 1],
)
export(fig, "Figure_S6", {"numeric_cells": len(s6), "signed_color_limits": [-1, 1]})

# S7: four unchanged gene-deletion matrices and full-module estimates.
s7 = read(T / "S7_leave_one_gene_out.csv")
lim = max(0.1, math.ceil(s7.delta_rho.abs().max() * 10) / 10)
fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 6.35), layout="constrained")
for i, cohort in enumerate(COHORTS):
    ax = axs.flat[i]
    d = s7[s7.cohort == cohort]
    m = d.pivot(index="omitted_gene", columns="endpoint", values="delta_rho").reindex(
        index=MOD["Thyroid_function"], columns=EP
    )
    im = heat(ax, m, lim)
    full = d.drop_duplicates("endpoint").set_index("endpoint").full_rho
    ax.set_xticks(range(4), [f"{EL[e]}\n{full[e]:.2f}" for e in EP], fontsize=9.3)
    ax.set_yticks(range(8), m.index)
    panel(ax, chr(65 + i), cohort)
fig.colorbar(
    im,
    ax=axs,
    orientation="horizontal",
    fraction=0.035,
    pad=0.025,
    shrink=0.75,
    label="Change in Spearman ρ (gene omitted)",
    ticks=[-lim, 0, lim],
)
export(
    fig,
    "Figure_S7",
    {
        "numeric_cells": len(s7),
        "signed_color_limits": [-lim, lim],
        "endpoint_second_line": "original full-module rho",
    },
)

# S8: every frozen deletion estimate; deterministic display offsets only.
s8 = read(T / "S8_leave_one_donor_out.csv")
fig, axs = plt.subplots(
    2, 1, figsize=(WIDTH, 6.75), height_ratios=[1.0, 1.05], layout="constrained"
)
ax = axs[0]
labels = []
for j, cohort in enumerate(COHORTS[:3]):
    for k, ep in enumerate(EP):
        y = j * 4 + k
        d = s8[(s8.cohort == cohort) & (s8.endpoint == ep)]
        labels.append(f"{cohort}  {EL[ep]}")
        for h, g in d.groupby("histology", sort=False):
            offsets = (
                np.linspace(-0.15, 0.15, len(g)) if len(g) > 1 else np.array([0.0])
            )
            ax.scatter(
                g.delta_rho,
                y + offsets,
                s=19,
                marker=MARK[h],
                c=COL[h],
                edgecolor="white",
                lw=0.25,
                alpha=0.9,
            )
ax.set_yticks(range(12), labels, fontsize=9.2)
ax.set_ylim(11.6, -0.6)
ax.axvline(0, color="#999", ls=":", lw=0.9)
ax.set_xlabel("Change in Spearman ρ")
panel(ax, "A")
ax = axs[1]
order = C["sample"].tolist()
m = (
    s8[s8.cohort == "GSE193581"]
    .pivot(index="omitted_donor", columns="endpoint", values="delta_rho")
    .reindex(index=order, columns=EP)
)
lm = max(0.1, math.ceil(np.nanmax(np.abs(m)) * 10) / 10)
im = heat(ax, m, lm)
ax.set_yticks(range(11), order)
ax.set_xticks(range(4), [EL[e] for e in EP])
panel(ax, "B")
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.015, label="Δρ", ticks=[-lm, 0, lm])
fig.legend(handles=hist_handles(), loc="outside lower center", ncol=3, frameon=False)
export(
    fig,
    "Figure_S8",
    {
        "bulk_points": 436,
        "malignant_numeric_cells": 44,
        "signed_color_limits": [-lm, lm],
        "jitter": "deterministic display offsets; x coordinates unchanged",
    },
)

# S9: never rerun bootstrap: exact frozen components and intervals.
s9 = read(T / "S9_adjustment_components.csv")
styles = {
    "Unadjusted": (RAW, "o"),
    "Histology only": ("#A8A8A8", "s"),
    "Immune proxy only": (COL["PDTC"], "^"),
    "Combined": (TEAL, "D"),
}
fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 5.25), layout="constrained")
for i, ep in enumerate(EP):
    ax = axs.flat[i]
    for j, cohort in enumerate(COHORTS[:3]):
        for k, (mode, (color, marker)) in enumerate(styles.items()):
            r = s9[
                (s9.cohort == cohort) & (s9.endpoint == ep) & (s9.adjustment == mode)
            ].iloc[0]
            y = j + (k - 1.5) * 0.15
            ax.plot([r.ci_low, r.ci_high], [y, y], color=color, lw=1.15)
            ax.plot(r.estimate, y, marker, color=color, ms=4.5)
    ax.set_yticks(range(3), COHORTS[:3], fontsize=9.3)
    ax.set_ylim(2.46, -0.46)
    forest_axis(ax)
    panel(ax, chr(65 + i), EL[ep])
fig.supxlabel("Rank correlation", fontsize=10)
fig.legend(
    handles=[
        Line2D([], [], marker=m, color=c, lw=1, label=s) for s, (c, m) in styles.items()
    ],
    loc="outside upper center",
    ncol=2,
    frameon=False,
    fontsize=9.5,
)
export(fig, "Figure_S9", {"frozen_estimates_with_intervals": len(s9)})

# S10: paired gene contrasts; shared symmetric zero-centered color scale.
s10 = read(T / "S10_gene_resolved_paired_differences.csv")
lm = math.ceil(s10.difference.abs().max())
fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 4.5), layout="constrained")
for i, ct in enumerate(["Myeloid cell", "B cell"]):
    ax = axs[i]
    d = s10[s10.immune_compartment == ct]
    order = [s for s in C["sample"] if s in set(d.donor)]
    m = d.pivot(index="donor", columns="gene", values="difference").reindex(
        index=order, columns=MOD["MHC_II"]
    )
    im = heat(ax, m, lm, 1)
    ax.set_yticks(range(len(m)), order, fontsize=9.5)
    ax.set_xticks(range(7), m.columns, rotation=60, ha="right", fontsize=9.5)
    panel(ax, chr(65 + i), "Myeloid − malignant" if i == 0 else "B − malignant")
fig.colorbar(
    im,
    ax=axs,
    orientation="horizontal",
    fraction=0.045,
    pad=0.035,
    shrink=0.75,
    label="Paired difference in log2(CPM + 1)",
    ticks=[-lm, 0, lm],
)
export(fig, "Figure_S10", {"numeric_cells": len(s10), "signed_color_limits": [-lm, lm]})

# S11: preserve all captured compartments, donors and fraction values.
s11 = read(T / "S11_cell_and_transcript_contributions.csv")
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
colors = [
    "#202020",
    "#138F90",
    "#DE2C83",
    "#7B62A3",
    "#E8A34D",
    "#6D8E3E",
    "#668FB0",
    "#C8C8C8",
]
order = C["sample"].tolist()
fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 4.3), sharey=True, layout="constrained")
for i, measure in enumerate(["captured_cell_fraction", "captured_MHC_II_UMI_fraction"]):
    ax = axs[i]
    left = np.zeros(11)
    for ct, color in zip(types, colors):
        vals = (
            s11[s11.celltype == ct].set_index("donor").loc[order, measure].to_numpy()
            * 100
        )
        ax.barh(
            range(11),
            vals,
            left=left,
            color=color,
            height=0.75,
            edgecolor="white",
            lw=0.3,
        )
        left += vals
    ax.set_yticks(range(11), order)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Captured total (%)")
    panel(ax, chr(65 + i), "Cells" if i == 0 else "MHC-II transcripts")
axs[0].invert_yaxis()
fig.legend(
    handles=[
        Patch(facecolor=c, label=t.replace(" cell", "")) for t, c in zip(types, colors)
    ],
    loc="outside lower center",
    ncol=4,
    frameon=False,
    fontsize=9.5,
    columnspacing=1,
    handlelength=1,
)
export(fig, "Figure_S11", {"donors": 11, "compartments": 8, "rows": len(s11)})

unchanged = all(
    hashlib.sha256((BASE / p).read_bytes()).hexdigest() == v for p, v in SOURCES.items()
)
report = {
    "date": date.today().isoformat(),
    "purpose": "drawing only; no new statistical analysis",
    "runtime": {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "Pillow": Image.__version__,
    },
    "all_source_files_unchanged": unchanged,
    "source_sha256": SOURCES,
    "figures": AUDIT,
    "base_font_pt": 9.5,
    "panel_font_pt": 12,
    "width_mm": 170,
    "palette": COL,
    "known_label_abbreviations": {
        "parenthesized_counts": "n is retained as a number in S3/S4 labels and explained in captions",
        "S7_endpoint_second_line": "full-module rho; unchanged value",
    },
    "outside_text": {
        a["figure"]: a["outside_text"] for a in AUDIT if a["outside_text"]
    },
}
(O / "data_integrity_and_layout_audit.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(
    json.dumps(
        {
            "n_figures": len(AUDIT),
            "sources_unchanged": unchanged,
            "outside_text": report["outside_text"],
        },
        ensure_ascii=False,
    )
)
