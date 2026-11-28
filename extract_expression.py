"""Extract selected genes and donor-compartment counts from public GEO files."""

from pathlib import Path
import collections
import concurrent.futures
import csv
import gzip
import io
import json
import tarfile

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parent
D = W / "data"
O = W / "analysis"
MODULES = {
    "Thyroid_function": [
        "TG",
        "TPO",
        "SLC5A5",
        "SLC26A4",
        "DIO1",
        "DIO2",
        "DUOX1",
        "DUOX2",
    ],
    "MHC_II": [
        "HLA-DRA",
        "HLA-DRB1",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "CD74",
    ],
    "MHC_I": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "TAPBP"],
    "Immune_proxy": ["PTPRC", "CD3D", "CD3E", "CD79A", "LST1"],
}
SECONDARY = [
    "TSHR",
    "CIITA",
    "IFNGR1",
    "IFNGR2",
    "JAK1",
    "JAK2",
    "STAT1",
    "IRF1",
    "EZH2",
    "PAX8",
    "NKX2-1",
    "FOXE1",
    "POSTN",
    "COL1A1",
    "CXCL8",
    "CSF1",
    "CCL2",
]
GENES = sorted(set(sum(MODULES.values(), []) + SECONDARY))


def bulk(gse):
    """Collapse uniquely mapped probes by their within-gene median."""
    with gzip.open(D / "GPL570.annot.gz", "rt") as f:
        for line in f:
            if line.startswith("ID\t"):
                break
        reader = csv.DictReader(
            io.StringIO(line + f.read().split("!platform_table_end")[0]), delimiter="\t"
        )
        probe_map = {
            r["ID"]: r["Gene symbol"] for r in reader if r["Gene symbol"] in GENES
        }
    meta = collections.defaultdict(list)
    with gzip.open(D / f"{gse}_series_matrix.txt.gz", "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            row = next(csv.reader([line], delimiter="\t"))
            if row:
                meta[row[0]].append(row[1:])
        frame = pd.read_csv(
            io.StringIO(f.read().split("!series_matrix_table_end")[0]),
            sep="\t",
            index_col=0,
        )
    quant = np.quantile(frame.values, [0, 0.01, 0.5, 0.99, 1]).tolist()
    transform = "none; author log-scale expression retained"
    # Metadata: GSE33630 uses RMA (log2); GSE65144 uses MAS5 (linear).
    if gse == "GSE65144":
        assert np.min(frame.values) >= 0 and np.quantile(frame.values, 0.99) > 100
        frame = np.log2(frame + 1)
        transform = "log2(MAS5 intensity + 1)"
    else:
        assert np.quantile(frame.values, 0.99) < 30
    selected = frame.loc[frame.index.intersection(probe_map)]
    mapping = pd.DataFrame(
        {"probe": selected.index, "gene": [probe_map[p] for p in selected.index]}
    )
    mapping.to_csv(O / f"{gse}_probe_mapping.csv", index=False)
    selected = (
        selected.assign(gene=[probe_map[p] for p in selected.index])
        .groupby("gene")
        .median()
    )
    selected.T.to_csv(O / f"{gse}_expression.csv", index_label="sample")
    rows = []
    for i, s in enumerate(frame.columns):
        title = meta["!Sample_title"][0][i]
        chars = [x[i] for x in meta["!Sample_characteristics_ch1"]]
        source = meta["!Sample_source_name_ch1"][0][i]
        descriptor = source.lower() if gse == "GSE76039" else chars[0].lower()
        disease = (
            "ATC"
            if "anaplastic" in descriptor
            else (
                "PDTC"
                if "poorly" in descriptor
                else "PTC" if "papillary" in descriptor else "Normal"
            )
        )
        rows.append(
            {
                "sample": s,
                "title": title,
                "histology": disease,
                "characteristics": " | ".join(chars),
            }
        )
    pd.DataFrame(rows).to_csv(O / f"{gse}_metadata.csv", index=False)
    qc = {
        "dataset": gse,
        "samples": len(rows),
        "histology": dict(collections.Counter(r["histology"] for r in rows)),
        "raw_quantiles": quant,
        "transform": transform,
        "processed_probes": len(frame),
        "selected_probes": len(mapping),
        "genes_available": len(selected),
        "missing_planned_genes": sorted(set(GENES) - set(selected.index)),
        "data_processing": sorted(set(sum(meta["!Sample_data_processing"], []))),
        "pubmed_ids": sum(meta["!Series_pubmed_id"], []),
    }
    (O / f"{gse}_qc.json").write_text(json.dumps(qc, indent=2))
    print(qc, flush=True)


def sc_sample(member):
    """Aggregate annotated cells while retaining full-library denominators."""
    ann = pd.read_csv(
        D / "GSE193581_celltype_annotation.txt.gz",
        sep="\t",
        header=0,
        names=["cell", "sample", "celltype"],
    )
    amap = ann.set_index("cell")["celltype"].to_dict()
    sample = member.split("_")[1]
    source_sample = sample
    if sample == "ATC18":
        sample = "ATC18T"
    with tarfile.open(D / "GSE193581_RAW.tar") as tar, gzip.open(
        tar.extractfile(member), "rt"
    ) as f:
        cells = f.readline().strip().split("\t")
        cells = [x.strip('"') for x in cells]
        if source_sample == "ATC18":
            assert all(c.startswith("ATC18_") for c in cells)
            cells = ["ATC18T_" + c.split("_", 1)[1] for c in cells]
        assert len(cells) == len(set(cells))
        # Matrix prefix ATC18_ is mapped one-to-one to annotation prefix ATC18T_.
        selected = [i for i, c in enumerate(cells) if c in amap]
        missing = set(ann.loc[ann["sample"] == sample, "cell"]) - set(cells)
        assert not missing, (sample, "missing annotated barcodes", len(missing))
        assert len(selected) > 0
        ids = [cells[i] for i in selected]
        types = [amap[x] for x in ids]
        cats = sorted(set(types))
        group = np.array([cats.index(t) for t in types])
        lib = np.zeros(len(ids), dtype=np.int64)
        ngenes = np.zeros(len(ids), dtype=np.int32)
        mito = np.zeros(len(ids), dtype=np.int64)
        counts = {}
        genes_seen = set()
        nrows = 0
        for line in f:
            gene, values = line.split("\t", 1)
            gene = gene.strip('"')
            assert gene not in genes_seen, (sample, gene)
            genes_seen.add(gene)
            vals = np.fromstring(values, sep="\t", dtype=np.int64)
            assert len(vals) == len(cells), (member, gene, len(vals), len(cells))
            vals = vals[selected]
            assert (vals >= 0).all()
            lib += vals
            ngenes += vals > 0
            nrows += 1
            if gene.startswith("MT-"):
                mito += vals
            if gene in GENES:
                counts[gene] = vals
    assert (lib > 0).all()
    # Save only selected gene counts; all genes contribute to denominator.
    per_cell = pd.DataFrame(
        {
            "cell": ids,
            "sample": sample,
            "celltype": types,
            "library_UMI": lib,
            "detected_genes": ngenes,
            "mitochondrial_fraction": mito / lib,
        }
    )
    for gene in GENES:
        per_cell[gene] = counts.get(gene, np.zeros(len(ids), dtype=np.int64))
    per_cell.to_csv(
        O / f"{sample}_selected_cell_counts.csv.gz", index=False, compression="gzip"
    )
    groups = []
    for c in cats:
        mask = np.array(types) == c
        r = {
            "sample": sample,
            "celltype": c,
            "n_cells": int(mask.sum()),
            "library_UMI": int(lib[mask].sum()),
        }
        r.update(
            {
                g: int(counts.get(g, np.zeros(len(ids), dtype=np.int64))[mask].sum())
                for g in GENES
            }
        )
        groups.append(r)
    # All epithelial is a sensitivity population; no marker-based reclassification.
    mask = np.isin(types, ["Malignant cell", "Epithelial cell"])
    if mask.any():
        r = {
            "sample": sample,
            "celltype": "All epithelial sensitivity",
            "n_cells": int(mask.sum()),
            "library_UMI": int(lib[mask].sum()),
        }
        r.update(
            {
                g: int(counts.get(g, np.zeros(len(ids), dtype=np.int64))[mask].sum())
                for g in GENES
            }
        )
        groups.append(r)
    qc = {
        "sample": sample,
        "source_sample": source_sample,
        "raw_cells": len(cells),
        "annotated_cells": len(ids),
        "gene_rows": nrows,
        "median_UMI": float(np.median(lib)),
        "median_detected_genes": float(np.median(ngenes)),
        "median_mito_fraction": float(np.median(mito / lib)),
        "missing_planned_genes": sorted(set(GENES) - genes_seen),
        "counts_by_annotation": dict(collections.Counter(types)),
    }
    print(sample, len(ids), "cells", flush=True)
    return groups, qc


if __name__ == "__main__":
    required_inputs = [
        "GPL570.annot.gz",
        "GSE193581_celltype_annotation.txt.gz",
        "GSE193581_RAW.tar",
    ]
    required_inputs.extend(
        f"{gse}_series_matrix.txt.gz" for gse in ["GSE33630", "GSE65144", "GSE76039"]
    )
    missing_inputs = [name for name in required_inputs if not (D / name).is_file()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing raw inputs; run download_data.py: " + ", ".join(missing_inputs)
        )
    O.mkdir(exist_ok=True)
    (O / "modules.json").write_text(json.dumps(MODULES, indent=2), encoding="utf-8")
    for gse in ["GSE33630", "GSE65144", "GSE76039"]:
        bulk(gse)
    with tarfile.open(D / "GSE193581_RAW.tar") as tar:
        members = [m.name for m in tar.getmembers() if m.name.endswith("_UMI.txt.gz")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(sc_sample, members))
    rows = [r for groups, qc in results for r in groups]
    qc = [qc for groups, qc in results]
    pd.DataFrame(rows).to_csv(O / "GSE193581_pseudobulk_counts.csv", index=False)
    (O / "GSE193581_qc.json").write_text(json.dumps(qc, indent=2))
    print("Complete", len(rows), "sample-compartment profiles")
