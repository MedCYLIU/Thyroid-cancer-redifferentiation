"""Compare complete-cohort and tumor-only standardization of bulk module genes."""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
BASE = HERE.parent

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

A = BASE / "analysis"
T = HERE / "tables"
T.mkdir(exist_ok=True)
M = json.loads((A / "modules.json").read_text())
E = ["TSHR", "MHC_II", "CIITA", "MHC_I"]
rows = []
for cohort in ["GSE33630", "GSE65144", "GSE76039"]:
    raw = pd.read_csv(A / f"{cohort}_expression.csv", index_col="sample")
    meta = pd.read_csv(A / f"{cohort}_metadata.csv", index_col="sample")
    ix = meta.index[meta.histology != "Normal"]
    tum = raw.loc[ix]
    allz = ((raw - raw.mean()) / raw.std(ddof=1)).loc[ix]
    tumz = (tum - tum.mean()) / tum.std(ddof=1)
    s0 = {m: allz[g].mean(axis=1) for m, g in M.items()}
    s1 = {m: tumz[g].mean(axis=1) for m, g in M.items()}
    for mode in ["Thyroid module only", "Both composite modules"]:
        for e in E:
            y0 = s0[e] if e in M else tum[e]
            y1 = s1[e] if mode == "Both composite modules" and e in M else y0
            r0 = float(spearmanr(s0["Thyroid_function"], y0).statistic)
            r1 = float(spearmanr(s1["Thyroid_function"], y1).statistic)
            rows.append(
                {
                    "cohort": cohort,
                    "n_tumors": len(ix),
                    "scaling_sensitivity": mode,
                    "endpoint": e,
                    "original_rho": r0,
                    "tumor_only_scaled_rho": r1,
                    "delta_rho": r1 - r0,
                }
            )
d = pd.DataFrame(rows)
d.to_csv(T / "bulk_tumor_only_scaling_diagnostic.csv", index=False)
largest = d.iloc[d.delta_rho.abs().argmax()]

checks = {
    "expected_rows": len(d) == 24,
    "GSE76039_unchanged": bool(
        np.allclose(d[d.cohort == "GSE76039"].delta_rho, 0, atol=1e-12)
    ),
}
out = {
    "status": "pass" if all(checks.values()) else "fail",
    "rows": len(d),
    "maximum_absolute_delta_rho": float(abs(largest.delta_rho)),
    "maximum_row": largest.to_dict(),
    "checks": checks,
}
(HERE / "tumor_only_scaling_diagnostic.json").write_text(
    json.dumps(out, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(out, indent=2))
if out["status"] != "pass":
    raise SystemExit("Tumor-only scaling checks failed.")
