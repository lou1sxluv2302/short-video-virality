"""Practical ranges - post-hoc descriptive check of the raw beat_cut_R region (NOT pre-registered).

Raw beat_cut_R depends on the number of cuts (src/extract/av_sync_features.py docstring): few cuts inflate R.
The critic asked whether the "low raw R" region of reports/practical_ranges.md is a cut-count effect. This script
tabulates the positive rate of the SMP dev label (data/results/h1_oof.parquet, variant with_duration) by quintile of
  * beat_cut_R_excess (R minus its mean under random cut sets: corrects for the cut count),
  * n_cuts,
  * raw beat_cut_R (for reference, with the median n_cuts per quintile),
on posts with >= 3 cuts (has_cuts == 1), with a cluster-bootstrap CI by user (2,000 draws, seed 42).
Descriptive only: no test, no threshold, decided after the real results (appendix 2 of the plan appendix).

Reads features from data/features/model_table.parquet (dev rows only) and labels from h1_oof.parquet (dev OOF);
the holdout is never read. Outputs (gitignored, SMP derivative): data/results/pr_posthoc_*.csv + pr_posthoc_meta.json.

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.explain.pr_posthoc
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model import pr_common as C
from src.model.features import TABLE

OUT = C.SMP_RES
N_Q = 5


def rate_ci(y: np.ndarray, codes: np.ndarray, counts: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    s = C.group_sums(codes, counts.shape[1], np.column_stack([mask, y * mask]).astype(float))
    t = counts @ s
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = C.ci_from(t[:, 1] / t[:, 0])
    return float(y[mask].mean()), lo, hi


def by_quintile(d: pd.DataFrame, f: str, codes: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
    q = pd.qcut(d[f], N_Q, labels=False, duplicates="drop")
    y = d["label"].to_numpy(float)
    rows = []
    for k in sorted(q.unique()):
        m = (q == k).to_numpy()
        rate, lo, hi = rate_ci(y, codes, counts, m)
        lo_d, hi_d = C.rate_diff_ci(y, m, d["uid"].to_numpy())
        rows.append({"feature": f, "quintile": int(k) + 1, "x_min": float(d.loc[m, f].min()), "x_max": float(d.loc[m, f].max()),
                     "n": int(m.sum()), "users": int(d.loc[m, "uid"].nunique()), "rate": rate, "ci_lo": lo, "ci_hi": hi,
                     "diff_vs_rest": rate - float(y[~m].mean()), "diff_lo": lo_d, "diff_hi": hi_d,
                     "median_n_cuts": float(d.loc[m, "n_cuts"].median())})
    return pd.DataFrame(rows)


def main() -> None:
    table = pd.read_parquet(TABLE)
    dev = table[table["split"] == "dev"]                       # features only; no popularity column in the table
    oof = pd.read_parquet(C.H1_OOF)
    lab = oof[oof["variant"] == "with_duration"][["pid", "label"]]
    d = dev.merge(lab, on="pid", how="inner", validate="one_to_one")
    d = d[(d["has_cuts"] == 1) & d["beat_cut_R"].notna() & d["beat_cut_R_excess"].notna()].reset_index(drop=True)
    codes, counts = C.boot_counts(d["uid"].to_numpy())
    res = pd.concat([by_quintile(d, f, codes, counts) for f in ("beat_cut_R_excess", "n_cuts", "beat_cut_R")], ignore_index=True)
    for f, g in res.groupby("feature"):
        g.to_csv(OUT / f"pr_posthoc_{f}.csv", index=False)
    rho = d[["beat_cut_R", "beat_cut_R_excess", "n_cuts"]].corr(method="spearman")
    meta = {"finished": C.stamp(), "n_posts": int(len(d)), "n_users": int(d["uid"].nunique()), "base_rate": float(d["label"].mean()),
            "spearman_R_ncuts": float(rho.loc["beat_cut_R", "n_cuts"]),
            "spearman_Rexcess_ncuts": float(rho.loc["beat_cut_R_excess", "n_cuts"]),
            "spearman_R_Rexcess": float(rho.loc["beat_cut_R", "beat_cut_R_excess"]),
            "n_boot": int(counts.shape[0]), "seed": C.SEED, "label": "h1_oof.parquet variant with_duration",
            "h1_oof_sha256": C.sha256(C.H1_OOF), "table_sha256": C.sha256(TABLE), "preregistered": False}
    C.save_json(meta, OUT / "pr_posthoc_meta.json")
    print(res.to_string())
    print(meta)


if __name__ == "__main__":
    main()
