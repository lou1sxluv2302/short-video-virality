"""Null calibration of the holdout H1 test (critic request before lock 2, 2026-12-05). Never reads holdout popularity.

Uses the frozen holdout predictions (data/results/p3_holdout_pred_frozen.parquet, from p3_holdout --dryrun) and,
for each of N_SEEDS seeds, fake z values drawn with replacement from the dev z of the dev-fitted labeler
(independent of the features), labels = z >= dev threshold, dAUC(all - baseline), both duration variants.
Expected: mean |dAUC| < 0.006, SD ~ 0.04, mean baseline AUC ~ 0.5. For the first N_BOOT_SEEDS seeds a paired user
bootstrap (2,000, the same code as p3_holdout) gives the share "replicated" (expected <= ~3%) and the CI coverage
of 0 (expected ~95%).

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.p3_null_calibration
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.extract.common import RESULTS, SEED
from src.labeling.expected_label import load_split
from src.model.features import TABLE
from src.model.label_source import SMP, smp_dev
from src.model.p3_holdout import PRED_FROZEN, VARIANTS, boot_auc_delta, verdict_code

N_SEEDS = 500
N_BOOT_SEEDS = 200
OUT = RESULTS / "dryrun"


def main() -> None:
    frozen = pd.read_parquet(PRED_FROZEN)
    split = load_split().set_index("pid")
    users = split.loc[frozen["pid"], "uid"].to_numpy()
    dev = smp_dev(pd.read_parquet(TABLE))
    y_dev = dev["popularity"].to_numpy(float)
    rows = []
    for v in VARIANTS:
        lab = SMP.labeler(v).fit(dev, y_dev)
        z_dev = lab.residual(dev, y_dev)
        a, b = frozen[f"pred_{v}__all"].to_numpy(), frozen[f"pred_{v}__baseline"].to_numpy()
        for i in range(N_SEEDS):
            rng = np.random.default_rng(SEED + i)
            yl = (rng.choice(z_dev, len(frozen), replace=True) >= lab.threshold_).astype(int)
            row = {"variant": v, "seed": SEED + i, "n_pos": int(yl.sum()), "auc_baseline": roc_auc_score(yl, b),
                   "auc_all": roc_auc_score(yl, a)}
            row["delta"] = row["auc_all"] - row["auc_baseline"]
            if i < N_BOOT_SEEDS:
                d = boot_auc_delta(yl, a, b, users)
                row.update({"ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"], "verdict": verdict_code(d["delta"], d["ci_lo"], d["ci_hi"])})
            rows.append(row)
        print(f"[{v}] done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "null_calibration.csv", index=False)
    summ = {}
    for v, g in df.groupby("variant"):
        bt = g.dropna(subset=["ci_lo"])
        summ[v] = {"n_seeds": len(g), "mean_delta": g["delta"].mean(), "mean_abs_delta": g["delta"].abs().mean(),
                   "sd_delta": g["delta"].std(), "mean_auc_baseline": g["auc_baseline"].mean(),
                   "mean_auc_all": g["auc_all"].mean(), "mean_pos_rate": (g["n_pos"] / len(frozen)).mean(),
                   "n_boot_seeds": len(bt), "share_replicated": (bt["verdict"] == "replicated").mean(),
                   "share_ci_excludes_0_low": (bt["ci_lo"] > 0).mean(), "share_ci_excludes_0_high": (bt["ci_hi"] < 0).mean(),
                   "share_ci_contains_0": ((bt["ci_lo"] <= 0) & (bt["ci_hi"] >= 0)).mean()}
    (OUT / "null_calibration.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    for v, s in summ.items():
        print(v, {k: round(x, 4) for k, x in s.items()})


if __name__ == "__main__":
    main()
