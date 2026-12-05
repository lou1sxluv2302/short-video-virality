"""Label source of the model stage (plan N-9): outcome, labeler, model controls, folds and groups for H1/H2.

* SMP: `popularity` + ExpectedLabeler (reports/p2_expected_label.md, p3_h1.md, p3_h2.md).
* Self-collected TikTok (`tiktok_sources`): R-acc = AccLabeler on the account deviation `d`;
  R-smp = ExpectedLabeler on `log_views` = log10(views) (CONTEXT.md; analysis plan sections 3, 3.2).

A labeler is built per variant and fit on the training folds only: `Labeler(variant).fit(df, y)`, then
`.label(df, y)` / `.residual(df, y)`. Repeat splits (fold_s43..fold_s46) = `dataclasses.replace(src, fold=...)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from src.extract.common import SEED
from src.labeling.expected_label import N_FOLDS, ExpectedLabeler, load_base


@dataclass(frozen=True)
class LabelSource:
    target: str                        # outcome column the labeler models
    labeler: Callable[[str], Any]      # variant -> unfitted labeler
    controls: dict[str, list[str]]     # variant -> control features given to the models
    fold: str = "fold"
    group: str = "uid"                 # cluster for CV and bootstrap (TikTok: uid = handle)

    def folds(self, dev: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """(train, test) row masks of each fold."""
        for k in range(N_FOLDS):
            yield (dev[self.fold] != k).to_numpy(), (dev[self.fold] == k).to_numpy()

    def oof_gap(self, dev: pd.DataFrame, variant: str) -> np.ndarray:
        """Out-of-fold standardized expectation gap: each fold scored by a labeler fit on the other folds."""
        y = dev[self.target].to_numpy(float)
        z = np.full(len(dev), np.nan)
        for tr, te in self.folds(dev):
            z[te] = self.labeler(variant).fit(dev[tr], y[tr]).residual(dev[te], y[te])
        return z


SMP = LabelSource("popularity", ExpectedLabeler, {"with_duration": ["log_followers", "post_day", "log_duration"],
                                                  "no_duration": ["log_followers", "post_day"]})


def tiktok_sources(fold: str = f"fold_s{SEED}") -> dict[str, LabelSource]:
    """R-acc and R-smp for SVV_DATASET=tiktok_self (acc_label refuses to import under SMP)."""
    from src.labeling.acc_label import AccLabeler
    return {"r_acc": LabelSource("d", AccLabeler, {"with_duration": ["log_followers", "log_duration", "log_age"],
                                                   "no_duration": ["log_followers", "log_age"]}, fold),
            "r_smp": LabelSource("log_views", ExpectedLabeler, SMP.controls, fold)}


def smp_dev(table: pd.DataFrame) -> pd.DataFrame:
    """SMP dev rows of the model table with `popularity` (the holdout is never read)."""
    pop = load_base(with_label=True)[["pid", "popularity"]]
    return table[table["split"] == "dev"].merge(pop, on="pid", how="left").reset_index(drop=True)
