"""Cluster bootstrap by user, shared by the H1 and H2 analyses (PLAN.md 1: CIs resample users, not posts)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.extract.common import SEED

N_BOOT = 2000


def user_bootstrap(users, stat: Callable[[np.ndarray], float | None], n: int = N_BOOT) -> np.ndarray:
    """Draw users with replacement n times and return stat(row indices of the drawn users) for each draw.

    A fresh RNG (seed 42) per call, so every statistic sees the same resamples. stat may return None to
    skip a draw (the draw still consumes the RNG, as in the original H1 code)."""
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(users)
    members = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_numpy()
    out = []
    for _ in range(n):
        v = stat(np.concatenate(members[rng.integers(0, len(uniq), len(uniq))]))
        if v is not None:
            out.append(v)
    return np.asarray(out)


def ci95(values) -> tuple[float, float]:
    lo, hi = np.quantile(values, [0.025, 0.975])
    return lo, hi
