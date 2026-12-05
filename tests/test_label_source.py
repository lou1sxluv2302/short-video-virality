"""LabelSource (src/model/label_source.py) on synthetic data. Run: python -m pytest tests -q"""
import dataclasses

import numpy as np
import pandas as pd

from src.labeling.expected_label import oof
from src.model.label_source import SMP


def synthetic(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"uid": rng.integers(0, 120, n), "log_followers": rng.uniform(2, 7, n),
                       "post_day": rng.uniform(0, 600, n), "log_duration": rng.uniform(1, 5, n)})
    df["popularity"] = 2 + 0.8 * df["log_followers"] - 0.3 * df["log_duration"] + rng.normal(0, 1, n)
    df["fold"] = df["uid"] % 5
    df["fold_s43"] = (df["uid"] // 5) % 5   # a different partition of users
    return df


def test_smp_oof_gap_equals_expected_label_oof():
    df = synthetic()
    for v in SMP.controls:
        assert np.array_equal(SMP.oof_gap(df, v), oof(df, v)["residual"].to_numpy(float))


def test_fold_column_is_a_parameter():
    df = synthetic()
    other = dataclasses.replace(SMP, fold="fold_s43")
    assert not np.allclose(other.oof_gap(df, "with_duration"), SMP.oof_gap(df, "with_duration"))
    assert all(te.sum() == (df["fold_s43"] == k).sum() for k, (_, te) in enumerate(other.folds(df)))
