"""Self-collected TikTok set: analysis sample, account-relative label R-acc, R-smp inputs and CV folds.

Specification: reports/analysis_plan_tiktok_self.md section 3 (R-acc), 3.2 (R-smp), 4.1 (folds).
This file IS the label specification (plan S-2): constants below are pre-registered.

R-acc for analysis video i of account a:
  1. reference set of a: every listed post of a in TIKTOK_WINDOW, duration <= the account cap (missing
     duration kept: the cap cannot be checked; count printed by `check`), age >= MIN_AGE_DAYS at listing.
     Photo posts and pinned videos cannot be told apart in the listing and stay in (Long 2026-12-05).
     Accounts with < MIN_REF reference posts are excluded and reported.
  2. local centre m_i: median log10(views) of the N_LOCAL reference posts nearest to i in post time,
     i itself excluded (centred window, shifted at the edges; all other posts when fewer than N_LOCAL).
  3. account spread s_a = max(1.4826 * MAD_j(log10 v_j - m_j), SCALE_FLOOR) over the reference set (S-3, S-4).
  4. d_i = (log10 v_i - m_i) / s_a.
  5. AccLabeler, fit on the training part of a fold: d ~ B-spline(log duration) + B-spline(log age)
     (cubic, 3 knots at min/median/max of the training fold, linear extrapolation; no dispersion model:
     residual / its training SD) -> z_acc. Label = z_acc >= training (1 - TOP) quantile.
     Train rows of fold k get z/label from the labeler fit on fold k's training part (`fold_labels`);
     test rows likewise -> out-of-fold for test (`oof_acc`).
Subset sensitivities: d is computed on the full reference set and kept; the labeler and threshold are refit
on the subset inside each fold; fold column fold_s42 is kept (plan section 6).

Views are read only by `load_listing(with_views=True)` / `account_deviation`; sample and folds never read them.

    python -m src.labeling.acc_label folds            # DS_LABELS/folds.parquet + sha256 (no views read)
    python -m src.labeling.acc_label check            # structural counts for the plan (no views read)
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import argparse
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer

from src.extract.common import (DATASET, DS_LABELS, RAW, TIKTOK_WINDOW, duration_cap,
                                load_tiktok_posts, read_jsonl)

if DATASET != "tiktok_self":
    raise SystemExit("acc_label is for SVV_DATASET=tiktok_self")

# ------------------------------------------------------------------ pre-registered constants
MIN_AGE_DAYS = 30
N_LOCAL = 30            # neighbours for the local centre (15 before, 15 after)
NEIGHBOUR_DAYS = 45     # sensitivity N-13: neighbours = reference posts within +-45 days instead
MIN_REF = 12            # smallest reference set seen (2026-12-05: min 12, 15 accounts < 31); below -> excluded + reported
MIN_VIDEOS_WITHIN = 5   # sensitivity 10c: accounts with fewer analysis videos are excluded
SCALE_FLOOR = 0.10      # log10 units (~26 %), fixed before labels (S-3)
MAD_K = 1.4826
TOP = 0.20
N_FOLDS = 5
FOLD_SEEDS = (42, 43, 44, 45, 46)   # 42 = main split; 43-46 = repeat (N-7)
ORIGIN = pd.Timestamp(TIKTOK_WINDOW[0], tz="UTC")   # post_day origin (R-smp, as SMP's fixed origin)
# S-6: the hashtag family used to find accounts. The exact tags (#transition_trend, #montage) are in only
# 6 captions (1 account, counted 2026-12-05 before any label), so the family #transition* / #montage* is used.
SEED_TAGS = re.compile(r"#(?:transition|montage)\w*", re.I)
REUPLOAD_NOTE = re.compile(r"re-upload|aggregator", re.I)        # sensitivity 8 (with followers < 1,000)
FOLDS_FILE = DS_LABELS / "folds.parquet"
SPLINE = dict(n_knots=3, degree=3, knots="quantile", extrapolation="linear")
CONTROLS = {"with_duration": ["log_duration", "log_age"], "no_duration": ["log_age"]}


# ------------------------------------------------------------------ inputs (no views)
def window_ts() -> tuple[float, float]:
    lo = pd.Timestamp(TIKTOK_WINDOW[0], tz="UTC").timestamp()
    hi = (pd.Timestamp(TIKTOK_WINDOW[1], tz="UTC") + pd.Timedelta(days=1)).timestamp()
    return lo, hi


def load_accounts() -> pd.DataFrame:
    a = pd.read_csv(RAW / "accounts.csv", dtype=str, keep_default_na=False)
    a["followers"] = pd.to_numeric(a["followers"], errors="coerce")
    return a.set_index("handle")


def load_listing(with_views: bool = False) -> pd.DataFrame:
    """Every listed post of every account (lists/*.jsonl). Views only when asked."""
    cols = ["id", "timestamp", "duration", "collected_at", "description"] + (["view_count"] if with_views else [])
    rows = []
    for p in sorted((RAW / "lists").glob("*.jsonl")):
        for r in read_jsonl(p):
            rows.append({"handle": p.stem, **{c: r.get(c) for c in cols}})
    df = pd.DataFrame(rows)
    df["id"] = df["id"].astype(str)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["age_days"] = (pd.to_datetime(df["collected_at"], utc=True)
                      - pd.to_datetime(df["timestamp"], unit="s", utc=True)).dt.total_seconds() / 86400
    return df


def reference_set(listing: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    lo, hi = window_ts()
    cap = duration_cap(listing["handle"].map(acc["long_topic"]))
    keep = ((listing["timestamp"] >= lo) & (listing["timestamp"] < hi) & (listing["age_days"] >= MIN_AGE_DAYS)
            & (listing["duration"].isna() | (listing["duration"] <= cap)))
    return listing[keep].reset_index(drop=True)


def analysis_sample() -> pd.DataFrame:
    """The 2,812 in-frame videos with controls and sensitivity flags (same in_frame rule as the data check).
    Pinned videos cannot be identified and are kept (Long 2026-12-05, plan section 10)."""
    acc = load_accounts()
    listing = load_listing().set_index("id")
    posts = load_tiktok_posts()
    posts["id"] = posts["pid"].str[2:]
    sample = pd.read_csv(RAW / "sample.csv", dtype=str)[["id", "stratum"]]
    d = posts.merge(sample, on="id", how="left", validate="1:1")
    d["ts"] = pd.to_numeric(d["post_time"], errors="coerce").fillna(d["id"].map(listing["timestamp"]))
    d["duration_s"] = pd.to_numeric(d["meta_duration_s"], errors="coerce").fillna(d["id"].map(listing["duration"]))
    d["collected_at"] = d["id"].map(listing["collected_at"])
    cap = duration_cap(d["handle"].map(acc["long_topic"]))
    d = d[~d["is_missing"] & ~d["is_photo_post"] & d["duration_s"].notna() & (d["duration_s"] <= cap)].copy()
    d["age_days"] = (pd.to_datetime(d["collected_at"], utc=True)
                     - pd.to_datetime(d["ts"], unit="s", utc=True)).dt.total_seconds() / 86400
    a = acc.loc[d["handle"]]
    d["followers"] = a["followers"].to_numpy()
    d["log_followers"] = np.log10(d["followers"] + 1)
    d["log_duration"] = np.log(d["duration_s"])
    d["log_age"] = np.log(d["age_days"])
    d["post_day"] = (pd.to_datetime(d["ts"], unit="s", utc=True) - ORIGIN).dt.total_seconds() / 86400
    for c in ["entry_route", "entry_hashtag", "tier", "note"]:
        d[c] = a[c].to_numpy()
    d["is_seed_tag"] = d["post_description"].fillna("").str.contains(SEED_TAGS)
    d["flag_reupload"] = d["note"].str.contains(REUPLOAD_NOTE) | (d["followers"] < 1000)
    d["over_90s"] = d["duration_s"] > 90
    d["uid"] = d["handle"]   # group column shared with the SMP model code
    return d.drop(columns=["note"]).sort_values("pid").reset_index(drop=True)


# ------------------------------------------------------------------ folds
def make_folds(sample: pd.DataFrame) -> pd.DataFrame:
    out = sample[["pid", "handle"]].copy()
    for s in FOLD_SEEDS:
        out[f"fold_s{s}"] = -1
        for k, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=s)
                                    .split(out, groups=out["handle"])):
            out.loc[out.index[te], f"fold_s{s}"] = k
    return out


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ views -> account deviation d
def round_unit(v: np.ndarray) -> np.ndarray:
    """TikTok display rounding seen in the listing (2026-12-05): exact < 10k, hundreds to 1M, 100k above."""
    v = np.asarray(v, float)
    return np.where(v < 1e4, 0.0, np.where(v < 1e6, 100.0, 1e5))


def jitter_views(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw for the rounding sensitivity: uniform on [v - u/2, v + u) (covers rounding and truncation)."""
    u = round_unit(v)
    return np.asarray(v, float) + rng.uniform(-0.5, 1.0, len(u)) * u


def _centre(ts_ref: np.ndarray, y_ref: np.ndarray, ts: float, exclude: int | None, by_days: bool) -> float:
    """Median of y over the neighbours of time ts; ts_ref sorted; exclude = index of the post itself."""
    keep = np.ones(len(ts_ref), bool)
    if exclude is not None:
        keep[exclude] = False
    t, y = ts_ref[keep], y_ref[keep]
    if by_days:
        sel = np.abs(t - ts) <= NEIGHBOUR_DAYS * 86400
        return float(np.median(y[sel])) if sel.any() else np.nan
    k = min(N_LOCAL, len(t))
    start = int(np.clip(np.searchsorted(t, ts) - N_LOCAL // 2, 0, len(t) - k))
    return float(np.median(y[start:start + k]))


def account_deviation(sample: pd.DataFrame, ref: pd.DataFrame, views: pd.Series, centre: str = "local",
                      scale: bool = True, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """d_i, m_i, s_a for every analysis video. views: listing view_count indexed by post id.

    centre: "local" (main, N_LOCAL nearest) | "days45" (sensitivity 10d) | "window" (all posts, sensitivity 10a).
    scale=False: d = log10 v - m (sensitivity 10b). rng: jitter rounded views (sensitivity 12).
    Accounts with < MIN_REF reference posts (or none) are left out; their handles are in .attrs["excluded"].
    days45: videos without a neighbour get d = NaN (dropped by fold_labels / oof_acc)."""
    v = views.astype(float)
    if rng is not None:
        v = pd.Series(jitter_views(v.to_numpy(), rng), index=v.index)
    n_ref = ref.groupby("handle").size()
    excluded = sorted(h for h in sample["handle"].unique() if n_ref.get(h, 0) < MIN_REF)
    out = []
    for h, r in ref.groupby("handle"):
        s = sample[sample["handle"] == h]
        if s.empty or h in excluded:
            continue
        r = r.sort_values("timestamp")
        ts, ids = r["timestamp"].to_numpy(float), r["id"].to_numpy()
        y = np.log10(v.loc[ids].to_numpy())
        pos = {x: i for i, x in enumerate(ids)}
        if centre == "window":
            m_ref = np.array([np.median(np.delete(y, j)) for j in range(len(y))])
        else:
            m_ref = np.array([_centre(ts, y, ts[j], j, centre == "days45") for j in range(len(y))])
        e = y - m_ref
        e = e[~np.isnan(e)]
        s_a = max(MAD_K * np.median(np.abs(e - np.median(e))), SCALE_FLOOR) if scale else 1.0
        for row in s.itertuples():
            j = pos.get(row.id)
            if centre == "window":
                m = float(np.median(np.delete(y, j))) if j is not None else float(np.median(y))
            else:
                m = _centre(ts, y, row.ts, j, centre == "days45")
            yi = np.log10(v.loc[row.id])
            out.append({"pid": row.pid, "n_ref": len(r), "m": m, "s_a": s_a, "log_views": yi, "d": (yi - m) / s_a})
    res = pd.DataFrame(out)
    res.attrs["excluded"] = excluded
    return res


# ------------------------------------------------------------------ labeler (fit inside a fold)
class AccLabeler:
    """d ~ spline(log duration) + spline(log age), fit on a training fold; z = residual / training SD."""

    def __init__(self, controls: str = "with_duration", top: float = TOP):
        self.cols, self.top = CONTROLS[controls], top

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        parts = [self.splines_[c].transform(df[[c]].to_numpy(float)) for c in self.cols]
        # each B-spline basis sums to 1: drop one column of every basis after the first (one intercept)
        return np.column_stack([parts[0], *[p[:, 1:] for p in parts[1:]]])

    def fit(self, df: pd.DataFrame, d: np.ndarray) -> "AccLabeler":
        self.splines_ = {c: SplineTransformer(**SPLINE).fit(df[[c]].to_numpy(float)) for c in self.cols}
        x = self._x(df)
        self.beta_ = np.linalg.lstsq(x, d, rcond=None)[0]
        resid = d - x @ self.beta_
        self.sd_ = float(resid.std())
        self.threshold_ = float(np.quantile(resid / self.sd_, 1 - self.top))
        return self

    def residual(self, df: pd.DataFrame, d: np.ndarray) -> np.ndarray:
        return (d - self._x(df) @ self.beta_) / self.sd_

    def label(self, df: pd.DataFrame, d: np.ndarray) -> np.ndarray:
        return (self.residual(df, d) >= self.threshold_).astype(int)


def fold_labels(df: pd.DataFrame, k: int, fold_col: str = "fold_s42", controls: str = "with_duration",
                top: float = TOP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """z_acc and label for the train rows and the test rows of fold k, both from the labeler fit on
    fold k's training part (as SMP's h1_ablation). Rows with d = NaN (days45) are dropped first.
    df = analysis subset (subset sensitivities: refit on the subset, same fold column)."""
    ok = df["d"].notna()
    tr, te = ok & (df[fold_col] != k), ok & (df[fold_col] == k)
    lab = AccLabeler(controls, top).fit(df[tr], df.loc[tr, "d"].to_numpy(float))
    out = []
    for m in (tr, te):
        z = lab.residual(df[m], df.loc[m, "d"].to_numpy(float))
        out.append(pd.DataFrame({"z_acc": z, "label": (z >= lab.threshold_).astype(int)}, index=df.index[m]))
    return out[0], out[1]


def oof_acc(df: pd.DataFrame, fold_col: str = "fold_s42", controls: str = "with_duration", top: float = TOP) -> pd.DataFrame:
    """Out-of-fold z_acc and label: each fold scored by a labeler fit on the other folds (NaN d -> NaN)."""
    res = pd.DataFrame(index=df.index, columns=["z_acc", "label"], dtype=float)
    for k in range(N_FOLDS):
        _, te = fold_labels(df, k, fold_col, controls, top)
        res.loc[te.index, ["z_acc", "label"]] = te[["z_acc", "label"]].to_numpy(float)
    return res


def within_account_top(df: pd.DataFrame, z: pd.Series, top: float = TOP) -> pd.Series:
    """Sensitivity 10c / S-5 alternative: label = the ceil(top * n_a) highest z of each account (ties by pid order).
    Accounts with < MIN_VIDEOS_WITHIN videos (non-missing z) -> NaN. A whole account sits in one fold, so
    ranking within the account uses no other fold's data."""
    t = pd.DataFrame({"handle": df["handle"], "pid": df["pid"], "z": z}).dropna(subset=["z"])
    out = pd.Series(np.nan, index=df.index)
    for _, g in t.groupby("handle"):
        if len(g) < MIN_VIDEOS_WITHIN:
            continue
        g = g.sort_values("pid")
        r = g["z"].rank(method="first", ascending=False)
        out.loc[g.index] = (r <= np.ceil(top * len(g))).astype(float)
    return out


TRIGGER_TOP_ACCOUNTS = 0.10   # T1: the top 10 % of accounts by positive count (ceil) ...
TRIGGER_T1_SHARE = 0.40       # ... hold > 40 % of all positive labels
TRIGGER_T2_RANGE = (0.10, 0.30)   # T2: positive rate of a quintile of s_a (by account) outside this range


def label_triggers(df: pd.DataFrame, label: pd.Series) -> dict:
    """S-5 triggers on the main OOF R-acc label (plan section 5.2). df needs handle, pid, s_a.

    T2 quintiles are over accounts (one s_a each), ranked with rank(method="first") in handle order, so ties
    at the floor get a fixed split; the rate is over the videos of the accounts in each quintile."""
    t = pd.DataFrame({"handle": df["handle"], "s_a": df["s_a"], "y": label}).dropna(subset=["y"])
    pos = t.groupby("handle")["y"].sum().sort_values(ascending=False, kind="stable")
    k = int(np.ceil(TRIGGER_TOP_ACCOUNTS * len(pos)))
    t1_share = float(pos.iloc[:k].sum() / max(pos.sum(), 1))
    acc_s = t.groupby("handle")["s_a"].first().sort_index()
    q = pd.qcut(acc_s.rank(method="first"), 5, labels=False)
    rates = t.assign(q=t["handle"].map(q)).groupby("q")["y"].mean()
    lo, hi = TRIGGER_T2_RANGE
    return {"t1_top_accounts": k, "t1_share": t1_share, "t1": t1_share > TRIGGER_T1_SHARE,
            "t2_rates": rates.round(4).to_dict(), "t2": bool(((rates < lo) | (rates > hi)).any())}


# ------------------------------------------------------------------ commands
def cmd_folds(_) -> None:
    s = analysis_sample()
    f = make_folds(s)
    DS_LABELS.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FOLDS_FILE, index=False)
    sizes = f.groupby("fold_s42").agg(videos=("pid", "size"), accounts=("handle", "nunique"))
    print(f"{len(f):,} videos / {f['handle'].nunique()} accounts -> {FOLDS_FILE}")
    print(sizes.to_string())
    print("sha256", sha256(FOLDS_FILE))


def cmd_check(_) -> None:
    """Counts the plan needs (sample, reference sizes, sensitivity subsets). Reads no views."""
    s = analysis_sample()
    acc = load_accounts()
    ref = reference_set(load_listing(), acc)
    ref = ref[ref["handle"].isin(s["handle"].unique())]
    print(f"reference posts of the analysis accounts: {len(ref):,}")
    n_ref = ref.groupby("handle").size().reindex(s["handle"].unique()).fillna(0)
    print(f"sample {len(s):,} videos / {s['handle'].nunique()} accounts; reference sets: min {n_ref.min():.0f}, "
          f"median {n_ref.median():.0f}, < {N_LOCAL + 1}: {(n_ref < N_LOCAL + 1).sum()}, < {MIN_REF}: {(n_ref < MIN_REF).sum()}")
    print(f"reference posts with missing duration: {int(ref['duration'].isna().sum())}")
    subsets = {
        "main": s.index == s.index,
        "s1 only": s["stratum"] == "s1",
        "no pilot": s["entry_route"] != "pilot",
        "no hashtag_edit accounts": s["entry_route"] != "hashtag_edit",
        "a_users only": s["entry_route"] == "a_users",
        "no known accounts": s["entry_route"] != "known",
        "no seed-tag videos (S-6)": ~s["is_seed_tag"],
        "no re-upload/<1k accounts": ~s["flag_reupload"],
        "<= 90 s only": ~s["over_90s"],
    }
    for k, m in subsets.items():
        print(f"  {k:28s} {int(m.sum()):5,} videos / {s.loc[m, 'handle'].nunique():3d} accounts")
    print("entry_route:", s.groupby("entry_route")["handle"].nunique().to_dict())
    print("market:", s["market"].value_counts().to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("folds", cmd_folds), ("check", cmd_check)]:
        sub.add_parser(name).set_defaults(fn=fn)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
