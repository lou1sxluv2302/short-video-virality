"""Practical reference ranges (reports/practical_ranges_plan.md, lock 1 2026-12-05): shared pieces.

Exploratory extension after H1-H3. Two pipelines, never pooled:
  A - between-channel map on SMP dev (src/model/pr_smp.py; secondary check (a) on the SMP holdout labels
      already in data/results/p3_holdout_pred.parquet, column label_dev - popularity is never read again);
  B - within-channel guidance on the self-collected set (src/model/pr_self.py; also secondary check (b) of A).

This module holds what both pipelines use (plan sections 2, 4.2, 4.3, 5, 7):
  * feature lists, tempo reliability, value bins (fit once on SMP dev, applied unchanged to every set) and the
    fixed candidate regions of 4.2;
  * statistics: saturated logistic with cluster-robust Wald (closed form, equals statsmodels Logit
    cov_type="cluster"), Benjamini-Hochberg, account/user bootstrap counts (same resamples as
    bootstrap.user_bootstrap), fixed-effect OLS by per-account sums, within-account tertiles;
  * permutation helpers for the nulls, ALE (self-written, plan N10);
  * the lock check (blocks "KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 1/2" in PLAN.md section 7) and the report writer.

Pre-registered constants are below; readings of unclear points: reports/practical_ranges_plan_appendix.md, appendix 1.
Dataset-agnostic: nothing here imports src.model.features (which binds SVV_DATASET at import).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from src.extract.common import ROOT, SEED, md_table
from src.labeling.plan_lock import require_plan_lock, sha256
from src.model.bootstrap import N_BOOT

# ------------------------------------------------------------------ files and locks
PLAN_FILE = ROOT / "reports" / "practical_ranges_plan.md"
APPENDIX = ROOT / "reports" / "practical_ranges_plan_appendix.md"
REPORT = ROOT / "reports" / "practical_ranges.md"
# Lock blocks of this plan (PLAN.md section 7). Kept here, not in plan_lock.py: plan_lock.py is a specification
# file of the P3 lock 2 block, and editing it would break that recorded hash (appendix 1, reading R0).
PR_LOCK1 = re.compile(r"KẾ HOẠCH VÙNG THỰC HÀNH - KHOÁ 1[^\n]*sha256")
PR_LOCK2 = re.compile(PR_LOCK1.pattern.replace(" 1[", " 2["))
SMP_RES = ROOT / "data" / "results"
SELF_RES = ROOT / "data" / "results_tiktok_self"
BINS_FILE = SMP_RES / "pr_bins.json"          # SMP-derived (licence: derivative), gitignored; features only
H1_OOF = SMP_RES / "h1_oof.parquet"
HOLDOUT_PRED = SMP_RES / "p3_holdout_pred.parquet"


def out_dir(dataset: str, dryrun: bool):
    base = SMP_RES if dataset == "smp" else SELF_RES
    d = base / "dryrun_pr" if dryrun else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def pr_args(desc: str, extra=None) -> argparse.Namespace:
    """--plan-locked (real run: lock 1 + lock 2), --dryrun (permuted labels, lock 1 only), --report-only."""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--plan-locked", action="store_true", help="real run: verify PR lock 1 and lock 2 (PLAN.md 7)")
    ap.add_argument("--dryrun", action="store_true", help="permuted labels (seed 42), results in dryrun_pr/")
    ap.add_argument("--report-only", action="store_true", help="rewrite the report from result files")
    if extra:
        extra(ap)
    a = ap.parse_args()
    if getattr(a, "step0", False) or getattr(a, "bins", False):   # features / pseudo outcomes only (lock 1)
        require_plan_lock(block=PR_LOCK1)
        return a
    if not (a.plan_locked or a.dryrun):
        raise SystemExit("pass --plan-locked (real run, needs lock 1 + lock 2) or --dryrun")
    if a.plan_locked and a.dryrun:
        raise SystemExit("--plan-locked and --dryrun are exclusive")
    require_plan_lock(block=PR_LOCK1)
    if a.plan_locked and not a.report_only:
        require_plan_lock(block=PR_LOCK2)
    return a


# ------------------------------------------------------------------ features (plan section 2)
VISUAL = ["cut_rate", "shot_len_median", "motion_within_shot", "brightness_mean", "brightness_std", "contrast_mean",
          "saturation_mean", "face_frame_ratio", "face_area_ratio"]
AUDIO = ["rms_db_mean", "rms_db_std", "onset_rate", "percussive_ratio", "tempo_1", "tempo_strength"]
AV = ["beat_cut_R", "beat_cut_lag_ms", "cuts_per_beat", "onset_strength_at_cut", "av_xcorr_max", "av_xcorr_zero"]
DURATION = ["video_duration"]
MAIN = VISUAL + AUDIO + AV + DURATION                      # 22: main BH family
SECONDARY = ["speech_ratio", "words_per_min", "has_text", "text_area_ratio", "caption_chars", "caption_generic_tags"]
FEATURES = MAIN + SECONDARY                                # 28
DUR_LINKED = ["cut_rate", "shot_len_median", "words_per_min", "speech_ratio"]   # sensitivity with no-duration label
ZERO_BIN = ["cut_rate", "face_frame_ratio", "face_area_ratio", "speech_ratio", "text_area_ratio", "caption_generic_tags"]
BINARY = ["has_text"]
TAGS = "caption_generic_tags"
DISCRETE = "face_frame_ratio"
TEMPO = "tempo_1"
TEMPO_AMBIGUOUS = 0.9          # tempo_peak_ratio >= 0.9 = ambiguous (pilot convention, plan P5)
GROUP_OF = {**{f: "hình ảnh" for f in VISUAL}, **{f: "âm thanh" for f in AUDIO}, **{f: "đồng bộ A-V" for f in AV},
            "video_duration": "thời lượng", **{f: "phụ" for f in SECONDARY}}
PAIRS = [("cut_rate", "tempo_1"), ("cut_rate", "onset_rate"), ("shot_len_median", "tempo_1"),
         ("motion_within_shot", "onset_rate"), ("motion_within_shot", "rms_db_mean"),
         ("brightness_mean", "percussive_ratio"), ("cut_rate", "speech_ratio"), ("beat_cut_R", "tempo_strength")]
PAIR_FORMS = ["music_edit", "performance"]
FORMS5 = ["talk", "music_edit", "hands_on", "capture", "performance"]

# ------------------------------------------------------------------ pre-registered thresholds (plan 4-7)
D1 = 0.05                 # practical minimum, 5 percentage points
ALPHA = 0.05
FOLDS_SAME_MIN = 4        # criterion 4: same sign in >= 4/5 test folds
N_NULL = 200
N_POS_FEATS, N_POS_REPS = 5, 20
MIN_SIDE_N, MIN_SIDE_G = 30, 5          # N7: each side >= 30 videos and >= 5 accounts/users
MIN_INFO_ACC = 20                       # B: >= 20 informative accounts
MIN_TERTILE_N = 6                       # NS1: within-account tertiles need >= 6 videos with a value
MIN_CELL_FORM = 30                      # 4.3 by form: cell < 30 -> "không đủ"
FWER_TARGET, FWER_STOP = 0.05, 0.10
MDE_GRID = np.arange(2, 21) / 100       # 5.5: injected effect 2-20 points
MDE_SIMS = 200
POWER = 0.80
VERY_LOW_POWER = 2 * D1
N_ALE_GRID = 20
N_ALE2D_GRID = 10


def tempo_reliable(df: pd.DataFrame) -> np.ndarray:
    return ((df["n_tempo_candidates"] == 1) | (df["tempo_peak_ratio"] < TEMPO_AMBIGUOUS)).to_numpy()


def valid(df: pd.DataFrame, f: str) -> np.ndarray:
    """Rows that enter the comparisons of feature f: value present; A-V only with >= 3 cuts (has_cuts);
    tempo_1 only when the tempo is reliable."""
    m = df[f].notna().to_numpy().copy()
    if f in AV:
        m &= (df["has_cuts"] == 1).to_numpy()
    if f == TEMPO:
        m &= tempo_reliable(df)
    return m


# ------------------------------------------------------------------ bins (plan 2, P2, NS6)
MISSING, NOCUT, UNRELIABLE = -1, -2, -3


def make_bins(dev: pd.DataFrame) -> dict:
    """Bin edges per feature from SMP dev (valid rows). Right-closed: bin k = (e_{k-1}, e_k]. Duplicate edges are merged
    and an edge equal to the maximum is dropped (it would leave an empty top bin; appendix 1, R4)."""
    out = {}
    for f in FEATURES:
        x = dev.loc[valid(dev, f), f].to_numpy(float)
        if f in BINARY:
            b = {"kind": "binary", "edges": []}
        elif f == TAGS:
            b = {"kind": "tags", "edges": [0.0, 1.0, 2.0]}          # 0 / 1 / 2 / >= 3
        elif f in ZERO_BIN:
            nz = x[x != 0]
            q = np.quantile(nz, [0.2, 0.4, 0.6, 0.8])
            if f == DISCRETE:
                vals = np.unique(nz)
                q = [float(vals[vals >= v].min()) for v in q]
            b = {"kind": "zero", "edges": sorted({float(v) for v in q if v < nz.max()})}
        else:
            b = {"kind": "q5", "edges": sorted({float(v) for v in np.quantile(x, [0.2, 0.4, 0.6, 0.8]) if v < x.max()})}
        t = np.quantile(x, [1 / 3, 2 / 3])
        b["tertiles"] = [float(t[0]), float(t[1])]
        b["n_dev_valid"] = int(len(x))
        out[f] = b
    return out


def n_value_bins(b: dict) -> int:
    """Number of non-zero value bins (q5 / zero kinds)."""
    return len(b["edges"]) + 1


def assign_bins(df: pd.DataFrame, f: str, b: dict) -> np.ndarray:
    """Bin code per row: 0 = zero (zero kind) / 0 (binary, tags), 1..K value bins, negatives = excluded."""
    x = df[f].to_numpy(float)
    code = np.full(len(df), MISSING, int)
    ok = valid(df, f)
    if b["kind"] == "binary":
        code[ok] = x[ok].astype(int)
    elif b["kind"] == "tags":
        code[ok] = np.minimum(x[ok], 3).astype(int)
    else:
        k = np.searchsorted(np.asarray(b["edges"]), x[ok], side="left") + 1
        if b["kind"] == "zero":
            k = np.where(x[ok] == 0, 0, k)
        code[ok] = k
    has = df[f].notna().to_numpy()
    if f in AV:
        code[has & ~ok] = NOCUT
    if f == TEMPO:
        code[has & ~ok] = UNRELIABLE
    return code


def tertile_code(df: pd.DataFrame, f: str, b: dict) -> np.ndarray:
    """0 low (x <= t1), 1 middle, 2 high (x > t2) with SMP dev tertiles; -1 excluded."""
    x = df[f].to_numpy(float)
    t1, t2 = b["tertiles"]
    c = np.where(x <= t1, 0, np.where(x > t2, 2, 1))
    return np.where(valid(df, f), c, -1)


def candidates(bins: dict) -> list[dict]:
    """The fixed candidate regions of plan 4.2 (no merging after looking). base: rows compared against."""
    rows = []
    for f in FEATURES:
        b = bins[f]
        fam = "main" if f in MAIN else "secondary"
        def add(name, inside, base):
            rows.append({"feature": f, "cand": name, "family": fam, "in_bins": list(inside), "base": base})
        if b["kind"] == "binary":
            add("có", [1], "valid")
        elif b["kind"] == "tags":
            add("bằng 0", [0], "valid")
            add("≥ 3", [3], "valid")
        else:
            k = n_value_bins(b)
            if b["kind"] == "zero":
                add("bằng 0", [0], "valid")
            base = "nonzero" if b["kind"] == "zero" else "valid"
            add("thấp", [1], base)
            add("cao", [k], base)
            if k >= 3:
                add("giữa", list(range(2, k)), base)
    for r in rows:
        r["label_variant"] = "no_duration" if r["feature"] == "video_duration" else "with_duration"
        r["id"] = f"{r['feature']}|{r['cand']}"
    return rows


def cand_masks(code: np.ndarray, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """(rows in the comparison, in-region indicator over those rows)."""
    base = code >= (1 if c["base"] == "nonzero" else 0)
    return base, np.isin(code, c["in_bins"])


def cand_range(c: dict, bins: dict, nd: int = 3) -> str:
    """Readable value range of a candidate from the SMP edges (rounded)."""
    b = bins[c["feature"]]
    if b["kind"] == "binary":
        return "= 1"
    if b["kind"] == "tags":
        return "= 0" if c["cand"] == "bằng 0" else "≥ 3"
    if c["cand"] == "bằng 0":
        return "= 0"
    e = [0.0 if b["kind"] == "zero" else -np.inf] + list(b["edges"]) + [np.inf]
    lo, hi = e[min(c["in_bins"]) - 1], e[max(c["in_bins"])]
    lo_s = "" if not np.isfinite(lo) else ("> 0" if lo == 0 and b["kind"] == "zero" else f"> {vi(lo, nd)}")
    hi_s = "" if not np.isfinite(hi) else f"≤ {vi(hi, nd)}"
    return " và ".join(s for s in (lo_s, hi_s) if s) or "mọi giá trị"


# ------------------------------------------------------------------ statistics
def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p (untestable) count as p = 1 (m stays fixed)."""
    p = np.where(np.isnan(np.asarray(p, float)), 1.0, np.asarray(p, float))
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


X_ONE = np.array([[1, 0], [1, 1]], float)                                  # y ~ in_region
X_INT = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], float)   # cell = 2*A_hi + B_hi


def sat_logit(y: np.ndarray, cell: np.ndarray, xc: np.ndarray, g: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Saturated logistic (fitted p = cell rates) with cluster-robust covariance, statsmodels' correction
    G/(G-1)*(n-1)/(n-K). g = cluster codes 0..n_groups-1 (only clusters present are counted in G).
    Returns (beta, cov); NaN when a cell is empty or has rate 0 or 1 (separation)."""
    k = xc.shape[0]
    nc = np.bincount(cell, minlength=k).astype(float)
    sc = np.bincount(cell, y, minlength=k)
    if (nc == 0).any():
        return np.full(k, np.nan), np.full((k, k), np.nan)
    pc = sc / nc
    if ((pc <= 0) | (pc >= 1)).any():
        return np.full(k, np.nan), np.full((k, k), np.nan)
    beta = np.linalg.solve(xc, np.log(pc / (1 - pc)))
    h = xc.T @ ((nc * pc * (1 - pc))[:, None] * xc)
    e = y - pc[cell]
    s = np.column_stack([np.bincount(g, e * xc[cell, j], minlength=n_groups) for j in range(k)])
    gn = int((np.bincount(g, minlength=n_groups) > 0).sum())
    n = len(y)
    hi = np.linalg.inv(h)
    cov = hi @ (s.T @ s) @ hi * gn / (gn - 1) * (n - 1) / (n - k)
    return beta, cov


def wald_p(b: float, var: float) -> float:
    return float(2 * norm.sf(abs(b) / np.sqrt(var))) if np.isfinite(b) and var > 0 else np.nan


@lru_cache(maxsize=64)
def _boot_counts(n_groups: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    c = np.empty((n, n_groups), np.float32)
    for i in range(n):
        c[i] = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
    return c


def boot_counts(groups, n: int = N_BOOT) -> tuple[np.ndarray, np.ndarray]:
    """(cluster codes in pd.factorize order, n x G draw-count matrix). Same resamples as
    bootstrap.user_bootstrap(groups, ...): fresh RNG seed 42, draw G clusters with replacement per resample.
    A cluster drawn twice counts twice (a new code per copy: per-cluster sums simply add up)."""
    codes, uniq = pd.factorize(pd.Series(groups))
    return codes, _boot_counts(len(uniq), n)


def group_sums(codes: np.ndarray, n_groups: int, cols: np.ndarray) -> np.ndarray:
    """Per-cluster sums of each column of cols (n x k) -> (G x k)."""
    m = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_groups, len(codes)))
    return np.asarray(m @ cols)


def ci_from(draws: np.ndarray) -> tuple[float, float]:
    d = draws[np.isfinite(draws)]
    if len(d) == 0:
        return np.nan, np.nan
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(lo), float(hi)


def rate_diff_ci(y: np.ndarray, inside: np.ndarray, groups) -> tuple[float, float]:
    """Cluster-bootstrap CI95% of rate(in) - rate(out) (display only)."""
    codes, c = boot_counts(groups)
    g = c.shape[1]
    s = group_sums(codes, g, np.column_stack([inside, y * inside, ~inside, y * ~inside]).astype(float))
    t = c @ s
    with np.errstate(invalid="ignore", divide="ignore"):
        d = t[:, 1] / t[:, 0] - t[:, 3] / t[:, 2]
    return ci_from(d)


# ------------------------------------------------------------------ fixed-effect OLS by account sums (pipeline B)
def demean(x: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    n = np.bincount(codes, minlength=n_groups)
    m = np.bincount(codes, x, minlength=n_groups) / np.maximum(n, 1)
    return x - m[codes]


def informative(x: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """Rows of accounts whose x varies (the only ones that carry information under account FE)."""
    s = pd.Series(x).groupby(pd.Series(acc)).transform(lambda v: v.nunique() > 1)
    return s.to_numpy(bool)


class FE:
    """y ~ x + FE(account) on fixed rows: x is demeaned once, any number of y vectors are scored fast.

    slope = sum(x~ y) / sum(x~^2); cluster-robust variance sum_a (Sxy_a - b Sxx_a)^2 / Sxx^2 * G/(G-1) (normal p);
    account bootstrap: slope_b = (C Sxy) / (C Sxx) with C from boot_counts (copies of an account act as new accounts)."""

    def __init__(self, x: np.ndarray, acc: np.ndarray):
        self.codes, uniq = pd.factorize(pd.Series(acc))
        self.G = len(uniq)
        self.xt = demean(np.asarray(x, float), self.codes, self.G)
        self.sxx = np.bincount(self.codes, self.xt ** 2, minlength=self.G)
        self.onehot = sparse.csr_matrix((np.ones(len(self.codes)), (self.codes, np.arange(len(self.codes)))),
                                        shape=(self.G, len(self.codes)))

    def sxy(self, y: np.ndarray) -> np.ndarray:
        """Per-account sum of x~ y; y may be (n,) or (n, S)."""
        y = np.asarray(y, float)
        return np.asarray(self.onehot @ (self.xt[:, None] * y if y.ndim == 2 else self.xt * y))

    def slope_p(self, sxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Slope and cluster Wald p from per-account sums (G,) or (G, S)."""
        tot = self.sxx.sum()
        b = sxy.sum(0) / tot
        r = sxy - (b * self.sxx[:, None] if sxy.ndim == 2 else b * self.sxx)
        var = (r ** 2).sum(0) / tot ** 2 * self.G / (self.G - 1)
        return b, 2 * norm.sf(np.abs(b) / np.sqrt(var))

    def boot(self, sxy: np.ndarray, n: int = N_BOOT) -> np.ndarray:
        c = _boot_counts(self.G, n)
        return (c @ sxy) / (c @ self.sxx)[:, None] if sxy.ndim == 2 else (c @ sxy) / (c @ self.sxx)


def fe_multi(y: np.ndarray, x: np.ndarray, acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y ~ X + FE(account) (X: n x k), cluster-robust covariance with G/(G-1). Returns (beta, cov)."""
    codes, uniq = pd.factorize(pd.Series(acc))
    g = len(uniq)
    xt = np.column_stack([demean(x[:, j], codes, g) for j in range(x.shape[1])])
    yt = demean(np.asarray(y, float), codes, g)
    xtx_i = np.linalg.inv(xt.T @ xt)
    b = xtx_i @ xt.T @ yt
    s = group_sums(codes, g, xt * (yt - xt @ b)[:, None])
    return b, xtx_i @ (s.T @ s) @ xtx_i * g / (g - 1)


def within_tertile(acc: np.ndarray, pid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Within-account tertile 0/1/2 of x (ties by pid order, as acc_label.within_account_top); accounts with
    < MIN_TERTILE_N videos -> -1. Rank r (1..n): tertile = floor(3 (r - 1) / n)."""
    t = pd.DataFrame({"acc": acc, "pid": pid, "x": x, "i": np.arange(len(x))}).sort_values("pid")
    n = t.groupby("acc")["x"].transform("size").to_numpy()
    r = t.groupby("acc")["x"].rank(method="first").to_numpy()
    out = np.full(len(x), -1)
    ok = n >= MIN_TERTILE_N
    out[t["i"].to_numpy()[ok]] = np.floor(3 * (r[ok] - 1) / n[ok]).astype(int)
    return out


def tertile_gap(acc: np.ndarray, tert: np.ndarray, lab: np.ndarray) -> float:
    """Sum_a n_a (rate_top,a - rate_bottom,a) / sum_a n_a over accounts with tertiles (NS1). lab NaN rows dropped."""
    t = pd.DataFrame({"acc": acc, "t": tert, "y": lab})
    t = t[(t["t"] >= 0) & t["y"].notna()]
    if t.empty:
        return np.nan
    n = t.groupby("acc").size()
    r = t.groupby(["acc", "t"])["y"].mean().unstack()
    if 0 not in r or 2 not in r:
        return np.nan
    gap = (r[2] - r[0]).dropna()
    w = n.loc[gap.index]
    return float((gap * w).sum() / w.sum()) if len(gap) else np.nan


# ------------------------------------------------------------------ permutations
class BlockPerm:
    """Null A (plan 7, P1): within each fold, swap whole label vectors between users with the same number of posts."""

    def __init__(self, fold: np.ndarray, users: np.ndarray, order: np.ndarray):
        t = pd.DataFrame({"f": fold, "u": users, "o": order, "i": np.arange(len(fold))}).sort_values(["f", "u", "o"])
        t["n"] = t.groupby(["f", "u"])["i"].transform("size")
        self.blocks = []
        for _, b in t.groupby(["f", "n"]):
            n = int(b["n"].iloc[0])
            self.blocks.append(b["i"].to_numpy().reshape(-1, n))

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        perm = np.arange(sum(b.size for b in self.blocks))
        for r in self.blocks:
            perm[r.ravel()] = r[rng.permutation(len(r))].ravel()
        return perm


def within_perm(acc_codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Null B: one random permutation of the rows inside each account (index array)."""
    order = np.lexsort((rng.random(len(acc_codes)), acc_codes))
    base = np.argsort(acc_codes, kind="stable")
    perm = np.empty(len(acc_codes), int)
    perm[base] = order
    return perm


# ------------------------------------------------------------------ ALE (plan 4.2 criterion 3, N10)
def ale_grid(x: np.ndarray, n: int = N_ALE_GRID) -> np.ndarray:
    return np.unique(np.quantile(x, np.linspace(0, 1, n + 1)))


def ale_fold(model, xte: pd.DataFrame, f: str, edges: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uncentred first-order ALE (log-odds) at the edges for one fold model on its test rows; also the
    per-interval counts. Interval j = (e_{j-1}, e_j], the first one closed on the left."""
    x = xte[f].to_numpy(float)
    sel = rows & np.isfinite(x)
    k = len(edges) - 1
    if k < 1 or not sel.any():
        return np.zeros(len(edges)), np.zeros(k)
    j = np.clip(np.searchsorted(edges, x[sel], side="left"), 1, k)
    base = xte.loc[sel]
    lo, hi = base.copy(), base.copy()
    lo[f], hi[f] = edges[j - 1], edges[j]
    d = model.predict(hi, raw_score=True) - model.predict(lo, raw_score=True)
    cnt = np.bincount(j - 1, minlength=k).astype(float)
    eff = np.bincount(j - 1, d, minlength=k) / np.maximum(cnt, 1)
    return np.concatenate([[0.0], np.cumsum(eff)]), cnt


def ale_values(edges: np.ndarray, curve: np.ndarray, x: np.ndarray) -> np.ndarray:
    """ALE at each x by linear interpolation between edges (constant outside)."""
    if len(edges) == 1:
        return np.zeros(len(x))
    return np.interp(x, edges, curve)


# ------------------------------------------------------------------ formatting (Vietnamese separators)
def vi(x, nd: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def vint(x) -> str:
    return vi(float(x), 0)


def pct(x, nd: int = 1) -> str:
    return "-" if x is None or not np.isfinite(x) else vi(100 * x, nd) + "%"


def pp(x, nd: int = 1, sign: bool = True) -> str:
    """Percentage points."""
    return "-" if x is None or not np.isfinite(x) else vi(100 * x, nd, sign) + " điểm %"


def pval(p) -> str:
    if p is None or not np.isfinite(p):
        return "-"
    return f"{p:.1e}".replace(".", ",") if p < 1e-4 else vi(p, 4)


def save_json(obj, path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=conv), encoding="utf-8")


def load_json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------ report (texts in src/model/pr_report.py)
def write_report(dryrun: bool) -> str:
    """reports/practical_ranges.md (real) or dryrun_pr/practical_ranges_dryrun.md, from result files only."""
    from src.model import pr_report
    need = [out_dir(d, dryrun) / "pr_meta.json" for d in ("smp", "tiktok_self")]
    if not all(p.exists() for p in need):
        print("report not written yet: needs the results of both pipelines (pr_smp, then pr_self)")
        return ""
    text = pr_report.build(dryrun)
    path = (out_dir("smp", True) / "practical_ranges_dryrun.md") if dryrun else REPORT
    path.write_text(text, encoding="utf-8")
    print("report ->", path)
    return str(path)


__all__ = ["ALPHA", "AUDIO", "AV", "BINS_FILE", "D1", "DUR_LINKED", "FE", "FEATURES", "MAIN", "PAIRS", "SECONDARY",
           "VISUAL", "assign_bins", "bh", "boot_counts", "candidates", "md_table", "sha256", "vi"]
