"""Practical reference ranges, pipeline B - within-channel guidance on the self-collected set (plan 4.4b, 5, 7).

  Step 0 (5.5, PS2; run before any label-based computation): MDE of B1 for every candidate of pipeline A
      (main + secondary family, SMP bins applied to this set) and of B2 for every feature. Pseudo outcomes only:
      (z_acc, label_acc) permuted within each account (the real distribution, no feature-label relation), then an
      effect of 2-20 points of label_acc injected by swapping (z, label) pairs inside accounts (overall 20% kept);
      200 simulations per level, seed 42; the exact B1 / B2 tests; power >= 80% at uncorrected alpha 0.05.
  4.4b secondary check of A (between channels): logistic on label_smp, cluster SE by account, same sign + Wald CI
      without 0; each side >= 30 videos and >= 5 accounts.
  5.2 B1: OLS z_acc ~ in_region + FE(account) for every region A (SMP bins), account bootstrap CI; ConditionalLogit
      on label_acc as secondary; >= 20 informative accounts.
  5.3 B2: z_acc ~ x_c + FE (x_c = x minus account mean / pooled within-account SD), cluster Wald p, BH over the
      28 features; practical gap = label_acc rate top minus bottom within-account tertile (accounts >= 6 videos).
  5.4 B3: z_acc ~ A_c * B_c + FE for the 8 pairs, BH over 8, DiD of label_acc on within-account tertiles.
  5.6 sensitivities (within_account_top label, no pilot accounts, no-duration label for duration-linked features);
  7   null B (200 joint within-account permutations of z_acc / label_acc and their no-duration versions).

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.pr_self --step0
    ... -m src.model.pr_self --dryrun          # needs pr_smp --dryrun first (regions from data/results/dryrun_pr)
    ... -m src.model.pr_self --plan-locked     # real run (lock 1 + lock 2), after pr_smp --plan-locked
    ... --report-only
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import time
import warnings

import numpy as np
import pandas as pd

from src.extract.common import DATASET, DS_LABELS, SEED
from src.model import pr_common as C

if DATASET != "tiktok_self":
    raise SystemExit("pr_self runs on the self-collected set (SVV_DATASET=tiktok_self)")

from src.labeling.acc_label import analysis_sample, within_account_top   # noqa: E402
from src.model.features import TABLE                                     # noqa: E402

LABELS_FILE = DS_LABELS / "labels.parquet"
Z = {"with_duration": ("z_acc", "label_acc"), "no_duration": ("z_acc_nodur", "label_acc_nodur")}
SMP_LABEL = {"with_duration": "label_smp", "no_duration": "label_smp_nodur"}
LABEL_COLS = ["z_acc", "label_acc", "z_acc_nodur", "label_acc_nodur"]


# ------------------------------------------------------------------ data
def load(dryrun: bool) -> tuple[pd.DataFrame, dict]:
    t = pd.read_parquet(TABLE)
    lab = pd.read_parquet(LABELS_FILE)
    df = t.merge(lab, on="pid", how="inner", validate="1:1")
    if not (df["handle"] == df["uid"]).all():
        raise SystemExit("model table / labels.parquet handle mismatch")
    route = analysis_sample()[["pid", "entry_route"]]
    df = df.merge(route, on="pid", how="left", validate="1:1").sort_values("pid").reset_index(drop=True)
    if dryrun:
        codes, _ = pd.factorize(df["handle"])
        rng = np.random.default_rng(SEED)
        df[LABEL_COLS] = df[LABEL_COLS].to_numpy()[C.within_perm(codes, rng)]
        df[["label_smp", "label_smp_nodur"]] = df[["label_smp", "label_smp_nodur"]].to_numpy()[rng.permutation(len(df))]
    return df, C.load_json(C.BINS_FILE)


def zl(c_or_variant) -> tuple[str, str]:
    v = c_or_variant if isinstance(c_or_variant, str) else c_or_variant["label_variant"]
    return Z[v]


def feat_variant(f: str, nodur: set) -> str:
    return "no_duration" if f in nodur else "with_duration"


def group_rank(codes: np.ndarray, mask: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Rank 0.. of the masked rows inside each account, ordered by key (-1 for unmasked rows)."""
    r = np.full(len(codes), -1)
    idx = np.where(mask)[0]
    if not len(idx):
        return r
    o = idx[np.lexsort((key[idx], codes[idx]))]
    c = codes[o]
    start = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    r[o] = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    return r


class TertGap:
    """Fast NS1 gap: sum_a n_a (rate_top,a - rate_bottom,a) / sum_a n_a over accounts with tertiles."""

    def __init__(self, codes: np.ndarray, tert: np.ndarray):
        self.ok = tert >= 0
        self.c, self.t = codes[self.ok], tert[self.ok]
        self.G = int(codes.max()) + 1 if len(codes) else 0
        self.n = np.bincount(self.c, minlength=self.G)
        self.nt = np.bincount(self.c, self.t == 2, minlength=self.G)
        self.nb = np.bincount(self.c, self.t == 0, minlength=self.G)
        self.acc = self.n > 0

    def run(self, lab: np.ndarray) -> float:
        y = lab[self.ok]
        keep = np.isfinite(y)
        if not keep.all():   # NaN labels (within_account_top): recompute counts on the kept rows
            c, t, y = self.c[keep], self.t[keep], y[keep]
            n = np.bincount(c, minlength=self.G)
            nt, nb = np.bincount(c, t == 2, minlength=self.G), np.bincount(c, t == 0, minlength=self.G)
        else:
            c, t, n, nt, nb = self.c, self.t, self.n, self.nt, self.nb
        st, sb = np.bincount(c, y * (t == 2), minlength=self.G), np.bincount(c, y * (t == 0), minlength=self.G)
        a = (nt > 0) & (nb > 0)
        if not a.any():
            return np.nan
        return float((n[a] * (st[a] / nt[a] - sb[a] / nb[a])).sum() / n[a].sum())


class FEMulti:
    """y ~ X + FE(account) on fixed rows (X demeaned once); .run(y) -> (beta, cluster cov)."""

    def __init__(self, x: np.ndarray, acc: np.ndarray):
        self.codes, uniq = pd.factorize(pd.Series(acc))
        self.G = len(uniq)
        self.xt = np.column_stack([C.demean(x[:, j], self.codes, self.G) for j in range(x.shape[1])])
        self.xtx_i = np.linalg.inv(self.xt.T @ self.xt)

    def run(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yt = C.demean(np.asarray(y, float), self.codes, self.G)
        b = self.xtx_i @ self.xt.T @ yt
        s = C.group_sums(self.codes, self.G, self.xt * (yt - self.xt @ b)[:, None])
        return b, self.xtx_i @ (s.T @ s) @ self.xtx_i * self.G / (self.G - 1)


def scaled_within(x: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """x minus the account mean, divided by the pooled within-account SD."""
    codes, uniq = pd.factorize(pd.Series(acc))
    xt = C.demean(x, codes, len(uniq))
    sd = np.sqrt((xt ** 2).sum() / max(len(x) - len(uniq), 1))
    return xt / sd if sd > 0 else xt


def clogit(lab: np.ndarray, x: np.ndarray, acc: np.ndarray) -> tuple[float, float]:
    """ConditionalLogit (statsmodels) of label on x by account; accounts with one class only are dropped."""
    from statsmodels.discrete.conditional_models import ConditionalLogit
    t = pd.DataFrame({"y": lab, "x": x, "a": acc}).dropna()
    both = t.groupby("a")["y"].transform(lambda v: v.nunique() > 1)
    t = t[both]
    if t["a"].nunique() < 2 or t["x"].nunique() < 2:
        return np.nan, np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ConditionalLogit(t["y"].to_numpy(float), t[["x"]].to_numpy(float), groups=t["a"].to_numpy()).fit(disp=0)
        return float(r.params[0]), float(r.pvalues[0])
    except Exception:   # noqa: BLE001 - secondary statistic; failure recorded as NaN
        return np.nan, np.nan


# ------------------------------------------------------------------ B1 units
class B1Unit:
    """One candidate region on the self-collected set: comparison rows, informative accounts, FE object."""

    def __init__(self, df: pd.DataFrame, c: dict, bins: dict, variant: str | None = None):
        code = C.assign_bins(df, c["feature"], bins[c["feature"]])
        base, inside = C.cand_masks(code, c)
        acc = df["handle"].to_numpy()
        info = np.zeros(len(df), bool)
        info[base] = C.informative(inside[base].astype(float), acc[base])
        self.c, self.rows = c, np.where(info)[0]
        self.variant = variant or c["label_variant"]
        self.x = inside[self.rows].astype(float)
        self.acc = acc[self.rows]
        self.G = int(pd.Series(self.acc).nunique())
        self.testable = self.G >= C.MIN_INFO_ACC
        self.n_base = int(base.sum())
        self.fe = C.FE(self.x, self.acc) if self.G >= 2 else None

    def within_gap(self, lab: np.ndarray) -> float:
        t = pd.DataFrame({"a": self.acc, "x": self.x, "y": lab[self.rows]}).dropna()
        r = t.groupby(["a", "x"])["y"].mean().unstack()
        if r.shape[1] < 2:
            return np.nan
        n = t.groupby("a").size().loc[r.index]
        g = (r[1.0] - r[0.0])
        ok = g.notna()
        return float((g[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else np.nan

    def test(self, z: np.ndarray, sign: float) -> dict:
        if self.fe is None:
            return {"slope": np.nan, "p": np.nan, "lo": np.nan, "hi": np.nan, "pass": False}
        sxy = self.fe.sxy(z[self.rows])
        b, p = self.fe.slope_p(sxy)
        lo, hi = C.ci_from(self.fe.boot(sxy))
        ok = self.testable and ((sign > 0 and lo > 0) or (sign < 0 and hi < 0))
        return {"slope": float(b), "p": float(p), "lo": lo, "hi": hi, "pass": bool(ok)}


class B2Unit:
    """One feature: valid + informative rows, scaled within-account x, FE object, within-account tertiles."""

    def __init__(self, df: pd.DataFrame, f: str, variant: str):
        ok = C.valid(df, f)
        acc = df["handle"].to_numpy()
        info = np.zeros(len(df), bool)
        info[ok] = C.informative(df.loc[ok, f].to_numpy(float), acc[ok])
        self.f, self.variant, self.rows = f, variant, np.where(info)[0]
        self.acc = acc[self.rows]
        self.G = int(pd.Series(self.acc).nunique())
        self.testable = self.G >= C.MIN_INFO_ACC
        self.xc = scaled_within(df[f].to_numpy(float)[self.rows], self.acc) if len(self.rows) else np.array([])
        self.fe = C.FE(self.xc, self.acc) if self.G >= 2 else None
        self.tert = C.within_tertile(self.acc, df["pid"].to_numpy()[self.rows], self.xc) if len(self.rows) else np.array([], int)
        self.gap = TertGap(self.fe.codes, self.tert) if self.fe is not None else None

    def test(self, z: np.ndarray, lab: np.ndarray, boot: bool = True) -> dict:
        if self.fe is None:
            return {"slope": np.nan, "p": np.nan, "lo": np.nan, "hi": np.nan, "gap": np.nan}
        sxy = self.fe.sxy(z[self.rows])
        b, p = self.fe.slope_p(sxy)
        out = {"slope": float(b), "p": float(p) if self.testable else np.nan, "gap": self.gap.run(lab[self.rows])}
        out["lo"], out["hi"] = C.ci_from(self.fe.boot(sxy)) if boot else (np.nan, np.nan)
        return out


class B3Unit:
    def __init__(self, df: pd.DataFrame, a: str, b: str, variant: str):
        ok = C.valid(df, a) & C.valid(df, b)
        acc = df["handle"].to_numpy()
        info = np.zeros(len(df), bool)
        if ok.any():
            info[ok] = (C.informative(df.loc[ok, a].to_numpy(float), acc[ok])
                        & C.informative(df.loc[ok, b].to_numpy(float), acc[ok]))
        self.pair, self.variant, self.rows = f"{a} × {b}", variant, np.where(info)[0]
        self.acc = acc[self.rows]
        self.G = int(pd.Series(self.acc).nunique())
        self.testable = self.G >= C.MIN_INFO_ACC
        xa = scaled_within(df[a].to_numpy(float)[self.rows], self.acc)
        xb = scaled_within(df[b].to_numpy(float)[self.rows], self.acc)
        self.fe = FEMulti(np.column_stack([xa, xb, xa * xb]), self.acc) if self.G >= 2 else None
        pid = df["pid"].to_numpy()[self.rows]
        ta, tb = C.within_tertile(self.acc, pid, xa), C.within_tertile(self.acc, pid, xb)
        self.cell = np.where(np.isin(ta, [0, 2]) & np.isin(tb, [0, 2]), 2 * (ta == 2) + (tb == 2), -1)

    def test(self, z: np.ndarray, lab: np.ndarray) -> dict:
        if self.fe is None:
            return {"b_int": np.nan, "p": np.nan, "delta": np.nan}
        b, cov = self.fe.run(z[self.rows])
        y = lab[self.rows]
        m = (self.cell >= 0) & np.isfinite(y)
        n = np.bincount(self.cell[m], minlength=4)
        s = np.bincount(self.cell[m], y[m], minlength=4)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = s / n
        return {"b_int": float(b[2]), "p": C.wald_p(b[2], cov[2, 2]) if self.testable else np.nan,
                "delta": float((p[3] - p[2]) - (p[1] - p[0])), "n_cells": n.tolist()}


# ------------------------------------------------------------------ Step 0: MDE with pseudo outcomes (5.5)
def _swap_sel(codes, mask, rank, s):
    """Rows of mask whose within-account rank < s[account]."""
    return mask & (rank >= 0) & (rank < s[codes])


def mde_b1(u: B1Unit, z: np.ndarray, lab: np.ndarray) -> dict:
    """Power of B1 (account-bootstrap CI excludes 0, positive direction) over MDE_GRID, pseudo outcomes."""
    fe, x = u.fe, u.x.astype(bool)
    codes, G = fe.codes, fe.G
    zr, lr = z[u.rows], lab[u.rows]
    n_in = np.bincount(codes, x, minlength=G)
    n_out = np.bincount(codes, ~x, minlength=G)
    w = n_in + n_out
    t = C.MDE_GRID[:, None] / (1 / n_in + 1 / n_out)[None, :]            # levels x G target swaps
    rng = np.random.default_rng(SEED)
    hits, realized = np.zeros(len(C.MDE_GRID)), np.zeros(len(C.MDE_GRID))
    for _ in range(C.MDE_SIMS):
        perm = C.within_perm(codes, rng)
        zp, lp = zr[perm], lr[perm]
        key = rng.random(len(zp))
        neg_in, pos_out = x & (lp == 0), ~x & (lp == 1)
        r1, r2 = group_rank(codes, neg_in, key), group_rank(codes, pos_out, key)
        a1, a2 = np.bincount(codes, neg_in, minlength=G), np.bincount(codes, pos_out, minlength=G)
        u_ = rng.random(G)
        base = fe.sxy(zp)
        sxy = np.empty((G, len(C.MDE_GRID)))
        for j in range(len(C.MDE_GRID)):
            s = np.floor(t[j]) + (u_ < t[j] - np.floor(t[j]))
            s = np.minimum(s, np.minimum(a1, a2)).astype(int)
            sel1, sel2 = _swap_sel(codes, neg_in, r1, s), _swap_sel(codes, pos_out, r2, s)
            sxy[:, j] = base + np.bincount(codes, zp * sel2, minlength=G) - np.bincount(codes, zp * sel1, minlength=G)
            realized[j] += (w * s * (1 / n_in + 1 / n_out)).sum() / w.sum()
        lo = np.quantile(fe.boot(sxy), 0.025, axis=0)
        hits += lo > 0
    power = hits / C.MDE_SIMS
    ok = np.where(power >= C.POWER)[0]
    return {"power": power, "realized": realized / C.MDE_SIMS,
            "mde": float(C.MDE_GRID[ok[0]]) if len(ok) else np.nan}


def mde_b2(u: B2Unit, z: np.ndarray, lab: np.ndarray) -> dict:
    """Power of B2 (cluster Wald p < 0.05, positive slope) over MDE_GRID; effect = within-account tertile gap."""
    fe = u.fe
    codes, G = fe.codes, fe.G
    zr, lr = z[u.rows], lab[u.rows]
    top, bot = u.tert == 2, u.tert == 0
    n_top, n_bot = np.bincount(codes, top, minlength=G), np.bincount(codes, bot, minlength=G)
    has = (n_top > 0) & (n_bot > 0)
    w = np.bincount(codes, u.tert >= 0, minlength=G)
    inv = np.where(has, 1 / np.maximum(n_top, 1) + 1 / np.maximum(n_bot, 1), np.inf)
    t = C.MDE_GRID[:, None] / inv[None, :]
    xt = fe.xt
    rng = np.random.default_rng(SEED)
    hits, realized = np.zeros(len(C.MDE_GRID)), np.zeros(len(C.MDE_GRID))
    for _ in range(C.MDE_SIMS):
        perm = C.within_perm(codes, rng)
        zp, lp = zr[perm], lr[perm]
        key = rng.random(len(zp))
        tn, bp = top & (lp == 0), bot & (lp == 1)
        r1, r2 = group_rank(codes, tn, key), group_rank(codes, bp, key)
        a1, a2 = np.bincount(codes, tn, minlength=G), np.bincount(codes, bp, minlength=G)
        u_ = rng.random(G)
        base = fe.sxy(zp)
        sxy = np.empty((G, len(C.MDE_GRID)))
        for j in range(len(C.MDE_GRID)):
            s = np.floor(t[j]) + (u_ < t[j] - np.floor(t[j]))
            s = np.where(has, np.minimum(s, np.minimum(a1, a2)), 0).astype(int)
            i1 = np.where(_swap_sel(codes, tn, r1, s))[0]
            i2 = np.where(_swap_sel(codes, bp, r2, s))[0]
            i1 = i1[np.lexsort((r1[i1], codes[i1]))]
            i2 = i2[np.lexsort((r2[i2], codes[i2]))]
            d = (xt[i1] - xt[i2]) * (zp[i2] - zp[i1])
            sxy[:, j] = base + np.bincount(codes[i1], d, minlength=G)
            realized[j] += (w * s * np.where(has, inv, 0)).sum() / w[has].sum()
        b, p = fe.slope_p(sxy)
        hits += (p < C.ALPHA) & (b > 0)
    power = hits / C.MDE_SIMS
    ok = np.where(power >= C.POWER)[0]
    return {"power": power, "realized": realized / C.MDE_SIMS,
            "mde": float(C.MDE_GRID[ok[0]]) if len(ok) else np.nan}


def step0() -> None:
    """MDE of B1 (every A candidate) and B2 (every feature) with pseudo outcomes; appendix 1 of the plan."""
    t0 = time.time()
    df, bins = load(dryrun=False)
    cands = C.candidates(bins)
    rows, curves = [], []
    for c in cands:
        u = B1Unit(df, c, bins)
        zc, lc = zl(c)
        r = {"id": c["id"], "feature": c["feature"], "cand": c["cand"], "family": c["family"], "n_videos": u.n_base,
             "n_rows_info": len(u.rows), "n_in_info": int(u.x.sum()), "accounts_info": u.G, "testable": u.testable}
        if u.testable:
            m = mde_b1(u, df[zc].to_numpy(float), df[lc].to_numpy(float))
            r["mde_b1"] = m["mde"]
            r["realized_at_mde"] = float(m["realized"][list(C.MDE_GRID).index(m["mde"])]) if np.isfinite(m["mde"]) else np.nan
            curves += [{"test": "B1", "id": c["id"], "level": lv, "power": pw, "realized": rz}
                       for lv, pw, rz in zip(C.MDE_GRID, m["power"], m["realized"])]
        else:
            r["mde_b1"], r["realized_at_mde"] = np.nan, np.nan
        r["very_low_power"] = (not u.testable) or not (np.isfinite(r["mde_b1"]) and r["mde_b1"] <= C.VERY_LOW_POWER)
        rows.append(r)
        print(f"  B1 {c['id']:40s} G={u.G:3d} MDE={r['mde_b1']}", flush=True)
    b1 = pd.DataFrame(rows)
    rows = []
    for f in C.FEATURES:
        v = feat_variant(f, {"video_duration"})
        u = B2Unit(df, f, v)
        zc, lc = Z[v]
        r = {"feature": f, "n_rows_info": len(u.rows), "accounts_info": u.G, "testable": u.testable,
             "accounts_tertile": int(len(np.unique(u.acc[u.tert >= 0]))) if len(u.rows) else 0}
        if u.testable:
            m = mde_b2(u, df[zc].to_numpy(float), df[lc].to_numpy(float))
            r["mde_b2"] = m["mde"]
            r["realized_at_mde"] = float(m["realized"][list(C.MDE_GRID).index(m["mde"])]) if np.isfinite(m["mde"]) else np.nan
            curves += [{"test": "B2", "id": f, "level": lv, "power": pw, "realized": rz}
                       for lv, pw, rz in zip(C.MDE_GRID, m["power"], m["realized"])]
        else:
            r["mde_b2"], r["realized_at_mde"] = np.nan, np.nan
        r["very_low_power"] = (not u.testable) or not (np.isfinite(r["mde_b2"]) and r["mde_b2"] <= C.VERY_LOW_POWER)
        rows.append(r)
        print(f"  B2 {f:28s} G={u.G:3d} MDE={r['mde_b2']}", flush=True)
    b2 = pd.DataFrame(rows)
    out = C.SELF_RES
    b1.to_csv(out / "pr_step0_b1.csv", index=False)
    b2.to_csv(out / "pr_step0_b2.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "pr_step0_power.csv", index=False)
    meta = {"finished": C.stamp(), "seconds": time.time() - t0, "m_main": int((b1["family"] == "main").sum()),
            "m_secondary": int((b1["family"] == "secondary").sum()), "plan_sha256": C.sha256(C.PLAN_FILE),
            "bins_sha256": C.sha256(C.BINS_FILE), "labels_sha256": C.sha256(LABELS_FILE),
            "face_frame_bins": C.n_value_bins(bins[C.DISCRETE])}
    C.save_json(meta, out / "pr_step0_meta.json")
    from src.model import pr_report
    pr_report.write_step0_appendix()
    print(f"step 0 done in {meta['seconds'] / 60:.1f} min")


# ------------------------------------------------------------------ B tables
def b1_table(df, regions: pd.DataFrame, cands: dict, bins: dict, nodur: set, mde: pd.Series, lab_override=None) -> pd.DataFrame:
    rows = []
    for r in regions.itertuples():
        c = cands[r.id]
        v = feat_variant(c["feature"], nodur)
        u = B1Unit(df, c, bins, v)
        zc, lc = Z[v]
        lab = df[lab_override[v] if lab_override else lc].to_numpy(float)
        res = u.test(df[zc].to_numpy(float), np.sign(r.diff))
        cb, cp = clogit(lab[u.rows], u.x, u.acc) if u.G >= 2 else (np.nan, np.nan)
        rows.append({"id": r.id, "feature": c["feature"], "cand": c["cand"], "label_variant": v, "smp_diff": r.diff,
                     "n_rows_info": len(u.rows), "accounts_info": u.G, "testable": u.testable,
                     **{k: res[k] for k in ("slope", "p", "lo", "hi")}, "b1_pass": res["pass"],
                     "within_gap": u.within_gap(lab) if u.G >= 1 else np.nan, "clogit_b": cb, "clogit_p": cp,
                     "mde_b1": mde.get(r.id, np.nan)})
    return pd.DataFrame(rows, columns=["id", "feature", "cand", "label_variant", "smp_diff", "n_rows_info", "accounts_info",
                                       "testable", "slope", "p", "lo", "hi", "b1_pass", "within_gap", "clogit_b",
                                       "clogit_p", "mde_b1"])


def b2_table(df, nodur: set, lab_override=None, boot: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, trows = [], []
    for f in C.FEATURES:
        v = feat_variant(f, nodur)
        u = B2Unit(df, f, v)
        zc, lc = Z[v]
        z, lab = df[zc].to_numpy(float), df[lab_override[v] if lab_override else lc].to_numpy(float)
        res = u.test(z, lab, boot)
        quad = (np.nan, np.nan)
        if u.G >= 2:
            bq, _ = C.fe_multi(z[u.rows], np.column_stack([u.xc, u.xc ** 2]), u.acc)
            quad = (float(bq[0]), float(bq[1]))
        cb, cp = clogit(lab[u.rows], u.xc, u.acc) if (boot and u.G >= 2) else (np.nan, np.nan)
        rows.append({"feature": f, "group": C.GROUP_OF[f], "label_variant": v, "n_rows_info": len(u.rows),
                     "accounts_info": u.G, "testable": u.testable, **res, "quad_lin": quad[0], "quad_sq": quad[1],
                     "clogit_b": cb, "clogit_p": cp})
        if boot and len(u.rows):
            for k in range(3):
                m = u.tert == k
                trows.append({"feature": f, "tertile": k, "n": int(m.sum()), "z_mean": float(z[u.rows][m].mean()) if m.any() else np.nan,
                              "rate": float(np.nanmean(lab[u.rows][m])) if m.any() else np.nan})
    t = pd.DataFrame(rows)
    t["q"] = C.bh(t["p"].to_numpy(float))
    t["dev_B2"] = (t["q"] < C.ALPHA) & (t["gap"].abs() >= C.D1) & (np.sign(t["gap"]) == np.sign(t["slope"]))
    return t, pd.DataFrame(trows)


def b3_table(df, nodur: set, lab_override=None) -> pd.DataFrame:
    rows = []
    for a, b in C.PAIRS:
        v = "no_duration" if (a in nodur or b in nodur) else "with_duration"
        u = B3Unit(df, a, b, v)
        zc, lc = Z[v]
        res = u.test(df[zc].to_numpy(float), df[lab_override[v] if lab_override else lc].to_numpy(float))
        rows.append({"pair": u.pair, "a": a, "b": b, "label_variant": v, "n_rows_info": len(u.rows), "accounts_info": u.G,
                     "testable": u.testable, "b_int": res["b_int"], "p": res["p"], "delta": res["delta"],
                     "min_cell": int(min(res.get("n_cells", [0]))) if res.get("n_cells") else 0})
    t = pd.DataFrame(rows)
    t["q"] = C.bh(t["p"].to_numpy(float))
    t["inter_B"] = (t["q"] < C.ALPHA) & (t["delta"].abs() >= C.D1) & (np.sign(t["delta"]) == np.sign(t["b_int"]))
    return t


def check_b(df, regions: pd.DataFrame, inters: pd.DataFrame, cands: dict, bins: dict) -> pd.DataFrame:
    """4.4b: between-channel check of A with label_smp (logistic, cluster by account, Wald CI)."""
    codes_acc, ua = pd.factorize(df["handle"])
    rows = []
    for r in regions.itertuples():
        c = cands[r.id]
        code = C.assign_bins(df, c["feature"], bins[c["feature"]])
        base, inside = C.cand_masks(code, c)
        y = df[SMP_LABEL[c["label_variant"]]].to_numpy(float)[base]
        x = inside[base].astype(int)
        g = codes_acc[base]
        n_in, n_out = int(x.sum()), int(len(x) - x.sum())
        g_in, g_out = len(np.unique(g[x == 1])), len(np.unique(g[x == 0]))
        ok = min(n_in, n_out) >= C.MIN_SIDE_N and min(g_in, g_out) >= C.MIN_SIDE_G
        beta, cov = C.sat_logit(y, x, C.X_ONE, g, len(ua)) if ok else (np.full(2, np.nan), np.full((2, 2), np.nan))
        se = np.sqrt(cov[1, 1])
        lo, hi = beta[1] - 1.96 * se, beta[1] + 1.96 * se
        diff = y[x == 1].mean() - y[x == 0].mean() if n_in and n_out else np.nan
        sign = np.sign(r.diff)
        rows.append({"id": r.id, "kind": "region", "smp_diff": r.diff, "n_in": n_in, "n_out": n_out, "acc_in": g_in,
                     "acc_out": g_out, "testable": ok, "diff": diff, "b": beta[1], "lo": lo, "hi": hi,
                     "p": C.wald_p(beta[1], cov[1, 1]),
                     "pass": bool(ok and ((sign > 0 and lo > 0) or (sign < 0 and hi < 0)))})
    for r in inters.itertuples():
        ta, tb = C.tertile_code(df, r.a, bins[r.a]), C.tertile_code(df, r.b, bins[r.b])
        corner = np.isin(ta, [0, 2]) & np.isin(tb, [0, 2])
        cell = (2 * (ta[corner] == 2) + (tb[corner] == 2)).astype(int)
        y = df["label_smp"].to_numpy(float)[corner]
        g = codes_acc[corner]
        n = np.bincount(cell, minlength=4)
        ga = [len(np.unique(g[cell == k])) for k in range(4)]
        ok = n.min() >= C.MIN_SIDE_N and min(ga) >= C.MIN_SIDE_G
        beta, cov = C.sat_logit(y, cell, C.X_INT, g, len(ua)) if ok else (np.full(4, np.nan), np.full((4, 4), np.nan))
        se = np.sqrt(cov[3, 3])
        lo, hi = beta[3] - 1.96 * se, beta[3] + 1.96 * se
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.bincount(cell, y, minlength=4) / n
        sign = np.sign(r.delta)
        rows.append({"id": r.pair, "kind": "interaction", "smp_diff": r.delta, "n_in": int(n.sum()), "n_out": 0,
                     "acc_in": int(min(ga)), "acc_out": 0, "testable": ok, "diff": (p[3] - p[2]) - (p[1] - p[0]),
                     "b": beta[3], "lo": lo, "hi": hi, "p": C.wald_p(beta[3], cov[3, 3]),
                     "pass": bool(ok and ((sign > 0 and lo > 0) or (sign < 0 and hi < 0)))})
    return pd.DataFrame(rows, columns=["id", "kind", "smp_diff", "n_in", "n_out", "acc_in", "acc_out", "testable", "diff",
                                       "b", "lo", "hi", "p", "pass"])


def compute(dryrun: bool) -> None:
    t0 = time.time()
    out = C.out_dir("tiktok_self", dryrun)
    a_dir = C.out_dir("smp", dryrun)
    meta = {"dryrun": dryrun, "started": C.stamp(), "plan_sha256": C.sha256(C.PLAN_FILE)}
    df, bins = load(dryrun)
    cands = {c["id"]: c for c in C.candidates(bins)}
    reg = pd.read_csv(a_dir / "pr_regions.csv")
    inter = pd.read_csv(a_dir / "pr_inter.csv")
    regions = reg[reg["region_A"] & (reg["family"] == "main")]
    inters = inter[inter["inter_A"]]
    code_test = False
    if dryrun and regions.empty:
        regions, code_test = reg[reg["family"] == "main"].nsmallest(3, "p"), True
    if dryrun and inters.empty:
        inters = inter.nsmallest(2, "p")
    meta["code_test_regions"] = code_test
    step0_file = C.SELF_RES / "pr_step0_b1.csv"
    if not step0_file.exists():
        raise SystemExit("run --step0 first (plan 5.5: MDE before any label-based computation)")
    mde = pd.read_csv(step0_file).set_index("id")["mde_b1"]
    nodur = {"video_duration"}

    print("4.4b check ...", flush=True)
    check_b(df, regions, inters, cands, bins).to_csv(out / "pr_checkb.csv", index=False)
    print("B1-B3 ...", flush=True)
    b1 = b1_table(df, regions, cands, bins, nodur, mde)
    b1.to_csv(out / "pr_b1.csv", index=False)
    b2, b2t = b2_table(df, nodur)
    b2.to_csv(out / "pr_b2.csv", index=False)
    b2t.to_csv(out / "pr_b2_tertiles.csv", index=False)
    b3 = b3_table(df, nodur)
    b3.to_csv(out / "pr_b3.csv", index=False)

    # 5.6 sensitivities: report verdicts that change
    print("5.6 sensitivities ...", flush=True)
    df["label_w"] = within_account_top(df, df["z_acc"]).to_numpy()
    df["label_w_nodur"] = within_account_top(df, df["z_acc_nodur"]).to_numpy()
    wtop = {"with_duration": "label_w", "no_duration": "label_w_nodur"}
    nop = df[df["entry_route"] != "pilot"].reset_index(drop=True)
    sens = []
    for name, d, nd, lo in [("within_account_top", df, nodur, wtop), ("no_pilot", nop, nodur, None),
                            ("nodur_duration_linked", df, nodur | set(C.DUR_LINKED), None)]:
        s1 = b1_table(d, regions, cands, bins, nd, mde, lo)
        s2, _ = b2_table(d, nd, lo, boot=True)
        s3 = b3_table(d, nd, lo)
        for x, base, key, col in [(s1, b1, "id", "b1_pass"), (s2, b2, "feature", "dev_B2"), (s3, b3, "pair", "inter_B")]:
            m = base.set_index(key)[col]
            for r in x.itertuples():
                k = getattr(r, key)
                sens.append({"sensitivity": name, "test": col, "id": k, "main": bool(m.get(k, False)),
                             "sens": bool(getattr(r, col)), "changed": bool(m.get(k, False)) != bool(getattr(r, col)),
                             "stat": getattr(r, "slope", getattr(r, "b_int", np.nan)),
                             "gap": getattr(r, "gap", getattr(r, "delta", getattr(r, "within_gap", np.nan))),
                             "q": getattr(r, "q", getattr(r, "p", np.nan))})
    pd.DataFrame(sens).to_csv(out / "pr_sens_b.csv", index=False)
    meta["n_no_pilot"], meta["accounts_no_pilot"] = len(nop), int(nop["handle"].nunique())

    # 7 null B: one joint within-account permutation of the four label columns per draw
    print("null B ...", flush=True)
    t1 = time.time()
    codes, _ = pd.factorize(df["handle"])
    u1 = [(B1Unit(df, cands[r.id], bins, feat_variant(cands[r.id]["feature"], nodur)), np.sign(r.diff)) for r in regions.itertuples()]
    u2 = [B2Unit(df, f, feat_variant(f, nodur)) for f in C.FEATURES]
    u3 = [B3Unit(df, a, b, "with_duration") for a, b in C.PAIRS]
    cols = {c: df[c].to_numpy(float) for c in LABEL_COLS}
    rng = np.random.default_rng(SEED)
    nrow, b1_hits, b2_p = [], np.zeros(len(u1)), []
    for i in range(C.N_NULL):
        perm = C.within_perm(codes, rng)
        y = {c: v[perm] for c, v in cols.items()}
        hit = np.array([u.test(y[zl(u.variant)[0]], s)["pass"] for u, s in u1], bool)
        b1_hits += hit
        n1 = int(hit.sum())
        r2 = pd.DataFrame([u.test(y[Z[u.variant][0]], y[Z[u.variant][1]], boot=False) for u in u2])
        b2_p.append(r2["p"].to_numpy(float))
        r2["q"] = C.bh(r2["p"].to_numpy(float))
        n2 = int(((r2["q"] < C.ALPHA) & (r2["gap"].abs() >= C.D1) & (np.sign(r2["gap"]) == np.sign(r2["slope"]))).sum())
        r3 = pd.DataFrame([u.test(y["z_acc"], y["label_acc"]) for u in u3])
        r3["q"] = C.bh(r3["p"].to_numpy(float))
        n3 = int(((r3["q"] < C.ALPHA) & (r3["delta"].abs() >= C.D1) & (np.sign(r3["delta"]) == np.sign(r3["b_int"]))).sum())
        nrow.append({"perm": i, "n_b1": int(n1), "n_b2": n2, "n_b3": n3, "n_q_b2": int((r2["q"] < C.ALPHA).sum())})
    null = pd.DataFrame(nrow)
    # stop rule (appendix 1, R27): FWER over the two BH families (B2, B3); B1 (one uncorrected test per region A)
    # gets its own null pass rate per region; the combined rate is reported too
    null["any"] = (null["n_b2"] + null["n_b3"]) > 0
    null["any_with_b1"] = (null["n_b1"] + null["n_b2"] + null["n_b3"]) > 0
    null.to_csv(out / "pr_null_b.csv", index=False)
    meta["fwer"] = float(null["any"].mean())
    meta["fwer_with_b1"] = float(null["any_with_b1"].mean())
    b1["null_pass_rate"] = b1_hits / C.N_NULL if len(b1) else []
    b1.to_csv(out / "pr_b1.csv", index=False)
    meta["b1_null_rate_max"] = float(b1["null_pass_rate"].max()) if len(b1) else np.nan
    pd.DataFrame({"feature": C.FEATURES, "null_p05_rate": (np.array(b2_p) < C.ALPHA).mean(0)}
                 ).to_csv(out / "pr_null_b2_calibration.csv", index=False)
    meta["null_seconds"] = time.time() - t1
    meta["n_videos"], meta["n_accounts"] = len(df), int(df["handle"].nunique())
    meta["seconds"] = time.time() - t0
    meta["finished"] = C.stamp()
    C.save_json(meta, out / "pr_meta.json")
    print(f"done in {meta['seconds'] / 60:.1f} min; FWER B {meta['fwer']:.3f}")


def main() -> None:
    def extra(ap):
        ap.add_argument("--step0", action="store_true", help="plan 5.5: MDE with pseudo outcomes (lock 1 only)")
    a = C.pr_args("Practical ranges - pipeline B (self-collected set)", extra)
    if a.step0:
        step0()
        return
    if not a.report_only:
        compute(a.dryrun)
    C.write_report(a.dryrun)


if __name__ == "__main__":
    main()
