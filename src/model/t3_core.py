"""Shared pieces of the frozen TikTok analysis (reports/analysis_plan_tiktok_self.md sections 4, 6, 7).

Reuses the SMP model code unchanged (h1_ablation: LGB_PARAMS, configs, fold_pcas, fold_design; h2_beat: fit,
slope_at_m1; bootstrap.user_bootstrap) and the hashed label specification (acc_label). Nothing here changes
SMP behaviour: SMP modules are only imported.

* `Data`: model table + sensitivity flags + account deviation d (any acc_label variant).
* `fold_fit`: out-of-fold labels and LightGBM predictions. Labels are fit inside each fold: train rows of fold k
  get z / label from the labeler fit on fold k's training part, test rows likewise (plan 3.1 step 7, A4 =
  acc_label.fold_labels). R-acc: AccLabeler on d; R-smp: ExpectedLabeler on log10(views).
* `h1_metrics`: plan 4.3 items 1-6 (pooled / between / within / per-account-mean ΔAUC, Δρ, MDE), one set of
  account-bootstrap resamples (2,000, seed 42) for every statistic.
* `h2_sample`, `h2_slope`: plan 4.6 (= PLAN.md 1.1) with z from a TikTok label source.
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.extract.common import DATASET, RESULTS, ROOT
from src.labeling import acc_label as A
from src.labeling.expected_label import N_FOLDS, ExpectedLabeler
from src.labeling.music_score import HAIKU_FILE, m_score
from src.labeling.plan_lock import require_plan_lock
from src.labeling.t2_labels import LABELS_FILE, pct, vi, vint
from src.labeling.vlm_classify import load_results
from src.model.bootstrap import N_BOOT, ci95, user_bootstrap
from src.model.features import TABLE, dev_rows, feature_groups, near_constant
from src.model.h1_ablation import LGB_PARAMS, configs, fold_design, fold_pcas
from src.model.h2_beat import fit as ols_fit, slope_at_m1
from src.model.label_source import tiktok_sources

if DATASET != "tiktok_self":
    raise SystemExit("t3_* modules are for SVV_DATASET=tiktok_self")

FOLD = "fold_s42"
FOLD_SEEDS = [f"fold_s{s}" for s in A.FOLD_SEEDS]
SRC = tiktok_sources(FOLD)
LABELERS = {"r_acc": A.AccLabeler, "r_smp": ExpectedLabeler}
OUT = RESULTS
OUT.mkdir(parents=True, exist_ok=True)
MDE_K = 1.96 + 0.84
SIGNAL_MIN = 0.01
H2_FORMULA = "{y} ~ {x} * M + log_duration * M + cut_rate * M"
H2_FORMULA_NODUR = "{y} ~ {x} * M + cut_rate * M"   # SMP's no-duration H2 version (p3_h2.md)
FLAGS = ["pid", "handle", "market", "stratum", "entry_route", "is_seed_tag", "flag_reupload", "over_90s", "followers"]
LABEL_VI = {"r_acc": "R-acc", "r_smp": "R-smp"}
VARIANT_VI = {"with_duration": "có thời lượng", "no_duration": "không thời lượng"}
CMD = "$env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.{mod} --plan-locked"


def locked_args(desc: str, extra=None) -> argparse.Namespace:
    """Every entry point refuses to run without --plan-locked (sha256 check of PLAN.md section 7)."""
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--plan-locked", action="store_true", help="verify the PLAN.md section 7 sha256 lock (required)")
    if extra:
        extra(ap)
    a = ap.parse_args()
    if not a.plan_locked:
        raise SystemExit("confirmatory analysis runs only under the frozen plan: pass --plan-locked")
    require_plan_lock()
    return a


def main_cfg(groups: dict) -> dict:
    return {"baseline": (True, []), "all": (True, list(groups))}


# ------------------------------------------------------------------ data
class Data:
    """Model table (features, controls, fold_s42..46) + flags of the analysis sample + listing views."""

    def __init__(self):
        self.table = pd.read_parquet(TABLE)
        self.groups = feature_groups(self.table)
        self.dropped = list(near_constant(dev_rows(self.table)).query("drop")["feature"])
        self.sample = A.analysis_sample()
        listing = A.load_listing(with_views=True)
        self.ref = A.reference_set(listing, A.load_accounts())
        self.views = listing.set_index("id")["view_count"]
        b = self.table.merge(self.sample[FLAGS], on="pid", validate="1:1")
        if not (b["handle"] == b["uid"]).all():
            raise SystemExit("model table / analysis sample handle mismatch")
        self.base = b

    def deviation(self, **kw) -> pd.DataFrame:
        """acc_label.account_deviation of the analysis sample (centre / scale / rng = sensitivity variants)."""
        return A.account_deviation(self.sample, self.ref, self.views, **kw)

    def frame(self, devn: pd.DataFrame) -> pd.DataFrame:
        d = self.base.merge(devn[["pid", "d", "s_a", "log_views"]], on="pid", validate="1:1")
        return d.sort_values("pid").reset_index(drop=True)

    def main_frame(self) -> pd.DataFrame:
        """Main-variant frame, checked against the section 5 labels file (same d and log10 views)."""
        df = self.frame(self.deviation())
        lab = pd.read_parquet(LABELS_FILE).set_index("pid").loc[df["pid"]]
        if not (np.allclose(lab["d"], df["d"]) and np.allclose(lab["log_views"], df["log_views"])):
            raise SystemExit("account deviation differs from data/labels_tiktok_self/labels.parquet")
        return df


# ------------------------------------------------------------------ out-of-fold fits
def fold_fit(dev: pd.DataFrame, label: str, variant: str, cfg: dict, groups: dict, fold: str = FOLD,
             top: float = A.TOP, within: bool = False, reg: tuple = ()) -> pd.DataFrame:
    """OOF z, label and predictions of every configuration in cfg (+ LightGBM regression on z for `reg`).

    Rows with a missing target (d = NaN, sensitivity 10d) are dropped first. within=True: label = top 20 % within
    each account (acc_label.within_account_top) on the fold-k labeler's z, train and test alike (sensitivity 10c);
    accounts with < 5 videos get no label and are left out of training and evaluation."""
    src = SRC[label]
    dev = dev[dev[src.target].notna()].reset_index(drop=True)
    controls = src.controls[variant]
    y = dev[src.target].to_numpy(float)
    cols = ["label", "z", *cfg, *[f"reg_{c}" for c in reg]]
    out = pd.DataFrame(index=dev.index, columns=cols, dtype=float)
    for k in range(N_FOLDS):
        tr, te = (dev[fold] != k).to_numpy(), (dev[fold] == k).to_numpy()
        if not te.any():
            continue
        lab = LABELERS[label](variant, top).fit(dev[tr], y[tr])
        ztr, zte = lab.residual(dev[tr], y[tr]), lab.residual(dev[te], y[te])
        if within:
            ltr = A.within_account_top(dev[tr], pd.Series(ztr, index=dev.index[tr])).to_numpy()
            lte = A.within_account_top(dev[te], pd.Series(zte, index=dev.index[te])).to_numpy()
        else:
            ltr, lte = (ztr >= lab.threshold_).astype(int), (zte >= lab.threshold_).astype(float)
        out.loc[te, "label"], out.loc[te, "z"] = lte, zte
        keep = ~np.isnan(np.asarray(ltr, float))
        pcas = fold_pcas(dev, tr, te)
        for name in dict.fromkeys([*cfg, *reg]):
            xtr, xte = fold_design(dev, tr, te, controls, cfg[name], groups, pcas)
            if name in cfg:
                if keep.all():
                    m = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr, ltr)
                else:
                    m = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr[keep], ltr[keep].astype(int))
                out.loc[te, name] = m.predict_proba(xte)[:, 1]
            if name in reg:
                out.loc[te, f"reg_{name}"] = lgb.LGBMRegressor(**LGB_PARAMS).fit(xtr, ztr).predict(xte)
    out.insert(0, "pid", dev["pid"].to_numpy())
    out.insert(1, "handle", dev["handle"].to_numpy())
    return out


# ------------------------------------------------------------------ H1 metrics (plan 4.3)
def _auc(y, p) -> float:
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def h1_metrics(pred: pd.DataFrame, a: str = "all", b: str = "baseline", rho: bool = False,
               n: int = N_BOOT, light: bool = False) -> tuple[dict, np.ndarray]:
    """Plan 4.3: pooled / between / within / per-account-mean AUC of a and b and their Δ (a - b), Δρ (rho), MDE.

    Account bootstrap: user_bootstrap over handles (2,000, seed 42); every statistic uses the same resamples;
    draws with one class only are skipped. light=True: pooled and per-account-mean only (sensitivities)."""
    p = pred[pred["label"].notna() & pred[a].notna()].reset_index(drop=True)
    y = p["label"].to_numpy(int)
    g = p["handle"].to_numpy()
    pa, pb = p[a].to_numpy(float), p[b].to_numpy(float)
    ma = p.groupby("handle")[a].transform("mean").to_numpy()
    mb = p.groupby("handle")[b].transform("mean").to_numpy()
    wa, wb = pa - ma, pb - mb
    # per-account AUC, weight n_pos * n_neg (accounts with both classes); spread over rows so a drawn account
    # with multiplicity c contributes c * w_a: row weight w_a / n_a
    acc = p.assign(y=y).groupby("handle").agg(n=("y", "size"), pos=("y", "sum"))
    acc["w"] = acc["pos"] * (acc["n"] - acc["pos"])
    acc = acc[acc["w"] > 0]
    acc["auc_a"] = [_auc(y[g == h], pa[g == h]) for h in acc.index]
    acc["auc_b"] = [_auc(y[g == h], pb[g == h]) for h in acc.index]
    rw = pd.Series(g).map(acc["w"] / acc["n"]).fillna(0).to_numpy()
    rwa = rw * pd.Series(g).map(acc["auc_a"]).fillna(0).to_numpy()
    rwb = rw * pd.Series(g).map(acc["auc_b"]).fillna(0).to_numpy()
    if rho:
        z, ra, rb = p["z"].to_numpy(float), p[f"reg_{a}"].to_numpy(float), p[f"reg_{b}"].to_numpy(float)

    def pam(idx):
        s = rw[idx].sum()
        return (rwa[idx].sum() / s, rwb[idx].sum() / s) if s > 0 else (np.nan, np.nan)

    def stats(idx, full=False):
        yi = y[idx]
        if yi.min() == yi.max():
            return None
        aa, ab = pam(idx)
        v = [_auc(yi, pa[idx]), _auc(yi, pb[idx]), aa, ab]
        if not light:
            v += [_auc(yi, ma[idx]), _auc(yi, mb[idx]), _auc(yi, wa[idx]), _auc(yi, wb[idx])]
        if rho:
            v += [spearmanr(ra[idx], z[idx])[0], spearmanr(rb[idx], z[idx])[0]]
        return v

    names = ["pooled", "per_account"] + ([] if light else ["between", "within"]) + (["rho"] if rho else [])
    point = np.array(stats(np.arange(len(y))), float)
    draws = user_bootstrap(g, stats, n)
    out = {"n_videos": len(p), "n_accounts": int(pd.Series(g).nunique()), "n_pos": int(y.sum()),
           "n_accounts_both": int(len(acc))}
    dcols = []
    for i, nm in enumerate(names):
        out[f"{nm}_{a}"], out[f"{nm}_{b}"] = point[2 * i], point[2 * i + 1]
        d = draws[:, 2 * i] - draws[:, 2 * i + 1]
        out[f"d_{nm}"] = point[2 * i] - point[2 * i + 1]
        out[f"d_{nm}_lo"], out[f"d_{nm}_hi"] = ci95(d[~np.isnan(d)])
        dcols.append(d)
    out["boot_sd_pooled"] = float(np.std(dcols[0], ddof=1))
    out["mde"] = MDE_K * out["boot_sd_pooled"]
    out["n_draws"] = len(draws)
    return out, np.column_stack(dcols)


def h1_verdict(m: dict) -> dict:
    """Criteria (3) and (4) of plan 4.3 and the Δρ consistency note (5)."""
    c3 = m["d_pooled_lo"] > 0 and m["d_pooled"] >= SIGNAL_MIN
    weak = m["d_pooled_lo"] > 0 and m["d_pooled"] < SIGNAL_MIN
    c4 = c3 and m["d_per_account_lo"] > 0
    r = {"c3": c3, "weak": weak, "c4": c4}
    if "d_rho" in m:
        auc_pos, rho_pos = m["d_pooled_lo"] > 0, m["d_rho_lo"] > 0
        r["rho_conflict"] = auc_pos != rho_pos or (m["d_pooled_hi"] < 0) != (m["d_rho_hi"] < 0)
    return r


def h1_verdict_text(m: dict) -> str:
    v = h1_verdict(m)
    ci = f"[{vi(m['d_pooled_lo'], 4, True)}; {vi(m['d_pooled_hi'], 4, True)}]"
    if v["c4"]:
        return ("đạt tiêu chí (3) và (4): **nội dung giúp đoán video vượt chính tài khoản** (tương quan, không nhân quả)")
    if v["c3"]:
        return ("đạt tiêu chí (3) nhưng không đạt (4): **tín hiệu chủ yếu nằm ở khác biệt giữa tài khoản (kiểu tài khoản), "
                "chưa thấy trong cùng tài khoản**")
    if v["weak"]:
        return f"tín hiệu yếu (CI95% {ci} không chứa 0 nhưng ΔAUC < 0,01)"
    return (f"chưa phát hiện (CI95% {ci} chứa 0): **dữ liệu loại trừ được ΔAUC lớn hơn {vi(m['d_pooled_hi'], 4, True)}**; "
            "không có nghĩa là nội dung không có tác dụng")


# ------------------------------------------------------------------ H2 (plan 4.6 = PLAN.md 1.1)
_M_CACHE: dict = {}


def m_frame() -> pd.DataFrame:
    """M = (H + R) / 2 (Haiku v6 of this dataset + feature rule), as h2_beat.load_sample."""
    if "m" not in _M_CACHE:
        haiku = load_results(HAIKU_FILE).set_index("pid")
        ms = m_score(haiku)
        ms["haiku_conf"] = haiku.loc[ms.index, "edited_to_music_confidence"].astype(int)
        _M_CACHE["m"] = ms
    return _M_CACHE["m"]


def h2_sample(dev: pd.DataFrame, label: str = "r_acc", fold: str = FOLD) -> pd.DataFrame:
    """h2_beat.load_sample with a TikTok label source: OOF z / z_nodur on all rows of dev (labeler fit on the
    other folds of dev), then posts with >= 3 cuts and M; rows missing a model variable dropped."""
    src = SRC[label] if fold == FOLD else tiktok_sources(fold)[label]
    dev = dev[dev[src.target].notna()].reset_index(drop=True)
    dev["z"] = src.oof_gap(dev, "with_duration")
    dev["z_nodur"] = src.oof_gap(dev, "no_duration")
    s = dev[dev["has_cuts"] == 1].merge(m_frame(), left_on="pid", right_index=True, how="left")
    return s.dropna(subset=["beat_cut_R", "M", "z", "cut_rate", "log_duration"]).reset_index(drop=True)


def h2_slope(s: pd.DataFrame, nodur: bool = False, boot: bool = True, x: str = "beat_cut_R") -> dict:
    """Slope of x at M = 1 (OLS, cluster SE by account) + account-bootstrap CI (2,000, seed 42) and draws."""
    y = "z_nodur" if nodur else "z"
    f = (H2_FORMULA_NODUR if nodur else H2_FORMULA).format(y=y, x=x)
    res = ols_fit(s, f, group="uid")
    out = {"formula": f, "n": len(s), "n_accounts": int(s["uid"].nunique()), "slope": slope_at_m1(res, x),
           "sd_x": float(s[x].std()), "sd_z": float(s[y].std()), "res": res}
    if boot:
        import statsmodels.formula.api as smf
        draws = user_bootstrap(s["uid"], lambda idx: slope_at_m1(smf.ols(f, s.iloc[idx]).fit(), x))
        out["lo"], out["hi"] = ci95(draws)
        out["draws"] = draws
    return out


def fmt_ci(lo: float, hi: float, nd: int = 3) -> str:
    return f"[{vi(lo, nd, True)}; {vi(hi, nd, True)}]"


__all__ = ["A", "CMD", "Data", "FOLD", "FOLD_SEEDS", "LABEL_VI", "N_BOOT", "OUT", "ROOT", "SRC", "VARIANT_VI",
           "configs", "fmt_ci", "fold_fit", "h1_metrics", "h1_verdict", "h1_verdict_text", "h2_sample", "h2_slope",
           "locked_args", "main_cfg", "pct", "vi", "vint"]
