"""Practical reference ranges, pipeline A - between-channel map on SMP dev (plan sections 4.1-4.4a, 7).

  4.1 LightGBM "actionable" model: controls + the 28 features (+ tempo_peak_ratio; no video_duration in the
      with-duration version), LGB_PARAMS, the 5 dev folds of H1, label fit inside each fold through
      h1_ablation.run_variant. The OOF labels must equal data/results/h1_oof.parquet (else stop).
      Actionable share = (AUC_act - AUC_base) / (AUC_all - AUC_base), paired user bootstrap.
  4.2 Fixed candidate regions per feature (pr_common.candidates), logistic y ~ in_region with cluster SE by
      user (Wald), BH per family (main 22 features / secondary 6), the four region-A criteria (q, |diff| >= 5
      points, ALE same sign, same sign in >= 4/5 test folds). Descriptive: rates by bin and form, MDE by form.
      Committed sensitivity: the 4 duration-linked features with the no-duration label.
  4.3 Eight pre-registered visual x audio pairs: difference-in-differences on the 4 corner cells of the
      3 x 3 tertile table, logistic interaction Wald (cluster by user), BH over 8; descriptive 3 x 3 tables
      (overall, music_edit, performance), 2-D ALE, SHAP interaction strength; exploratory ranking of all
      visual x audio pairs by SHAP interaction (not pre-registered).
  4.4a Holdout check (post hoc, descriptive): same comparisons with label_dev from p3_holdout_pred.parquet.
  7   Null (200 block permutations of the OOF labels within folds, ALE kept from the real model) and positive
      control (5 random features x 20 injected +5-point effects).

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.pr_smp --dryrun          # permuted popularity
    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.pr_smp --plan-locked     # real run (lock 1 + 2)
    ... --report-only   # rewrite the report from result files
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score

from src.extract.common import DATASET, SEED
from src.model import pr_common as C
from src.model.bootstrap import ci95, user_bootstrap
from src.model.features import TABLE
from src.model.h1_ablation import LGB_PARAMS, run_variant
from src.model.label_source import SMP, smp_dev

if DATASET != "smp":
    raise SystemExit("pr_smp runs on SMP (SVV_DATASET=smp)")

VARIANTS = ["with_duration", "no_duration"]
PRED_TOL = 1e-12


def model_cols(variant: str) -> list[str]:
    feats = [f for f in C.FEATURES if not (variant == "with_duration" and f == "video_duration")]
    return feats + ["tempo_peak_ratio"]


# ------------------------------------------------------------------ data and labels
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    table = pd.read_parquet(TABLE)
    dev = smp_dev(table)                          # dev rows + popularity; holdout never read here
    hold = table[table["split"] == "holdout"].reset_index(drop=True)
    return table, dev, hold


def check_labels_real(dev: pd.DataFrame) -> dict:
    """Labels-only refit (real popularity, no features) vs h1_oof.parquet: used by the dry run (plan 9.4)."""
    h1 = pd.read_parquet(C.H1_OOF)
    y = dev["popularity"].to_numpy(float)
    out = {}
    for v in VARIANTS:
        lab = np.full(len(dev), np.nan)
        for tr, te in SMP.folds(dev):
            lab[te] = SMP.labeler(v).fit(dev[tr], y[tr]).label(dev[te], y[te])
        ref = h1[h1["variant"] == v].set_index("pid").loc[dev["pid"], "label"].to_numpy(float)
        out[v] = int((lab != ref).sum())
    if any(out.values()):
        raise SystemExit(f"OOF labels refit differ from h1_oof.parquet: {out}")
    return out


def fit_variant(dev: pd.DataFrame, variant: str) -> dict:
    """4.1 for one label variant: run_variant OOF (label + prediction) and the 5 fold models (same steps)."""
    cols = model_cols(variant)
    groups, cfg = {"act": cols}, {"act": (True, ["act"])}
    pred = run_variant(dev, variant, groups, cfg, SMP)
    controls = SMP.controls[variant]
    y = dev[SMP.target].to_numpy(float)
    models, own = [], np.full(len(dev), np.nan)
    for tr, te in SMP.folds(dev):
        lab = SMP.labeler(variant).fit(dev[tr], y[tr])
        xtr, xte = dev.loc[tr, controls + cols].copy(), dev.loc[te, controls + cols].copy()
        m = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr, lab.label(dev[tr], y[tr]))
        own[te] = m.predict_proba(xte)[:, 1]
        models.append((m, te, xte))
    diff = float(np.nanmax(np.abs(own - pred["act"].to_numpy(float))))
    if diff > PRED_TOL:
        raise SystemExit(f"fold models do not reproduce run_variant ({variant}): max diff {diff}")
    return {"label": pred["label"].to_numpy(float), "pred": pred["act"].to_numpy(float), "models": models,
            "pred_check": diff}


def act_share(dev: pd.DataFrame, fits: dict) -> pd.DataFrame:
    """(AUC_act - AUC_base) / (AUC_all - AUC_base) on OOF; base / all predictions from h1_oof.parquet."""
    h1 = pd.read_parquet(C.H1_OOF)
    users = dev["uid"].to_numpy()
    rows = []
    for v in VARIANTS:
        h = h1[h1["variant"] == v].set_index("pid").loc[dev["pid"]]
        y = fits[v]["label"].astype(int)
        pb, pa, pc = h["baseline"].to_numpy(float), h["all"].to_numpy(float), fits[v]["pred"]

        def stat(idx):
            yy = y[idx]
            if yy.min() == yy.max():
                return None
            b, a, c = roc_auc_score(yy, pb[idx]), roc_auc_score(yy, pa[idx]), roc_auc_score(yy, pc[idx])
            return [c - b, a - b, (c - b) / (a - b) if a != b else np.nan]
        point = stat(np.arange(len(y)))
        draws = np.asarray(user_bootstrap(users, stat), float)
        r = {"variant": v, "auc_base": roc_auc_score(y, pb), "auc_all": roc_auc_score(y, pa),
             "auc_act": roc_auc_score(y, pc), "d_act": point[0], "d_all": point[1], "share": point[2]}
        for i, nm in enumerate(["d_act", "d_all", "share"]):
            d = draws[:, i]
            r[f"{nm}_lo"], r[f"{nm}_hi"] = ci95(d[np.isfinite(d)])
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ALE
def ale_curves(dev: pd.DataFrame, fits: dict) -> dict:
    """Per variant and feature: edges (20-quantile grid over valid dev rows) and the fold-mean uncentred ALE."""
    out = {}
    for v in VARIANTS:
        cols = model_cols(v)
        out[v] = {}
        for f in C.FEATURES:
            if f not in cols:
                continue
            ok = C.valid(dev, f)
            edges = C.ale_grid(dev.loc[ok, f].to_numpy(float))
            curves = []
            for m, te, xte in fits[v]["models"]:
                cur, _ = C.ale_fold(m, xte, f, edges, ok[te])
                curves.append(cur)
            out[v][f] = {"edges": edges.tolist(), "ale": np.mean(curves, axis=0).tolist()}
    return out


def ale_effect(ale: dict, dev: pd.DataFrame, c: dict, base: np.ndarray, inside: np.ndarray) -> float:
    """Mean ALE in the region minus mean ALE over the compared rows (criterion 3)."""
    a = ale[c["label_variant"]].get(c["feature"])
    if a is None:
        return np.nan
    vals = C.ale_values(np.asarray(a["edges"]), np.asarray(a["ale"]), dev.loc[base, c["feature"]].to_numpy(float))
    return float(vals[inside[base]].mean() - vals.mean())


# ------------------------------------------------------------------ region tests (4.2)
class CandTest:
    """One candidate on fixed rows; .run(y) scores any label vector fast (used by the nulls)."""

    def __init__(self, c: dict, code: np.ndarray, ucodes: np.ndarray, n_users: int, fold: np.ndarray | None):
        base, inside = C.cand_masks(code, c)
        self.c, self.base, self.inside = c, base, inside
        self.idx = np.where(base)[0]
        self.x = inside[base].astype(int)
        self.g, self.n_users = ucodes[base], n_users
        self.fold = fold[base] if fold is not None else None

    def run(self, y: np.ndarray) -> dict:
        yy = y[self.idx]
        n_in, n_out = int(self.x.sum()), int(len(self.x) - self.x.sum())
        if n_in == 0 or n_out == 0:
            return {"n_in": n_in, "n_out": n_out, "rate_in": np.nan, "rate_out": np.nan, "diff": np.nan, "b": np.nan,
                    "p": np.nan, "folds_same": 0}
        beta, cov = C.sat_logit(yy, self.x, C.X_ONE, self.g, self.n_users)
        r_in, r_out = yy[self.x == 1].mean(), yy[self.x == 0].mean()
        out = {"n_in": n_in, "n_out": n_out, "rate_in": r_in, "rate_out": r_out, "diff": r_in - r_out,
               "b": beta[1], "p": C.wald_p(beta[1], cov[1, 1])}
        if self.fold is not None:
            cell = self.fold * 2 + self.x
            n = np.bincount(cell, minlength=10).reshape(5, 2)
            s = np.bincount(cell, yy, minlength=10).reshape(5, 2)
            with np.errstate(invalid="ignore", divide="ignore"):
                fd = s[:, 1] / n[:, 1] - s[:, 0] / n[:, 0]
            out["fold_diffs"] = fd
            out["folds_same"] = int((np.sign(fd) == np.sign(out["diff"])).sum())
        return out


def region_flags(res: list[dict], ale_eff: np.ndarray) -> pd.DataFrame:
    """BH per family + the four criteria, from a list of run() results (aligned with candidates)."""
    t = pd.DataFrame(res)
    t["q"] = np.nan
    for fam in ["main", "secondary"]:
        m = (t["family"] == fam).to_numpy()
        t.loc[m, "q"] = C.bh(t.loc[m, "p"].to_numpy(float))
    t["ale_eff"] = ale_eff
    t["c1"] = t["q"] < C.ALPHA
    t["c2"] = t["diff"].abs() >= C.D1
    t["c3"] = np.sign(t["ale_eff"]) == np.sign(t["diff"])
    t["c4"] = t["folds_same"] >= C.FOLDS_SAME_MIN
    t["region_noale"] = t["c1"] & t["c2"] & t["c4"]
    t["region_A"] = t["region_noale"] & t["c3"]
    return t


def run_family(tests: list[CandTest], ylab: dict[str, np.ndarray]) -> list[dict]:
    out = []
    for t in tests:
        r = t.run(ylab[t.c["label_variant"]])
        r.update({"id": t.c["id"], "feature": t.c["feature"], "cand": t.c["cand"], "family": t.c["family"]})
        out.append(r)
    return out


# ------------------------------------------------------------------ interactions (4.3)
class PairTest:
    """Corner-cell DiD of one pair on fixed rows (tertiles of SMP dev)."""

    def __init__(self, df: pd.DataFrame, a: str, b: str, bins: dict, ucodes: np.ndarray, n_users: int):
        ta, tb = C.tertile_code(df, a, bins[a]), C.tertile_code(df, b, bins[b])
        self.ta, self.tb = ta, tb
        corner = np.isin(ta, [0, 2]) & np.isin(tb, [0, 2])
        self.idx = np.where(corner)[0]
        self.cell = (2 * (ta[corner] == 2) + (tb[corner] == 2)).astype(int)
        self.g, self.n_users = ucodes[corner], n_users

    def run(self, y: np.ndarray) -> dict:
        yy = y[self.idx]
        n = np.bincount(self.cell, minlength=4)
        s = np.bincount(self.cell, yy, minlength=4)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = s / n
        delta = (p[3] - p[2]) - (p[1] - p[0])
        beta, cov = C.sat_logit(yy, self.cell, C.X_INT, self.g, self.n_users)
        return {"delta": delta, "b_int": beta[3], "p": C.wald_p(beta[3], cov[3, 3]), "n_cells": n.tolist(),
                "rates": p.tolist()}


def delta_ci(pt: PairTest, y: np.ndarray, users: np.ndarray) -> tuple[float, float]:
    codes, cnt = C.boot_counts(users[pt.idx])
    yy = y[pt.idx]
    cols = np.column_stack([(pt.cell == k) for k in range(4)] + [(pt.cell == k) * yy for k in range(4)]).astype(float)
    t = cnt @ C.group_sums(codes, cnt.shape[1], cols)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = t[:, 4:] / t[:, :4]
    return C.ci_from((p[:, 3] - p[:, 2]) - (p[:, 1] - p[:, 0]))


def cells9(df: pd.DataFrame, pt: PairTest, y: np.ndarray, users: np.ndarray, mask: np.ndarray, boot: bool) -> list[dict]:
    rows = []
    for i in range(3):
        for j in range(3):
            m = mask & (pt.ta == i) & (pt.tb == j)
            r = {"a_tertile": i, "b_tertile": j, "n": int(m.sum()), "n_users": int(pd.Series(users[m]).nunique()),
                 "rate": float(y[m].mean()) if m.any() else np.nan}
            if boot and m.sum() >= C.MIN_CELL_FORM:
                codes, cnt = C.boot_counts(users[m])
                t = cnt @ C.group_sums(codes, cnt.shape[1], np.column_stack([np.ones(m.sum()), y[m]]))
                r["ci_lo"], r["ci_hi"] = C.ci_from(t[:, 1] / t[:, 0])
            rows.append(r)
    return rows


def shap_interactions(fits: dict) -> tuple[pd.DataFrame, list[str]]:
    """Mean |SHAP interaction| matrix (with-duration models, test rows of each fold, pooled)."""
    tot, n, cols = None, 0, None
    for m, te, xte in fits["with_duration"]["models"]:
        iv = shap.TreeExplainer(m).shap_interaction_values(xte)
        if isinstance(iv, list):
            iv = iv[-1]
        iv = np.abs(np.asarray(iv))
        tot = iv.sum(0) if tot is None else tot + iv.sum(0)
        n += iv.shape[0]
        cols = list(xte.columns)
    return pd.DataFrame(tot / n, index=cols, columns=cols), cols


def ale2d(fits: dict, dev: pd.DataFrame, a: str, b: str) -> dict:
    """Second-order ALE (log-odds) on a decile grid, cells pooled over the 5 fold models; descriptive range."""
    ok = C.valid(dev, a) & C.valid(dev, b)
    ea = C.ale_grid(dev.loc[ok, a].to_numpy(float), C.N_ALE2D_GRID)
    eb = C.ale_grid(dev.loc[ok, b].to_numpy(float), C.N_ALE2D_GRID)
    ka, kb = len(ea) - 1, len(eb) - 1
    if ka < 1 or kb < 1:
        return {"range": np.nan}
    s, n = np.zeros((ka, kb)), np.zeros((ka, kb))
    for m, te, xte in fits["with_duration"]["models"]:
        sel = ok[te]
        x = xte.loc[sel]
        i = np.clip(np.searchsorted(ea, x[a].to_numpy(float), side="left"), 1, ka)
        j = np.clip(np.searchsorted(eb, x[b].to_numpy(float), side="left"), 1, kb)
        preds = {}
        for di, dj in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            z = x.copy()
            z[a], z[b] = ea[i - 1 + di], eb[j - 1 + dj]
            preds[(di, dj)] = m.predict(z, raw_score=True)
        d = preds[(1, 1)] - preds[(1, 0)] - preds[(0, 1)] + preds[(0, 0)]
        np.add.at(s, (i - 1, j - 1), d)
        np.add.at(n, (i - 1, j - 1), 1)
    eff = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    surf = np.zeros((ka + 1, kb + 1))
    surf[1:, 1:] = eff.cumsum(0).cumsum(1)
    return {"range": float(surf.max() - surf.min()), "edges_a": ea.tolist(), "edges_b": eb.tolist(), "surface": surf.tolist()}


# ------------------------------------------------------------------ main computation
def compute(dryrun: bool) -> None:
    t0 = time.time()
    out = C.out_dir("smp", dryrun)
    meta = {"dryrun": dryrun, "started": C.stamp(), "plan_sha256": C.sha256(C.PLAN_FILE)}
    table, dev, hold = load()
    bins = C.make_bins(dev)
    C.save_json(bins, C.BINS_FILE)
    step0 = C.SELF_RES / "pr_step0_meta.json"
    if step0.exists() and C.load_json(step0)["bins_sha256"] != C.sha256(C.BINS_FILE):
        raise SystemExit("pr_bins.json differs from the bins used by step 0 (plan 5.5) - stop")
    meta["bins_sha256"] = C.sha256(C.BINS_FILE)
    users = dev["uid"].to_numpy()
    ucodes, uu = pd.factorize(dev["uid"])
    n_users = len(uu)
    fold = dev["fold"].to_numpy(int)
    if dryrun:
        meta["label_check_mismatches"] = check_labels_real(dev)
        rng = np.random.default_rng(SEED)
        dev["popularity"] = dev["popularity"].to_numpy()[rng.permutation(len(dev))]
        meta["dryrun_note"] = "popularity permuted across dev rows (seed 42) before any label is fit"
    print("4.1 models ...", flush=True)
    fits = {v: fit_variant(dev, v) for v in VARIANTS}
    meta["pred_check_max_diff"] = {v: fits[v]["pred_check"] for v in VARIANTS}
    if not dryrun:
        h1 = pd.read_parquet(C.H1_OOF)
        mism = {v: int((h1[h1["variant"] == v].set_index("pid").loc[dev["pid"], "label"].to_numpy(float)
                        != fits[v]["label"]).sum()) for v in VARIANTS}
        meta["label_check_mismatches"] = mism
        if any(mism.values()):
            raise SystemExit(f"OOF labels differ from h1_oof.parquet: {mism} - stop (plan 4.1)")
    lab = {v: fits[v]["label"] for v in VARIANTS}
    pd.DataFrame({"pid": dev["pid"], "uid": users, "fold": fold, "form": dev["form"],
                  "label_wd": lab["with_duration"], "label_nd": lab["no_duration"],
                  "pred_act_wd": fits["with_duration"]["pred"], "pred_act_nd": fits["no_duration"]["pred"]}
                 ).to_parquet(out / "pr_oof.parquet", index=False)
    print("4.1 share ...", flush=True)
    act_share(dev, fits).to_csv(out / "pr_act.csv", index=False)
    print("ALE ...", flush=True)
    ale = ale_curves(dev, fits)
    C.save_json(ale, out / "pr_ale.json")

    # 4.2 regions
    print("4.2 regions ...", flush=True)
    cands = C.candidates(bins)
    codes = {f: C.assign_bins(dev, f, bins[f]) for f in C.FEATURES}
    tests = [CandTest(c, codes[c["feature"]], ucodes, n_users, fold) for c in cands]
    ale_eff = np.array([ale_effect(ale, dev, t.c, t.base, t.inside) for t in tests])
    res = run_family(tests, lab)
    reg = region_flags(res, ale_eff)
    reg["label_variant"] = [c["label_variant"] for c in cands]
    reg["range"] = [C.cand_range(c, bins) for c in cands]
    for k in range(5):
        reg[f"fold{k}_diff"] = [r.get("fold_diffs", [np.nan] * 5)[k] for r in res]
    ci = [C.rate_diff_ci(lab[t.c["label_variant"]][t.idx], t.x.astype(bool), users[t.idx]) for t in tests]
    reg["ci_lo"], reg["ci_hi"] = [x[0] for x in ci], [x[1] for x in ci]
    reg["n_users_in"] = [pd.Series(users[t.idx][t.x == 1]).nunique() for t in tests]
    reg["n_users_out"] = [pd.Series(users[t.idx][t.x == 0]).nunique() for t in tests]
    reg = reg.drop(columns=["fold_diffs"], errors="ignore")
    reg.to_csv(out / "pr_regions.csv", index=False)
    meta["m_main"], meta["m_secondary"] = int((reg["family"] == "main").sum()), int((reg["family"] == "secondary").sum())
    meta["face_frame_bins"] = C.n_value_bins(bins[C.DISCRETE])

    # committed sensitivity: duration-linked features with the no-duration label (and no-duration model ALE)
    sens_cands = [dict(c, label_variant="no_duration") if c["feature"] in C.DUR_LINKED else c for c in cands]
    s_tests = [CandTest(c, codes[c["feature"]], ucodes, n_users, fold) for c in sens_cands]
    s_eff = np.array([ale_effect(ale, dev, t.c, t.base, t.inside) for t in s_tests])
    sens = region_flags(run_family(s_tests, lab), s_eff)
    sens = sens.drop(columns=["fold_diffs"], errors="ignore")
    sens["region_A_main"] = reg["region_A"].to_numpy()
    sens["changed"] = sens["region_A"] != sens["region_A_main"]
    sens[sens["feature"].isin(C.DUR_LINKED) | sens["changed"]].to_csv(out / "pr_regions_sens.csv", index=False)

    # descriptive by form: rate per bin and per-candidate MDE (no tests)
    rows = []
    for f in C.FEATURES:
        v = "no_duration" if f == "video_duration" else "with_duration"
        for form in ["all", *C.FORMS5]:
            fm = np.ones(len(dev), bool) if form == "all" else (dev["form"] == form).to_numpy()
            for b in sorted(set(codes[f][fm])):
                m = fm & (codes[f] == b)
                rows.append({"feature": f, "form": form, "bin": int(b), "n": int(m.sum()), "rate": float(lab[v][m].mean())})
    pd.DataFrame(rows).to_csv(out / "pr_bin_rates.csv", index=False)
    rows = []
    for t in tests:
        y = lab[t.c["label_variant"]]
        for form in C.FORMS5:
            fm = (dev["form"] == form).to_numpy()[t.idx]
            xi, yi = t.x[fm], y[t.idx][fm]
            n_in, n_out = int(xi.sum()), int(len(xi) - xi.sum())
            p = yi.mean() if len(yi) else np.nan
            mde = 2.8 * np.sqrt(p * (1 - p) * (1 / n_in + 1 / n_out)) if n_in and n_out else np.nan
            rows.append({"id": t.c["id"], "form": form, "n_in": n_in, "n_out": n_out,
                         "rate_in": yi[xi == 1].mean() if n_in else np.nan,
                         "rate_out": yi[xi == 0].mean() if n_out else np.nan, "mde": mde})
    pd.DataFrame(rows).to_csv(out / "pr_form_regions.csv", index=False)

    # 4.3 interactions
    print("4.3 interactions ...", flush=True)
    pairs = [PairTest(dev, a, b, bins, ucodes, n_users) for a, b in C.PAIRS]
    shm, _ = shap_interactions(fits)
    shm.to_csv(out / "pr_shap_matrix.csv")
    prow, cell_rows = [], []
    for (a, b), pt in zip(C.PAIRS, pairs):
        r = pt.run(lab["with_duration"])
        rn = pt.run(lab["no_duration"])
        lo, hi = delta_ci(pt, lab["with_duration"], users)
        inter = 2 * shm.loc[a, b]
        a2 = ale2d(fits, dev, a, b)
        prow.append({"pair": f"{a} × {b}", "a": a, "b": b, "delta": r["delta"], "delta_lo": lo, "delta_hi": hi,
                     "b_int": r["b_int"], "p": r["p"], "n_corner": int(sum(r["n_cells"])), "min_corner": int(min(r["n_cells"])),
                     "delta_nodur": rn["delta"], "p_nodur": rn["p"], "shap_inter": inter,
                     "shap_ratio": inter / (shm.loc[a, a] + shm.loc[b, b]), "ale2d_range": a2["range"]})
        for form in ["all", *C.PAIR_FORMS]:
            fm = np.ones(len(dev), bool) if form == "all" else (dev["form"] == form).to_numpy()
            for c9 in cells9(dev, pt, lab["with_duration"], users, fm, boot=(form == "all")):
                cell_rows.append({"pair": f"{a} × {b}", "form": form, **c9})
    inter = pd.DataFrame(prow)
    inter["q"] = C.bh(inter["p"].to_numpy(float))
    inter["inter_A"] = (inter["q"] < C.ALPHA) & (inter["delta"].abs() >= C.D1)
    inter["abs_upper"] = np.maximum(inter["delta_lo"].abs(), inter["delta_hi"].abs())
    inter.to_csv(out / "pr_inter.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(out / "pr_inter_cells.csv", index=False)
    expl = [{"a": a, "b": b, "shap_inter": 2 * shm.loc[a, b], "shap_ratio": 2 * shm.loc[a, b] / (shm.loc[a, a] + shm.loc[b, b]),
             "preregistered": (a, b) in C.PAIRS} for a in C.VISUAL for b in C.AUDIO]
    pd.DataFrame(expl).sort_values("shap_inter", ascending=False).to_csv(out / "pr_shap_pairs.csv", index=False)

    # 7 null A: block permutations within folds, ALE fixed from the fitted model
    print("null A ...", flush=True)
    t1 = time.time()
    bp = C.BlockPerm(fold, users, dev["pid"].rank(method="first").to_numpy())
    rng = np.random.default_rng(SEED)
    nrow = []
    for i in range(C.N_NULL):
        perm = bp.draw(rng)
        yl = {v: lab[v][perm] for v in VARIANTS}
        rr = region_flags(run_family(tests, yl), ale_eff)
        pr = pd.DataFrame([pt.run(yl["with_duration"]) for pt in pairs])
        pr["q"] = C.bh(pr["p"].to_numpy(float))
        n_int = int(((pr["q"] < C.ALPHA) & (pr["delta"].abs() >= C.D1)).sum())
        mm, ms = (rr["family"] == "main"), (rr["family"] == "secondary")
        nrow.append({"perm": i, "n_region_main": int(rr.loc[mm, "region_A"].sum()),
                     "n_region_main_noale": int(rr.loc[mm, "region_noale"].sum()),
                     "n_region_secondary": int(rr.loc[ms, "region_A"].sum()), "n_inter": n_int,
                     "n_q_main": int(rr.loc[mm, "c1"].sum())})
    null = pd.DataFrame(nrow)
    null["any"] = (null["n_region_main"] > 0) | (null["n_inter"] > 0)
    null["any_noale"] = (null["n_region_main_noale"] > 0) | (null["n_inter"] > 0)
    null.to_csv(out / "pr_null.csv", index=False)
    meta["fwer"] = float(null["any"].mean())
    meta["fwer_noale"] = float(null["any_noale"].mean())
    meta["null_seconds"] = time.time() - t1

    # 7 positive control A
    print("positive control A ...", flush=True)
    rng = np.random.default_rng(SEED)
    feats = list(rng.choice(C.MAIN, C.N_POS_FEATS, replace=False))
    by_id = {t.c["id"]: t for t in tests}
    prow = []
    for f in feats:
        k = C.n_value_bins(bins[f]) if bins[f]["kind"] in ("q5", "zero") else None
        t = by_id[f"{f}|cao"]
        v = t.c["label_variant"]
        for rep in range(C.N_POS_REPS):
            y = lab[v].copy()
            yb = y[t.idx]
            neg_in = t.idx[(t.x == 1) & (yb == 0)]
            pos_out = t.idx[(t.x == 0) & (yb == 1)]
            n_in, n_out = int(t.x.sum()), int(len(t.x) - t.x.sum())
            s = int(round(C.D1 / (1 / n_in + 1 / n_out)))
            s = min(s, len(neg_in), len(pos_out))
            y[rng.choice(neg_in, s, replace=False)] = 1
            y[rng.choice(pos_out, s, replace=False)] = 0
            yl = dict(lab)
            yl[v] = y
            rr = region_flags(run_family(tests, yl), ale_eff).set_index("id").loc[t.c["id"]]
            base_diff = by_id[t.c["id"]].run(lab[v])["diff"]
            prow.append({"feature": f, "rep": rep, "n_bins": k, "swaps": s, "diff_before": base_diff, "diff_after": rr["diff"],
                         "q": rr["q"], "detected_noale": bool(rr["region_noale"]), "detected": bool(rr["region_A"])})
    pd.DataFrame(prow).to_csv(out / "pr_poscontrol.csv", index=False)

    # 4.4a holdout check (post hoc, descriptive): label_dev only, never popularity
    print("4.4a holdout ...", flush=True)
    hp = pd.read_parquet(C.HOLDOUT_PRED)
    hl = hp.pivot(index="pid", columns="variant", values="label_dev")
    hold = hold.merge(hl.rename(columns={"with_duration": "label_wd", "no_duration": "label_nd"}), left_on="pid",
                      right_index=True, how="inner", validate="1:1")
    if dryrun:
        perm = np.random.default_rng(SEED).permutation(len(hold))
        hold[["label_wd", "label_nd"]] = hold[["label_wd", "label_nd"]].to_numpy()[perm]
    hlab = {"with_duration": hold["label_wd"].to_numpy(float), "no_duration": hold["label_nd"].to_numpy(float)}
    hcodes, hu = pd.factorize(hold["uid"])
    sel = reg[reg["region_A"] & (reg["family"] == "main")]
    code_test = False
    if dryrun and sel.empty:
        sel, code_test = reg[reg["family"] == "main"].nsmallest(3, "p"), True
    hrows = []
    for r in sel.itertuples():
        c = next(c for c in cands if c["id"] == r.id)
        t = CandTest(c, C.assign_bins(hold, c["feature"], bins[c["feature"]]), hcodes, len(hu), None)
        h = t.run(hlab[c["label_variant"]])
        u = hold["uid"].to_numpy()[t.idx]
        g_in, g_out = pd.Series(u[t.x == 1]).nunique(), pd.Series(u[t.x == 0]).nunique()
        ok = h["n_in"] >= C.MIN_SIDE_N and h["n_out"] >= C.MIN_SIDE_N and g_in >= C.MIN_SIDE_G and g_out >= C.MIN_SIDE_G
        hrows.append({"id": r.id, "kind": "region", "dev_diff": r.diff, "n_in": h["n_in"], "n_out": h["n_out"],
                      "diff": h["diff"], "p": h["p"], "testable": ok,
                      "same_sign": float(np.sign(h["diff"]) == np.sign(r.diff)) if ok else np.nan})
    isel = inter[inter["inter_A"]]
    if dryrun and isel.empty:
        isel = inter.nsmallest(2, "p")
    hcod_u = hcodes
    for r in isel.itertuples():
        pt = PairTest(hold, r.a, r.b, bins, hcod_u, len(hu))
        h = pt.run(hlab["with_duration"])
        u = hold["uid"].to_numpy()[pt.idx]
        ok = all(n >= C.MIN_SIDE_N for n in h["n_cells"]) and all(
            pd.Series(u[pt.cell == k]).nunique() >= C.MIN_SIDE_G for k in range(4))
        hrows.append({"id": r.pair, "kind": "interaction", "dev_diff": r.delta, "n_in": int(sum(h["n_cells"])), "n_out": 0,
                      "diff": h["delta"], "p": h["p"], "testable": ok,
                      "same_sign": float(np.sign(h["delta"]) == np.sign(r.delta)) if ok else np.nan})
    pd.DataFrame(hrows, columns=["id", "kind", "dev_diff", "n_in", "n_out", "diff", "p", "testable", "same_sign"]
                 ).to_csv(out / "pr_holdout.csv", index=False)
    meta["holdout_code_test"] = code_test
    meta["holdout_n"] = len(hold)

    # dry run only: closed-form logistic and bootstrap counts against the reference implementations
    if dryrun:
        import statsmodels.api as sm
        diffs = []
        for t in tests[:6]:
            y = lab[t.c["label_variant"]][t.idx]
            r = sm.Logit(y, np.column_stack([np.ones(len(y)), t.x])).fit(disp=0, cov_type="cluster",
                                                                          cov_kwds={"groups": t.g})
            diffs.append(abs(r.pvalues[1] - t.run(lab[t.c["label_variant"]])["p"]))
        meta["check_logit_p_maxdiff"] = float(max(diffs))
        t = tests[0]
        y, x = lab[t.c["label_variant"]][t.idx], t.x.astype(bool)
        ref = user_bootstrap(users[t.idx], lambda i: y[i][x[i]].mean() - y[i][~x[i]].mean()
                             if x[i].any() and (~x[i]).any() else None)
        meta["check_boot_ci_ref"] = list(ci95(ref))
        meta["check_boot_ci_fast"] = list(C.rate_diff_ci(y, x, users[t.idx]))
    meta["seconds"] = time.time() - t0
    meta["finished"] = C.stamp()
    C.save_json(meta, out / "pr_meta.json")
    print(f"done in {meta['seconds'] / 60:.1f} min; FWER {meta['fwer']:.3f}; regions A (main) {int(reg.loc[reg.family == 'main', 'region_A'].sum())}")


def write_bins() -> None:
    """Bin edges and tertiles from SMP dev features only (no label read): input of step 0 (plan 9.3)."""
    table = pd.read_parquet(TABLE)
    dev = table[table["split"] == "dev"].reset_index(drop=True)
    C.save_json(C.make_bins(dev), C.BINS_FILE)
    print("bins ->", C.BINS_FILE, C.sha256(C.BINS_FILE))


def main() -> None:
    def extra(ap):
        ap.add_argument("--bins", action="store_true", help="write pr_bins.json from SMP dev features only (lock 1)")
    a = C.pr_args("Practical ranges - pipeline A (SMP)", extra)
    if a.bins:
        write_bins()
        return
    if not a.report_only:
        compute(a.dryrun)
    C.write_report(a.dryrun)


if __name__ == "__main__":
    main()
