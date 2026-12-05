"""P3 final plan section 3 (reports/p3_final_plan.md, lock 1): the single, final opening of the SMP holdout.

3.2 Final fit on the whole dev set (3,400 posts): ExpectedLabeler with / without duration (threshold = 80th
    percentile of z on dev), PCA(16) on dev, near-constant drop list as on dev, LightGBM LGB_PARAMS seed 42;
    every h1_ablation configuration (baseline, +group, all, all-group, content only) trained in the same pass.
3.3 H1 (confirmatory): dAUC = AUC(all) - AUC(baseline) on the 539 holdout posts, paired user bootstrap CI95%
    (2,000, seed 42). "Replicates on the holdout" = CI excludes 0 AND dAUC >= 0.01. Main verdict: with
    duration, dev threshold. Also: no-duration version, dev estimate inside the CI, positives, committed
    sensitivity = threshold at the top 20% of z WITHIN the holdout; if not detected: "rules out dAUC > upper bound".
3.4 H2 (secondary, low power): 341 posts with >= 3 cuts, z from the dev labeler, M = (H + R) / 2 (Haiku v6);
    M NaN -> dropped and counted. OLS refit on the holdout: z ~ beat_cut_R*M + log_duration*M + cut_rate*M,
    slope of beat_cut_R at M = 1 with a user-bootstrap CI; no duration z_nodur ~ beat_cut_R*M + cut_rate*M;
    sensitivity M = R.
3.5 One-run rule: --plan-locked checks the lock 1 AND lock 2 blocks of PLAN.md (lock 2 must list every file in
    LOCK2_REQUIRED). All models are trained BEFORE the holdout popularity is read. Then: a "start" line is written
    to logs/p3_holdout_reads.jsonl, the popularity is read (expected_label.load_holdout_popularity), every metric
    is computed in memory with nothing printed, all result files are written in one go, then a "complete" line.
    Refused if the log already has "complete" (or an unfinished start without --after-technical-error).
    Amended before lock 2 (critic A1-A4, B1-B8; appendix 2): the holdout predictions are frozen
    (data/results/p3_holdout_pred_frozen.parquet, written by the dry run, hashed in lock 2) and the real run stops
    unless its recomputed predictions equal them exactly; technical error = any error before all result files are
    written (nothing is printed during the opening); on error only type + stage are printed, the traceback goes to
    logs/p3_holdout_traceback.txt and results computed so far are quarantined in data/results/p3_holdout_partial.pkl.

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.p3_holdout --plan-locked     # the real opening (once)
    ... --report-only                    # rewrite reports/p3_holdout.md from data/results/p3_holdout_*
    ... --dryrun [--fresh]               # fake popularity (seed 42), never reads the real one; data/results/dryrun/
    ... --dryrun --signal [--fresh]      # fake popularity with an injected content signal (positive control)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import statsmodels
from sklearn.metrics import roc_auc_score

from src.extract.common import DATASET, RESULTS, ROOT, SEED, md_table
from src.labeling.expected_label import TOP, ExpectedLabeler, load_split
from src.labeling.music_score import HAIKU_FILE, m_score
from src.labeling.plan_lock import P3_FINAL, P3_LOCK2, locked_hashes, require_plan_lock, sha256
from src.labeling.vlm_classify import load_results
from src.model.bootstrap import N_BOOT, ci95, user_bootstrap
from src.model.features import EMBEDDINGS, TABLE, dev_rows, feature_groups, near_constant
from src.model.h1_ablation import GROUP_VI, LGB_PARAMS, N_PCA, configs, fold_design, fold_pcas
from src.model.h2_beat import boot_slope, fit as ols_fit, slope_at_m1
from src.model.label_source import SMP, smp_dev

PLAN_FILE = ROOT / "reports" / "p3_final_plan.md"
H1_OOF, H1_SUMMARY = RESULTS / "h1_oof.parquet", RESULTS / "h1_summary.csv"
CMD = "$env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.p3_holdout --plan-locked"
VARIANTS = {"with_duration": "có thời lượng", "no_duration": "không thời lượng"}
THRESHOLDS = {"dev": "ngưỡng dev (chính)", "holdout": "top 20% trong tập giữ lại (độ nhạy)"}
PLAN_N = {"holdout": 539, "holdout_users": 520, "cuts": 341}     # counts stated in plan sections 0 and 3.1
MIN_DELTA = 0.01
MDE_FACTOR = 2.8          # z(0.975) + z(0.80): MDE ~ 2.8 x SE, the rule the plan used for "MDE ~ 0.11-0.12"
OOF_TOL = 1e-12
SIGNAL_RHO = 0.4          # --signal: weight of the injected content signal in the fake standardized gap
F_MAIN = "z ~ beat_cut_R * M + log_duration * M + cut_rate * M"
F_NODUR = "z_nodur ~ beat_cut_R * M + cut_rate * M"
H2_NEEDED = ["beat_cut_R", "M", "z", "cut_rate", "log_duration"]
PRED_FROZEN = RESULTS / "p3_holdout_pred_frozen.parquet"   # pid + pred_* of the holdout (no z, no label), lock 2
TRACEBACK_FILE = ROOT / "logs" / "p3_holdout_traceback.txt"
# Files lock 2 must list (plan 3.5.4 + critic A3/A4, 2026-12-05). Hashed as raw bytes (plan_lock.sha256), never parsed:
# that includes the raw popularity file.
LOCK2_REQUIRED = [
    "src/model/p3_holdout.py", "src/labeling/expected_label.py", "src/model/h1_ablation.py", "src/model/features.py",
    "src/model/h2_beat.py", "src/labeling/music_score.py", "src/model/label_source.py", "src/model/bootstrap.py",
    "src/labeling/vlm_classify.py", "src/extract/common.py", "src/labeling/plan_lock.py",
    "reports/p3_final_plan_appendix.md",
    "data/labels/split.parquet", "data/features/model_table.parquet", "data/labels/vlm/claude__claude-haiku-5-5__v6.jsonl",
    "data/results/h1_oof.parquet", "data/results/h1_summary.csv", "data/results/p3_holdout_pred_frozen.parquet",
    "data/raw/SMP-Video/train/SMP-Video_anonymized_popularity_train.jsonl"]


class Paths:
    """Where one mode writes. The real opening writes data/results/ + reports/ + logs/; dry runs stay in data/results/dryrun/."""

    def __init__(self, mode: str):
        self.mode = mode
        if mode == "real":
            self.out, self.report, self.log = RESULTS, ROOT / "reports" / "p3_holdout.md", ROOT / "logs" / "p3_holdout_reads.jsonl"
        else:
            self.out = RESULTS / "dryrun" / ("signal" if mode == "dryrun_signal" else "")
            self.report, self.log = self.out / "p3_holdout.md", self.out / "p3_holdout_reads.jsonl"
        self.h1, self.h2, self.coef = (self.out / f"p3_holdout_{n}.csv" for n in ("h1", "h2", "h2_coef"))
        self.pred, self.sample = self.out / "p3_holdout_pred.parquet", self.out / "p3_holdout_h2_sample.parquet"
        self.meta = self.out / "p3_holdout_meta.json"

        self.partial = self.out / "p3_holdout_partial.pkl"     # quarantine if an error happens after H1 (A1)
        self.traceback = TRACEBACK_FILE if mode == "real" else self.out / "p3_holdout_traceback.txt"

    def results(self) -> list:
        return [self.h1, self.h2, self.coef, self.pred, self.sample, self.meta]


# ------------------------------------------------------------------ formatting (Vietnamese separators)
def vi(x: float, nd: int = 3, sign: bool = False) -> str:
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def vint(x) -> str:
    return vi(float(x), 0)


def pct(x: float, nd: int = 1) -> str:
    return vi(100 * x, nd) + "%"


def diff_txt(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}".replace(".", ",")


def ci_txt(lo: float, hi: float, nd: int = 3) -> str:
    return f"[{vi(lo, nd, True)}; {vi(hi, nd, True)}]"


# ------------------------------------------------------------------ one-run log
def read_log(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def log_event(path, event: str, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"event": event, "time": dt.datetime.now().isoformat(timespec="seconds"), **kw}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def check_can_open(p: Paths, after_error: bool) -> None:
    """Refuse a second opening (plan 3.5.6-7 as amended by critic A1/A2, appendix 2).

    * Any 'complete' anywhere in the log -> refused, always.
    * Otherwise only the events AFTER the last 'start' count. A start followed by an 'error' line, or by nothing
      (process killed, power loss), is a technical error: nothing is printed during the opening and no 'complete'
      means not all result files were written. Rerun only with --after-technical-error (record it in the appendix).
    * Result files present without any start in the log -> refused (unexplained)."""
    log = read_log(p.log)
    if any(r["event"] == "complete" for r in log):
        raise SystemExit(f"refused: {p.log} already records a completed opening; only --report-only is allowed")
    starts = [i for i, r in enumerate(log) if r["event"] == "start"]
    if not starts:
        if [f for f in p.results() if f.exists()]:
            raise SystemExit(f"refused: result files already exist in {p.out} but the log has no start - investigate")
        return
    after = [r["event"] for r in log[starts[-1] + 1:]]
    if not after_error:
        kind = "an error line" if "error" in after else "no end line (killed?)"
        raise SystemExit(f"refused: the last opening started and has {kind}; a rerun is allowed only as a technical "
                         "error (appendix 2): pass --after-technical-error and record it in reports/p3_final_plan_appendix.md")


# ------------------------------------------------------------------ 3.2 final fit (no holdout popularity needed)
def fit_predict(frame: pd.DataFrame, tr: np.ndarray, te: np.ndarray, variant: str, groups: dict, ytr: np.ndarray,
                cfg: dict) -> pd.DataFrame:
    """Train every configuration on rows tr, predict rows te (same steps as h1_ablation.run_variant in one fold)."""
    pcas = fold_pcas(frame, tr, te)
    out = {}
    for name, on in cfg.items():
        xtr, xte = fold_design(frame, tr, te, SMP.controls[variant], on, groups, pcas)
        out[name] = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr, ytr).predict_proba(xte)[:, 1]
    return pd.DataFrame(out)


def replication_check(dev: pd.DataFrame, groups: dict) -> dict:
    """fit_predict on dev fold 0 must reproduce data/results/h1_oof.parquet (baseline and all, both variants)."""
    h1 = pd.read_parquet(H1_OOF)
    y = dev[SMP.target].to_numpy(float)
    tr, te = (dev["fold"] != 0).to_numpy(), (dev["fold"] == 0).to_numpy()
    out = {}
    for v in VARIANTS:
        lab = SMP.labeler(v).fit(dev[tr], y[tr])
        cfg = {k: c for k, c in configs(list(groups)).items() if k in ("baseline", "all")}
        pred = fit_predict(dev, tr, te, v, groups, lab.label(dev[tr], y[tr]), cfg)
        ref = h1[h1.variant == v].set_index("pid").reindex(dev.loc[te, "pid"])
        for k in cfg:
            out[f"{v}/{k}"] = float(np.max(np.abs(pred[k].to_numpy() - ref[k].to_numpy(float))))
        out[f"{v}/label"] = int((lab.label(dev[te], y[te]) != ref["label"].to_numpy()).sum())
    bad = {k: d for k, d in out.items() if not d <= (OOF_TOL if not k.endswith("label") else 0)}
    if bad:
        raise SystemExit(f"replication check FAILED (fit_predict vs h1_oof.parquet, dev fold 0): {bad}")
    return out


def rule_from_table(d: pd.DataFrame) -> pd.Series:
    """music_score.rule_score recomputed from the (locked) model table columns, to tie R to a hashed file."""
    cuts = d["n_cuts"].fillna(0) >= 3
    sound = d["has_audio"].fillna(0).astype(bool) & ~d["is_silent"].fillna(1).astype(bool)
    narrated = (d["speech_ratio"].fillna(0) >= 0.5) & (d["tempo_strength"].fillna(0) < 0.15)
    return (cuts & sound & ~narrated).astype(float)


def prepare() -> dict:
    """Everything that does not need the holdout popularity: data checks, final models, holdout predictions, M."""
    table = pd.read_parquet(TABLE)
    groups = feature_groups(table)
    dropped = list(near_constant(dev_rows(table)).query("drop")["feature"])
    split = load_split()
    dev = smp_dev(table)                      # dev rows + popularity (load_base never returns holdout rows)
    assert (dev["split"] == "dev").all() and dev["popularity"].notna().all()
    assert len(dev) == (split["split"] == "dev").sum()
    hold = table[table["split"] == "holdout"].sort_values("pid").reset_index(drop=True)
    assert "popularity" not in hold
    assert set(hold["pid"]) == set(split.loc[split["split"] == "holdout", "pid"])
    assert len(hold) == PLAN_N["holdout"] and hold["uid"].nunique() == PLAN_N["holdout_users"], "holdout size != plan"
    assert not set(hold["uid"]) & set(dev["uid"]), "user overlap dev / holdout"
    checks = {"replication_dev_fold0_max_abs_diff": replication_check(dev, groups)}

    both = pd.concat([dev.drop(columns="popularity"), hold], ignore_index=True)
    tr = np.r_[np.ones(len(dev), bool), np.zeros(len(hold), bool)]
    y_dev = dev["popularity"].to_numpy(float)
    labelers, preds = {}, {}
    cfg = configs(list(groups))
    for v in VARIANTS:
        lab = SMP.labeler(v).fit(dev, y_dev)  # threshold_ = 80th percentile of z on the whole dev set
        labelers[v] = lab
        preds[v] = fit_predict(both, tr, ~tr, v, groups, lab.label(dev, y_dev), cfg)

    haiku = load_results(HAIKU_FILE).set_index("pid")
    ms = m_score(haiku)
    h2 = hold[hold["has_cuts"] == 1].merge(ms, left_on="pid", right_index=True, how="left").reset_index(drop=True)
    assert len(h2) == PLAN_N["cuts"], f"posts with >= 3 cuts {len(h2)} != plan {PLAN_N['cuts']}"
    r_tab = rule_from_table(h2)
    checks["rule_R_vs_table_mismatch"] = int(((h2["R"] != r_tab) & h2["R"].notna()).sum())
    if checks["rule_R_vs_table_mismatch"]:
        raise SystemExit("R from the feature stages differs from R recomputed from model_table - stop")
    checks["m_nan"] = int(h2["M"].isna().sum())
    return {"dev": dev, "hold": hold, "groups": groups, "dropped": dropped, "labelers": labelers, "preds": preds,
            "h2": h2, "checks": checks, "n_dev_users": int(dev["uid"].nunique()),
            "frozen": frozen_frame(hold, preds), "extrapolation": extrapolation(dev, hold, labelers),
            "dev_summary": pd.read_csv(H1_SUMMARY)}


def frozen_frame(hold: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """pid + every holdout prediction (pred_<variant>__<config>); no z, no label (A4)."""
    out = pd.DataFrame({"pid": hold["pid"].to_numpy()})
    for v, p in preds.items():
        for c in p.columns:
            out[f"pred_{v}__{c}"] = p[c].to_numpy()
    return out


def extrapolation(dev: pd.DataFrame, hold: pd.DataFrame, labelers: dict) -> dict:
    """How far the dev labeler is extrapolated on the holdout (B3; needs no holdout popularity):
    post-day term beyond the last dev day in z units = beta_post_day x (post_day - max dev post_day) / scale,
    and the share of holdout posts with log_followers outside the dev range (spline extrapolated linearly)."""
    out = {"days_beyond_dev_max": {k: float(f(hold["post_day"] - dev["post_day"].max())) for k, f in
                                   [("min", np.min), ("mean", np.mean), ("max", np.max)]}}
    for v, lab in labelers.items():
        shift = lab.coef()["post_day"] * (hold["post_day"] - dev["post_day"].max()).to_numpy() / lab._scale(hold)
        out[v] = {"beta_post_day": float(lab.coef()["post_day"]), "z_shift_mean": float(shift.mean()),
                  "z_shift_min": float(shift.min()), "z_shift_max": float(shift.max()),
                  "z_shift_max_abs": float(np.abs(shift).max())}
    lo, hi = dev["log_followers"].min(), dev["log_followers"].max()
    outside = (hold["log_followers"] < lo) | (hold["log_followers"] > hi)
    out["followers_outside_dev"] = {"n": int(outside.sum()), "share": float(outside.mean()),
                                    "n_below": int((hold["log_followers"] < lo).sum()),
                                    "n_above": int((hold["log_followers"] > hi).sum())}
    return out


def check_frozen(frozen: pd.DataFrame, write: bool) -> str:
    """Real run: recomputed predictions must equal PRED_FROZEN exactly (tolerance 0). Dry run: (re)write it."""
    if write:
        old = sha256(PRED_FROZEN) if PRED_FROZEN.exists() else None
        frozen.to_parquet(PRED_FROZEN, index=False)
        new = sha256(PRED_FROZEN)
        return "unchanged" if old == new else ("written" if old is None else "CHANGED")
    if not PRED_FROZEN.exists():
        raise SystemExit(f"{PRED_FROZEN} missing - write it with a dry run before lock 2")
    ref = pd.read_parquet(PRED_FROZEN)
    if list(ref.columns) != list(frozen.columns) or not ref["pid"].equals(frozen["pid"]):
        raise SystemExit("frozen predictions: columns or pid order differ - stop")
    diff = float(np.max(np.abs(ref.drop(columns="pid").to_numpy() - frozen.drop(columns="pid").to_numpy())))
    if diff != 0:
        raise SystemExit("frozen predictions differ from the recomputed ones - stop")
    return "match"


# ------------------------------------------------------------------ holdout popularity (real or fake)
def fake_popularity(prep: dict, signal: bool) -> pd.DataFrame:
    """Dry run: popularity = dev labeler mean + dev scale x e, e drawn with replacement (seed 42) from the dev z of
    the same labeler, so the fake z has the dev distribution and is independent of the features (null; ~20%
    positives under the dev threshold). --signal adds SIGNAL_RHO x SD(z dev) x the standardized content
    increment logit(all) - logit(baseline) of the dev-trained models (positive control)."""
    hold, dev, lab = prep["hold"], prep["dev"], prep["labelers"]["with_duration"]
    rng = np.random.default_rng(SEED)
    z_dev = lab.residual(dev, dev["popularity"].to_numpy(float))
    mean = -lab.raw_residual(hold, np.zeros(len(hold)))
    e = rng.choice(z_dev, len(hold), replace=True)
    if signal:
        p = prep["preds"]["with_duration"]
        s = np.log(p["all"] / (1 - p["all"])) - np.log(p["baseline"] / (1 - p["baseline"]))
        s = ((s - s.mean()) / s.std()).to_numpy()
        e = e + SIGNAL_RHO * z_dev.std() * s
    return pd.DataFrame({"pid": hold["pid"], "popularity": mean + lab._scale(hold) * e})


def real_popularity() -> pd.DataFrame:
    from src.labeling.expected_label import load_holdout_popularity   # the only call site (devcheck rule)
    return load_holdout_popularity()


# ------------------------------------------------------------------ 3.3 / 3.4 metrics (in memory, nothing printed)
def boot_auc_delta(y, a, b, users) -> dict:
    """Paired user bootstrap of AUC(a) - AUC(b), identical to h1_ablation.boot_delta, plus SE and draws used."""
    def stat(idx):
        if y[idx].min() == y[idx].max():
            return None
        return roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    d = user_bootstrap(users, stat, N_BOOT)
    lo, hi = ci95(d)
    return {"delta": roc_auc_score(y, a) - roc_auc_score(y, b), "ci_lo": lo, "ci_hi": hi, "boot_se": float(d.std(ddof=1)),
            "n_boot_used": len(d)}


def boot_auc(y, a, users) -> tuple[float, float]:
    """User-bootstrap CI95% of AUC(a) (B1, descriptive: distance from 0.5); same resamples as boot_auc_delta."""
    def stat(idx):
        return None if y[idx].min() == y[idx].max() else roc_auc_score(y[idx], a[idx])
    return ci95(user_bootstrap(users, stat, N_BOOT))


def h1_metrics(prep: dict, y: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    hold, users = prep["hold"], prep["hold"]["uid"].to_numpy()
    rows, pred_parts = [], []
    for v in VARIANTS:
        lab, p = prep["labelers"][v], prep["preds"][v]
        z = lab.residual(hold, y)
        thr = {"dev": lab.threshold_, "holdout": float(np.quantile(z, 1 - TOP))}
        part = p.add_prefix("pred_").assign(pid=hold["pid"].to_numpy(), uid=users, variant=v, z=z)
        for t, cut in thr.items():
            yl = (z >= cut).astype(int)
            part[f"label_{t}"] = yl
            base = p["baseline"].to_numpy()
            for name in p.columns:
                a = p[name].to_numpy()
                row = {"variant": v, "threshold": t, "z_threshold": cut, "config": name, "n": len(yl),
                       "n_pos": int(yl.sum()), "auc": roc_auc_score(yl, a)}
                if name in ("baseline", "all"):
                    row["auc_ci_lo"], row["auc_ci_hi"] = boot_auc(yl, a, users)
                if name != "baseline":
                    row.update(boot_auc_delta(yl, a, base, users))
                if name.startswith("all-"):
                    b = boot_auc_delta(yl, p["all"].to_numpy(), a, users)
                    row.update({"delta_vs_all": b["delta"], "all_ci_lo": b["ci_lo"], "all_ci_hi": b["ci_hi"]})
                rows.append(row)
        pred_parts.append(part)
    return pd.DataFrame(rows), pd.concat(pred_parts, ignore_index=True)


def cluster_ci_m1(res, x: str = "beat_cut_R") -> tuple[float, float]:
    names = list(res.params.index)
    g = np.zeros(len(names))
    g[names.index(x)] = 1
    if f"{x}:M" in names:
        g[names.index(f"{x}:M")] = 1
    se = float(np.sqrt(g @ res.cov_params().to_numpy() @ g))
    est = slope_at_m1(res, x)
    return est - 1.96 * se, est + 1.96 * se


def h2_metrics(prep: dict, ymap: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    s = prep["h2"].copy()
    y = s["pid"].map(ymap).to_numpy(float)
    s["z"] = prep["labelers"]["with_duration"].residual(s, y)
    s["z_nodur"] = prep["labelers"]["no_duration"].residual(s, y)
    counts = {"n_cuts": len(s), "m_nan": int(s["M"].isna().sum()),
              "missing_by_col": {c: int(s[c].isna().sum()) for c in H2_NEEDED}}
    s = s.dropna(subset=H2_NEEDED).reset_index(drop=True)
    counts.update({"n_model": len(s), "n_model_users": int(s["uid"].nunique())})
    rows, coef = [], None
    for name, formula, d in [("main", F_MAIN, s), ("no_duration", F_NODUR, s), ("m_equals_r", F_MAIN, s.assign(M=s["R"]))]:
        res = ols_fit(d, formula)
        lo, hi = boot_slope(d, formula)
        clo, chi = cluster_ci_m1(res)
        yv = "z_nodur" if name == "no_duration" else "z"
        slope = slope_at_m1(res)
        rows.append({"analysis": name, "formula": formula, "n": len(d), "slope_m1": slope, "boot_lo": lo, "boot_hi": hi,
                     "cluster_lo": clo, "cluster_hi": chi, "sd_y": d[yv].std(), "sd_r": d["beat_cut_R"].std(),
                     "slope_m0": res.params["beat_cut_R"], "m_mean": d["M"].mean(), "n_m1": int((d["M"] == 1).sum()),
                     "n_m0": int((d["M"] == 0).sum())})
        if name == "main":
            ci = res.conf_int()
            coef = pd.DataFrame({"term": res.params.index, "estimate": res.params.to_numpy(), "se_cluster": res.bse.to_numpy(),
                                 "ci_lo": ci[0].to_numpy(), "ci_hi": ci[1].to_numpy(), "p": res.pvalues.to_numpy()})
    sample = s[["pid", "uid", "z", "z_nodur", "M", "H", "R", "beat_cut_R", "cut_rate", "log_duration"]]
    return pd.DataFrame(rows), coef, sample, counts


def verdict_code(delta: float, lo: float, hi: float) -> str:
    if lo > 0 and delta >= MIN_DELTA:
        return "replicated"
    if lo > 0:
        return "weak"
    if hi < 0:
        return "negative"
    return "not_detected"


# ------------------------------------------------------------------ run
def lock2_status() -> dict:
    """Current sha256 of every file lock 2 must list (for the meta file and the coordinator's lock 2 block)."""
    return {rel: (sha256(ROOT / rel) if (ROOT / rel).exists() else "missing") for rel in LOCK2_REQUIRED}


def require_lock2() -> dict:
    require_plan_lock(block=P3_FINAL)
    ok = require_plan_lock(block=P3_LOCK2)
    listed = {rel for rel, _, spec in locked_hashes(P3_LOCK2) if spec}
    missing = [r for r in LOCK2_REQUIRED if r not in listed]
    if missing:
        raise SystemExit(f"plan lock 2 does not list (as specification files): {missing} - refusing to run")
    return ok


def run(p: Paths, after_error: bool) -> None:
    """One opening. Everything up to the 'start' line needs no holdout popularity and may print; after it nothing
    is printed until every result file is written ('complete'). On error: only type + stage are printed and logged,
    the traceback goes to a file, and results computed so far are quarantined in p.partial (A1, B8)."""
    t0 = time.time()
    check_can_open(p, after_error)
    lock = require_lock2() if p.mode == "real" else {}
    print("preparing: data checks, replication check, final fit on dev, holdout predictions ...", flush=True)
    prep = prepare()
    frozen = check_frozen(prep["frozen"], write=p.mode != "real")
    lock2_now = lock2_status()
    ex = prep["extrapolation"]
    print(f"prepared in {(time.time() - t0) / 60:.1f} min; replication check OK; frozen predictions: {frozen}; "
          f"posts with >= 3 cuts: {len(prep['h2'])}, M missing: {prep['checks']['m_nan']}", flush=True)
    print("extrapolation (no popularity used): days beyond the last dev day "
          + ", ".join(f"{k} {v:.1f}" for k, v in ex["days_beyond_dev_max"].items())
          + "; post-day shift in z units "
          + "; ".join(f"{v}: mean {ex[v]['z_shift_mean']:+.3f}, max |.| {ex[v]['z_shift_max_abs']:.3f}" for v in VARIANTS)
          + f"; log_followers outside the dev range: {ex['followers_outside_dev']['n']} posts "
          f"({ex['followers_outside_dev']['share']:.1%})", flush=True)
    if frozen == "CHANGED":
        print("WARNING: frozen predictions changed - lock 2 must hash the new file", flush=True)

    stage, done = "start", {}
    log_event(p.log, "start", mode=p.mode, plan_sha256=sha256(PLAN_FILE), code_sha256=sha256(ROOT / "src/model/p3_holdout.py"),
              lock2_files=len(lock))
    try:
        stage = "read_popularity"
        pop = real_popularity() if p.mode == "real" else fake_popularity(prep, p.mode == "dryrun_signal")
        stage = "align"
        ymap = pop.set_index("pid")["popularity"]
        assert set(ymap.index) == set(prep["hold"]["pid"]) and ymap.notna().all(), "holdout popularity incomplete"
        y = prep["hold"]["pid"].map(ymap).to_numpy(float)
        stage = "h1"
        done["h1"], done["pred"] = h1_metrics(prep, y)
        log_event(p.log, "h1_done")                      # no value
        stage = "h2"
        done["h2"], done["coef"], done["sample"], h2_counts = h2_metrics(prep, ymap)
        stage = "write"
        meta = {"mode": p.mode, "plan": PLAN_FILE.relative_to(ROOT).as_posix(), "plan_sha256": sha256(PLAN_FILE),
                "lock2_checked": lock, "lock2_files_now": lock2_now, "frozen_predictions": frozen,
                "fake": None if p.mode == "real" else
                {"seed": SEED, "signal": p.mode == "dryrun_signal", "signal_rho": SIGNAL_RHO if p.mode == "dryrun_signal" else 0.0},
                "n_dev": len(prep["dev"]), "n_dev_users": prep["n_dev_users"], "n_holdout": len(prep["hold"]),
                "n_holdout_users": int(prep["hold"]["uid"].nunique()),
                "dev_threshold": {v: prep["labelers"][v].threshold_ for v in VARIANTS},
                "groups": {g: len(c) for g, c in prep["groups"].items()}, "dropped_near_constant": prep["dropped"],
                "checks": prep["checks"], "extrapolation": ex, "h2_counts": h2_counts, "n_boot": N_BOOT, "seed": SEED,
                "dev_reference": prep["dev_summary"].to_dict(orient="records"), "seconds": time.time() - t0,
                "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                             "scikit-learn": sklearn.__version__, "statsmodels": statsmodels.__version__}}
        p.out.mkdir(parents=True, exist_ok=True)
        done["h1"].to_csv(p.h1, index=False)
        done["h2"].to_csv(p.h2, index=False)
        done["coef"].to_csv(p.coef, index=False)
        done["pred"].to_parquet(p.pred, index=False)
        done["sample"].to_parquet(p.sample, index=False)
        p.meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    except BaseException as e:   # nothing with values reaches the screen or the log (B8)
        import pickle
        import traceback
        p.traceback.parent.mkdir(parents=True, exist_ok=True)
        p.traceback.write_text(traceback.format_exc(), encoding="utf-8")
        if done:
            p.partial.parent.mkdir(parents=True, exist_ok=True)
            with p.partial.open("wb") as fh:
                pickle.dump(done, fh)
        log_event(p.log, "error", stage=stage, after_h1="h1" in done, error_type=type(e).__name__,
                  partial_saved=bool(done))
        print(f"ERROR at stage '{stage}': {type(e).__name__} (traceback in {p.traceback.name}; "
              f"{'partial results quarantined' if done else 'no results computed'})", flush=True)
        raise SystemExit(1) from None
    log_event(p.log, "complete", files={f.name: sha256(f) for f in p.results()})
    print("results ->", ", ".join(f.name for f in p.results()), flush=True)


# ------------------------------------------------------------------ report (from result files only)
VERDICT_VI = {"replicated": "**lặp lại trên tập giữ lại** (CI95% không chứa 0 và ΔAUC ≥ 0,01)",
              "weak": "**tín hiệu yếu** (CI95% không chứa 0 nhưng ΔAUC < 0,01)",
              "not_detected": "**chưa phát hiện trên tập giữ lại** (CI95% chứa 0)",
              "negative": "**ngược chiều dev** (CI95% nằm dưới 0)"}
CONF = {"replicated": "Medium", "weak": "Low", "not_detected": "Low", "negative": "Low"}
CONFIG_VI = {"baseline": "baseline (chỉ biến kiểm soát)", "all": "all (mọi nhóm)",
             "content_only": "chỉ nội dung (không biến kiểm soát)"}


def cfg_vi(name: str) -> str:
    if name in CONFIG_VI:
        return CONFIG_VI[name]
    if name.startswith("all-"):
        return f"all bỏ {GROUP_VI.get(name[4:], name[4:])}"
    return f"+ {GROUP_VI.get(name[1:], name[1:])}"


def h1_sentence(r, dev_delta: float) -> list[str]:
    code = verdict_code(r.delta, r.ci_lo, r.ci_hi)
    L = [f"ΔAUC(all - baseline) = **{vi(r.delta, 4, True)}** (CI95% {ci_txt(r.ci_lo, r.ci_hi, 4)}; AUC all {vi(r.auc, 4)}) "
         f"→ {VERDICT_VI[code]}."]
    if code in ("not_detected", "negative"):
        L.append(f"Dữ liệu loại trừ được ΔAUC > {vi(r.ci_hi, 3, True)} (cận trên CI95%); không viết là \"không lặp lại\".")
    inside = r.ci_lo <= dev_delta <= r.ci_hi
    L.append(f"Ước lượng dev {vi(dev_delta, 3, True)} {'nằm trong' if inside else 'nằm ngoài'} CI95% của tập giữ lại.")
    return L


def extrap_line(ex: dict) -> str:
    d, f = ex["days_beyond_dev_max"], ex["followers_outside_dev"]
    return ("- Ngoại suy của nhãn dev trên tập giữ lại (tính trước khi đọc nhãn): ngày đăng sau ngày dev cuối "
            f"{vi(d['min'], 1)}-{vi(d['max'], 1)} ngày (trung bình {vi(d['mean'], 1)}); phần ngày đăng quy ra z = "
            "β_ngày × (ngày - ngày dev cuối) / độ phân tán: " + "; ".join(
                f"{VARIANTS[v]} trung bình {vi(ex[v]['z_shift_mean'], 3, True)}, lớn nhất |.| {vi(ex[v]['z_shift_max_abs'], 3)}"
                for v in VARIANTS) + f"; log(followers) ngoài khoảng dev: {vint(f['n'])} bài ({pct(f['share'])}).")


def report(p: Paths) -> None:
    h1, h2, coef = pd.read_csv(p.h1), pd.read_csv(p.h2), pd.read_csv(p.coef)
    meta = json.loads(p.meta.read_text(encoding="utf-8"))
    dev_sum = pd.DataFrame(meta["dev_reference"]).set_index(["variant", "config"])
    hc = meta["h2_counts"]
    real = meta["mode"] == "real"
    L = ["# P3 - Mở tập giữ lại (một lần): H1 xác nhận, H2 phụ" if real else
         "# CHẠY THỬ (nhãn giả) - P3 mở tập giữ lại", ""]
    if not real:
        L += [f"> **Đây là chạy thử với `popularity` giả** (ngẫu nhiên, seed {meta['fake']['seed']}"
              + ", z giả rút lại từ z của dev"
              + (f", có cài tín hiệu nội dung ρ = {vi(meta['fake']['signal_rho'], 1)}: kiểm luồng dữ liệu và chiều dấu "
                 "(kỳ vọng ΔAUC > 0), **không** phải kiểm lực" if meta["fake"]["signal"] else
                 ", không có tín hiệu: kỳ vọng ΔAUC ≈ 0") +
              "). `popularity` thật của tập giữ lại **không** được đọc. Mọi số dưới đây chỉ để kiểm tra code.", ""]
    L += [f"Sinh tự động bởi `{CMD}`" + ("" if real else " (`--dryrun`)") + f" từ `{p.h1.name}`, `{p.h2.name}`, "
          f"`{p.coef.name}`, `{p.meta.name}`. Kế hoạch: `{meta['plan']}` (sha256 `{meta['plan_sha256'][:12]}…`), mục 3. "
          "Diễn giải theo hướng tương quan, không nhân quả.", "",
          "## 1. Dữ liệu và fit cuối (mục 3.1-3.2)", "",
          f"- Tập phát triển: {vint(meta['n_dev'])} bài / {vint(meta['n_dev_users'])} user, dùng **toàn bộ** để fit nhãn, "
          f"PCA({N_PCA}) và LightGBM (tham số cố định, seed {meta['seed']}).",
          f"- Tập giữ lại: {vint(meta['n_holdout'])} bài / {vint(meta['n_holdout_users'])} user (không trùng user với dev). "
          "Chỉ dùng để đánh giá.",
          "- Ngưỡng nhãn = phân vị 80% của z trên dev: " + "; ".join(
              f"{VARIANTS[v]} {vi(t, 3)}" for v, t in meta["dev_threshold"].items()) + ".",
          "- Đặc trưng theo nhóm (sau khi bỏ gần hằng như dev: " + ", ".join(f"`{c}`" for c in meta["dropped_near_constant"])
          + "): " + "; ".join(f"{GROUP_VI.get(g, g)} {n}" + (f" + {N_PCA} PC" if g in EMBEDDINGS else "")
                              for g, n in meta["groups"].items()) + ".",
          "- Kiểm tra trước khi đọc nhãn: hàm fit cuối chạy trên fold 0 của dev trùng `h1_oof.parquet` (chênh lớn nhất "
          + diff_txt(max(v for k, v in meta["checks"]["replication_dev_fold0_max_abs_diff"].items() if not k.endswith("label")))
          + ", nhãn lệch " + vint(sum(v for k, v in meta["checks"]["replication_dev_fold0_max_abs_diff"].items()
                                      if k.endswith("label"))) + " bài); R tính lại từ bảng đặc trưng trùng `music_score` ("
          + vint(meta["checks"]["rule_R_vs_table_mismatch"]) + " bài lệch).",
          "- Dự đoán tập giữ lại (sinh trước khi đọc nhãn) so với `p3_holdout_pred_frozen.parquet`: "
          + {"match": "trùng (dung sai 0)", "written": "file vừa được ghi (chạy thử)", "unchanged": "trùng byte (chạy thử)",
             "CHANGED": "**đã đổi** (chạy thử)"}.get(meta.get("frozen_predictions"), "?") + ".",
          extrap_line(meta["extrapolation"]),
          "- So sánh dev với tập giữ lại **chỉ để tham khảo**: dev là AUC gộp OOF của 5 mô hình với 5 ngưỡng; tập giữ lại "
          "là 1 mô hình, 1 ngưỡng.", "",
          "## 2. H1 trên tập giữ lại (xác nhận, mục 3.3)", ""]
    main = h1[(h1.threshold == "dev")].set_index(["variant", "config"])
    for v, title in [("with_duration", "Kết luận chính: có thời lượng, ngưỡng dev"), ("no_duration", "Không thời lượng, ngưỡng dev")]:
        r = main.loc[(v, "all")]
        L += [f"**{title}.** " + " ".join(h1_sentence(r, dev_sum.loc[(v, "all"), "delta_vs_baseline"])), ""]
    codes = {v: verdict_code(*main.loc[(v, "all"), ["delta", "ci_lo", "ci_hi"]]) for v in VARIANTS}
    L += ["Quy tắc ghi trước: nếu hai bản thời lượng cho cách đọc khác nhau, kết luận chính vẫn theo bản có thời lượng; "
          "chênh lệch được nêu là kết quả phụ thuộc vào việc kiểm soát thời lượng, không chọn bản thuận lợi hơn. "
          + ("Ở đây hai bản **cho cách đọc khác nhau**." if len(set(codes.values())) > 1 else
             "Ở đây hai bản cho cùng cách đọc."), ""]
    L += ["### AUC so với 0,5 (mô tả, B1)", "",
          "Quy tắc ghi trước: nếu CI95% của AUC(baseline) - 0,5 nằm hẳn dưới 0 thì ΔAUC có một phần đến từ việc baseline "
          "kém hơn ngẫu nhiên; nếu khi đó H1 \"lặp lại\" thì mức tin cậy hạ còn Low-Medium.", ""]
    rows = []
    for v in VARIANTS:
        for t in THRESHOLDS:
            for c in ("baseline", "all"):
                x = h1[(h1.variant == v) & (h1.threshold == t) & (h1.config == c)].iloc[0]
                rows.append([VARIANTS[v], THRESHOLDS[t], c, vi(x.auc - 0.5, 4, True), ci_txt(x.auc_ci_lo - 0.5, x.auc_ci_hi - 0.5, 4)])
    L += md_table(["Bản", "Ngưỡng", "Mô hình", "AUC - 0,5", "CI95% bootstrap user"], rows)
    L += ["### Nhãn dương và độ nhạy ngưỡng (cam kết N2)", "",
          "Ngưỡng dev áp lên tập giữ lại có thể cho tỷ lệ dương xa 20% (user không có bài nào trong mẫu SMP trước mốc, "
          "ngày đăng ngoại suy ~6 tuần, bài cuối kỳ "
          "có thể chưa tích luỹ đủ). Độ nhạy: ngưỡng = top 20% của z tính trong tập giữ lại.", ""]
    rows = []
    for v in VARIANTS:
        for t in THRESHOLDS:
            r = h1[(h1.variant == v) & (h1.threshold == t) & (h1.config == "all")].iloc[0]
            b = h1[(h1.variant == v) & (h1.threshold == t) & (h1.config == "baseline")].iloc[0]
            rows.append([VARIANTS[v], THRESHOLDS[t], f"{vint(r.n_pos)}/{vint(r.n)} ({pct(r.n_pos / r.n)})",
                         vi(b.auc, 4), vi(r.auc, 4), vi(r.delta, 4, True), ci_txt(r.ci_lo, r.ci_hi, 4),
                         vi(r.boot_se, 4), vi(MDE_FACTOR * r.boot_se, 3),
                         VERDICT_VI[verdict_code(r.delta, r.ci_lo, r.ci_hi)].split("(")[0].replace("*", "").strip()])
    L += md_table(["Bản", "Ngưỡng", "Nhãn dương", "AUC baseline", "AUC all", "ΔAUC", "CI95%", "SE bootstrap",
                   "MDE ≈ 2,8 × SE (mô tả, không phải lực hậu kiểm)",
                   "Đọc theo tiêu chí (chỉ dòng có thời lượng + ngưỡng dev là kết luận)"], rows)
    L += [f"CI: bootstrap cặp theo user, {vint(meta['n_boot'])} lần, seed {meta['seed']} (số lượt dùng được: "
          + ", ".join(sorted({vint(x) for x in h1["n_boot_used"].dropna()})) + "). MDE tham chiếu ước trước khi mở (Low): ≈ 0,11-0,12; cột MDE ở trên chỉ mô tả độ chính xác "
          "đạt được, không dùng để đọc lại kết luận.", ""]
    for v in VARIANTS:
        s = main.loc[v]
        L += [f"### Bảng cấu hình phụ - {VARIANTS[v]}, ngưỡng dev (chỉ báo ΔAUC và CI, không gắn nhãn \"đạt\")", ""]
        rows = [[cfg_vi("baseline"), vi(s.loc["baseline", "auc"], 4), "", "", vi(dev_sum.loc[(v, "baseline"), "auc"], 4), ""]]
        for name in [c for c in s.index if c != "baseline" and not c.startswith("all-")]:
            r = s.loc[name]
            rows.append([cfg_vi(name), vi(r.auc, 4), vi(r.delta, 4, True), ci_txt(r.ci_lo, r.ci_hi, 4),
                         vi(dev_sum.loc[(v, name), "auc"], 4), vi(dev_sum.loc[(v, name), "delta_vs_baseline"], 4, True)])
        L += md_table(["Cấu hình", "AUC giữ lại", "ΔAUC vs baseline", "CI95%", "AUC dev (OOF)", "ΔAUC dev"], rows)
        L += ["Bỏ từng nhóm khỏi `all` (ΔAUC = AUC(all) - AUC(all bỏ nhóm)):", ""]
        L += md_table(["Nhóm bị bỏ", "AUC", "ΔAUC (all - bỏ nhóm)", "CI95%", "ΔAUC dev"],
                      [[GROUP_VI.get(c[4:], c[4:]), vi(s.loc[c, "auc"], 4), vi(s.loc[c, "delta_vs_all"], 4, True),
                        ci_txt(s.loc[c, "all_ci_lo"], s.loc[c, "all_ci_hi"], 4), vi(dev_sum.loc[(v, c), "delta_vs_all"], 4, True)]
                       for c in s.index if c.startswith("all-")])

    hm = h2.set_index("analysis")
    r = hm.loc["main"]
    L += ["## 3. H2 trên tập giữ lại (phụ, lực thấp, mục 3.4)", "",
          f"- Bài có ≥ 3 cắt: {vint(hc['n_cuts'])}. M = (H + R) / 2 (Haiku v6). M thiếu (lỗi Haiku sau 2 lần chạy lại hoặc "
          f"không có dòng v6): {vint(hc['m_nan'])} bài, bị bỏ. Thiếu theo biến: "
          + ", ".join(f"`{k}` {vint(v)}" for k, v in hc["missing_by_col"].items()) + ".",
          f"- Đủ dữ liệu cho mô hình: {vint(hc['n_model'])} bài / {vint(hc['n_model_users'])} user. M trung bình "
          f"{vi(r.m_mean, 2)}; M = 1: {vint(r.n_m1)}; M = 0: {vint(r.n_m0)}.",
          f"- OLS **fit lại trên tập giữ lại** (không dùng hệ số dev), sai số chuẩn cụm theo user; CI chính: bootstrap "
          f"theo user ({vint(meta['n_boot'])} lần, seed {meta['seed']}). Tập giữ lại gần 1 bài/user nên gần bằng bootstrap theo bài.", "",
          f"**Độ dốc `beat_cut_R` tại M = 1 (có thời lượng): {vi(r.slope_m1, 3, True)}** z / 1 đơn vị R, CI95% bootstrap "
          f"{ci_txt(r.boot_lo, r.boot_hi)}. Quy đổi: 1 SD của R ↔ {vi(r.slope_m1 * r.sd_r / r.sd_y, 3, True)} SD của z "
          f"(CI {ci_txt(r.boot_lo * r.sd_r / r.sd_y, r.boot_hi * r.sd_r / r.sd_y)}). Chỉ đọc hướng và CI, không kết luận "
          "xác nhận hay bác bỏ.", ""]
    names = {"main": "Chính: `z ~ beat_cut_R*M + log_duration*M + cut_rate*M`",
             "no_duration": "Không thời lượng: `z_nodur ~ beat_cut_R*M + cut_rate*M`",
             "m_equals_r": "Độ nhạy M = R (chỉ quy tắc đặc trưng)"}
    L += md_table(["Phân tích", "n", "Độ dốc tại M = 1", "CI95% bootstrap user", "CI95% SE cụm", "Độ dốc tại M = 0"],
                  [[names[a], vint(x.n), vi(x.slope_m1, 3, True), ci_txt(x.boot_lo, x.boot_hi), ci_txt(x.cluster_lo, x.cluster_hi),
                    vi(x.slope_m0, 3, True)] for a, x in hm.iterrows()])
    L += ["Hệ số mô hình chính (mô tả; không đọc p từng hệ số):", ""]
    L += md_table(["Hệ số", "Ước lượng", "SE cụm", "CI95% (SE cụm)"],
                  [[f"`{x.term}`", vi(x.estimate, 4, True), vi(x.se_cluster, 4), ci_txt(x.ci_lo, x.ci_hi, 4)]
                   for x in coef.itertuples()])
    code_wd = codes["with_duration"]
    b = main.loc[("with_duration", "baseline")]
    base_below = b.auc_ci_hi < 0.5
    conf = "Low-Medium" if code_wd == "replicated" and base_below else CONF[code_wd]
    L += ["## 4. Mức tin cậy", "",
          f"- H1 trên tập giữ lại: **{conf}** (quy tắc ghi trước khi xem kết quả: lặp lại → Medium vì một tập giữ lại "
          "539 bài, `popularity` chưa rõ đo gì, chỉ là tương quan; lặp lại nhưng CI của AUC baseline nằm hẳn dưới 0,5 → "
          "Low-Medium; còn lại → Low)." + (" CI của AUC baseline (có thời lượng, ngưỡng dev) nằm hẳn dưới 0,5." if base_below else ""),
          "- H2 trên tập giữ lại: **Low** (lực thấp, thước đo khớp beat phân biệt yếu, AUC ~0,7 với nhãn tay).", "",
          "## 5. Hạn chế", "",
          "- Ngày đăng của tập giữ lại nằm sau khoảng dev: hệ số ngày đăng của nhãn phải ngoại suy (~6 tuần).",
          "- User tập giữ lại không có bài nào trong mẫu SMP trước mốc (tài khoản có thể đã lâu năm); bài cuối kỳ có thể "
          "chưa tích luỹ đủ `popularity`.",
          "- `popularity` chưa rõ đo gì; followers không rõ ghi lúc nào và có thể đã tăng nhờ chính video.",
          "- Sau lần mở này, mọi dùng thêm `popularity` tập giữ lại (H3, caption, so sánh bộ tự thu...) là **hậu kiểm**, "
          "không có tiêu chí (mục 3.5.8).",
          f"- Thời gian chạy: {vi(meta['seconds'] / 60, 1)} phút.", ""]
    p.report.parent.mkdir(parents=True, exist_ok=True)
    p.report.write_text("\n".join(L), encoding="utf-8")
    print("report ->", p.report)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-locked", action="store_true", help="verify lock 1 and lock 2 of the P3 final plan (PLAN.md 7)")
    ap.add_argument("--report-only", action="store_true", help="rewrite the report from the result files")
    ap.add_argument("--dryrun", action="store_true", help="fake popularity (seed 42); never reads the real holdout popularity")
    ap.add_argument("--signal", action="store_true", help="with --dryrun: inject a content signal (positive control)")
    ap.add_argument("--fresh", action="store_true", help="with --dryrun: delete the dry-run log and results first")
    ap.add_argument("--after-technical-error", action="store_true",
                    help="rerun after a technical error: last start ended with an error line or nothing (appendix 2)")
    a = ap.parse_args()
    if DATASET != "smp":
        raise SystemExit("p3_holdout runs on SMP only (SVV_DATASET=smp)")
    if a.signal and not a.dryrun:
        raise SystemExit("--signal is a dry-run option")
    if a.fresh and not a.dryrun:
        raise SystemExit("--fresh is a dry-run option (the real log is never deleted)")
    p = Paths(("dryrun_signal" if a.signal else "dryrun") if a.dryrun else "real")
    if a.report_only:
        if p.mode == "real":
            require_plan_lock(block=P3_FINAL)
        report(p)
        return
    if p.mode == "real":
        if not a.plan_locked:
            raise SystemExit("the holdout is opened only under the locked plan: pass --plan-locked (lock 1 + lock 2)")
    else:
        require_plan_lock(block=P3_FINAL)
        if a.fresh:
            for f in [p.log, *p.results(), p.report, p.partial, p.traceback]:
                f.unlink(missing_ok=True)
    run(p, a.after_technical_error)
    report(p)


if __name__ == "__main__":
    main()
