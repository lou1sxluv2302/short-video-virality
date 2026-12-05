"""P3 final plan section 2 (reports/p3_final_plan.md, lock 1): H3 - exploratory, SMP dev set only.

Which feature groups does the model lean on in each video type?
  1. In each dev fold (split.parquet `fold`, 5 folds by user): label fit on the training part, model `all`
     (controls + 6 groups) exactly as h1_ablation.run_variant, SHAP of the test posts with
     shap.TreeExplainer (default feature_perturbation = tree_path_dependent, raw log-odds output).
     Replication check: the OOF predictions must equal data/results/h1_oof.parquet (`all`); else stop.
  2. imp_g = sum |SHAP| over the features of group g (embedding PCs belong to their group; controls separate).
  3. share_g = imp_g / sum of the 6 content groups; posts with sum 0 are dropped (count reported);
     per-type statistic = mean of the per-post shares.
  4. Kruskal-Wallis of share_g across types, 6 groups x 2 axes (form 5, intent 4) = family of 12 p-values,
     with-duration version only; Benjamini-Hochberg q < 0.05; eps2 = H / (n - 1)
     (< 0.01 negligible, 0.01-0.06 small, >= 0.06 medium or larger).
  5. q < 0.05: mean share by type with a user-bootstrap CI95% (2,000 draws, seed 42).
  6. Descriptive: heatmaps, mean |SHAP| of the controls by type, no-duration version (descriptive only).
The holdout is never used: rows come from label_source.smp_dev (dev rows only).

    $env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.p3_h3 --plan-locked
    ... --plan-locked --report-only      # rewrite reports/p3_h3.md + figures from data/results/h3_*
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import kruskal

from src.extract.common import DATASET, RESULTS, ROOT, SEED, md_table
from src.labeling.plan_lock import P3_FINAL, require_plan_lock, sha256
from src.labeling.video_type_groups import FORM_VI, FORMS, INTENT_VI, INTENTS
from src.model.bootstrap import N_BOOT, ci95, user_bootstrap
from src.model.features import EMBEDDINGS, TABLE, dev_rows, feature_groups, near_constant
from src.model.h1_ablation import GROUP_VI, LGB_PARAMS, N_PCA, fold_design, fold_pcas
from src.model.label_source import SMP, smp_dev

PLAN_FILE = ROOT / "reports" / "p3_final_plan.md"
REPORT = ROOT / "reports" / "p3_h3.md"
FIG_DIR = ROOT / "reports" / "figures"
H1_OOF = RESULTS / "h1_oof.parquet"
POST_FILE = RESULTS / "h3_post.parquet"        # per post: shares, imp_g, |SHAP| of controls, OOF prediction
KW_FILE = RESULTS / "h3_kw.csv"                # Kruskal-Wallis (with duration = family of 12; no duration = descriptive)
CI_FILE = RESULTS / "h3_share_ci.csv"          # mean share by type + user-bootstrap CI95%
META_FILE = RESULTS / "h3_meta.json"
CMD = "$env:PYTHONUTF8=1; .venv\\Scripts\\python.exe -m src.model.p3_h3 --plan-locked"
AXES = {"form": (FORMS, FORM_VI, "hình thức"), "intent": (INTENTS, INTENT_VI, "ý định")}
VARIANTS = {"with_duration": "có thời lượng", "no_duration": "không thời lượng"}
ALPHA = 0.05
OOF_TOL = 1e-12
CONTROL_VI = {"log_followers": "log(followers)", "post_day": "ngày đăng", "log_duration": "log(thời lượng)"}


# ------------------------------------------------------------------ formatting (Vietnamese separators)
def vi(x: float, nd: int = 3, sign: bool = False) -> str:
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def vint(x) -> str:
    return vi(float(x), 0)


def pct(x: float, nd: int = 1) -> str:
    return vi(100 * x, nd) + "%"


def sci(x: float) -> str:
    return f"{x:.1e}".replace(".", ",")


def pval(p: float) -> str:
    return sci(p) if p < 1e-4 else vi(p, 4)


def eps_reading(e: float) -> str:
    return "không đáng kể" if e < 0.01 else "nhỏ" if e < 0.06 else "trung bình trở lên"


# ------------------------------------------------------------------ computation
def shap_matrix(model, x: pd.DataFrame) -> tuple[np.ndarray, float]:
    """SHAP values (log-odds, tree_path_dependent) and the max additivity error vs the raw score."""
    ex = shap.TreeExplainer(model)
    assert ex.feature_perturbation == "tree_path_dependent", ex.feature_perturbation
    sv = ex.shap_values(x)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    base = np.ravel(ex.expected_value)[-1]
    err = np.abs(sv.sum(1) + base - model.predict(x, raw_score=True)).max()
    return sv, float(err)


def feature_group_of(cols: list[str], controls: list[str], groups: dict) -> dict[str, str]:
    g_of = {c: "control" for c in controls}
    for g, cs in groups.items():
        g_of.update({c: g for c in cs})
        if g in EMBEDDINGS:
            g_of.update({f"{g}_pc{i}": g for i in range(N_PCA)})
    missing = [c for c in cols if c not in g_of]
    assert not missing, missing
    return g_of


def run_variant_shap(dev: pd.DataFrame, variant: str, groups: dict) -> tuple[pd.DataFrame, float]:
    """Per post: OOF prediction of `all`, imp_g of every group, |SHAP| of each control (same steps as
    h1_ablation.run_variant for the `all` configuration)."""
    src = SMP
    controls = src.controls[variant]
    on = (True, list(groups))
    y_all = dev[src.target].to_numpy(float)
    out = pd.DataFrame(index=dev.index, dtype=float)
    max_err = 0.0
    for tr, te in src.folds(dev):
        lab = src.labeler(variant).fit(dev[tr], y_all[tr])
        ytr = lab.label(dev[tr], y_all[tr])
        pcas = fold_pcas(dev, tr, te)
        xtr, xte = fold_design(dev, tr, te, controls, on, groups, pcas)
        m = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr, ytr)
        out.loc[te, "pred_all"] = m.predict_proba(xte)[:, 1]
        sv, err = shap_matrix(m, xte)
        max_err = max(max_err, err)
        a = pd.DataFrame(np.abs(sv), columns=list(xte.columns), index=xte.index)
        g_of = feature_group_of(list(xte.columns), controls, groups)
        for g in ["control", *groups]:
            out.loc[te, f"imp_{g}"] = a[[c for c in a if g_of[c] == g]].sum(axis=1)
        for c in controls:
            out.loc[te, f"abs_{c}"] = a[c]
    return out, max_err


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q)."""
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def kw_tests(post: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        d = post[(post.variant == v) & post.kept]
        for ax, (types, _, _) in AXES.items():
            for g in groups:
                samples = [d.loc[d[ax] == t, f"share_{g}"].to_numpy() for t in types]
                h, p = kruskal(*samples)
                n = sum(len(s) for s in samples)
                rows.append({"variant": v, "axis": ax, "group": g, "n": n, "k": len(types), "H": h, "p": p,
                             "eps2": h / (n - 1)})
    kw = pd.DataFrame(rows)
    fam = kw.variant == "with_duration"
    kw["family"] = fam
    kw.loc[fam, "q"] = bh(kw.loc[fam, "p"].to_numpy())
    kw["q_sig"] = fam & (kw["q"] < ALPHA)
    kw["reading"] = kw["eps2"].map(eps_reading)
    return kw


def share_ci(post: pd.DataFrame, groups: list[str], kw: pd.DataFrame) -> pd.DataFrame:
    """Mean share by type (every variant x axis x group) + user-bootstrap CI95% for the q < 0.05 tests."""
    rows = []
    for v in VARIANTS:
        d = post[(post.variant == v) & post.kept].reset_index(drop=True)
        for ax, (types, _, _) in AXES.items():
            codes = pd.Categorical(d[ax], categories=types).codes
            assert (codes >= 0).all()
            sh = d[[f"share_{g}" for g in groups]].to_numpy()
            k = len(types)
            sig = set(kw[(kw.variant == v) & (kw.axis == ax) & kw.q_sig].group)
            boot = None
            if sig:
                def stat(idx):
                    cnt = np.bincount(codes[idx], minlength=k)
                    if (cnt == 0).any():
                        return None
                    return np.stack([np.bincount(codes[idx], weights=sh[idx, j], minlength=k) / cnt
                                     for j in range(len(groups))], 1)
                boot = user_bootstrap(d["uid"].to_numpy(), stat, N_BOOT)
            for ti, t in enumerate(types):
                mask = codes == ti
                for j, g in enumerate(groups):
                    r = {"variant": v, "axis": ax, "type": t, "group": g, "n": int(mask.sum()),
                         "mean_share": sh[mask, j].mean(), "q_sig": g in sig}
                    if g in sig:
                        r["ci_lo"], r["ci_hi"] = ci95(boot[:, ti, j])
                        r["n_boot"] = len(boot)
                    rows.append(r)
    return pd.DataFrame(rows)


def compute() -> None:
    t0 = time.time()
    table = pd.read_parquet(TABLE)
    groups = feature_groups(table)
    dropped = list(near_constant(dev_rows(table)).query("drop")["feature"])
    dev = smp_dev(table)          # dev rows only; holdout popularity is never kept, printed or summarised
    assert (dev["split"] == "dev").all() and dev["popularity"].notna().all()
    assert dev[list(AXES)].notna().all().all(), "form/intent missing on dev"
    h1 = pd.read_parquet(H1_OOF)
    parts, checks = [], {}
    for v in VARIANTS:
        print(f"[{v}] folds + SHAP ...", flush=True)
        res, err = run_variant_shap(dev, v, groups)
        ref = h1[h1.variant == v].set_index("pid")["all"].reindex(dev["pid"]).to_numpy(float)
        diff = float(np.nanmax(np.abs(res["pred_all"].to_numpy() - ref)))
        ok = bool(np.isfinite(ref).all() and diff <= OOF_TOL)
        checks[v] = {"oof_max_abs_diff": diff, "oof_match": ok, "shap_additivity_max_err": err}
        print(f"[{v}] OOF vs h1_oof.parquet: max |diff| = {diff:.3g} -> {'MATCH' if ok else 'MISMATCH'}; "
              f"SHAP additivity max err {err:.3g}", flush=True)
        if v == "with_duration" and not ok:
            raise SystemExit("replication check FAILED: OOF predictions of `all` differ from h1_oof.parquet - stop")
        res.insert(0, "variant", v)
        for c in ["pid", "uid", "fold", "form", "intent"]:
            res.insert(1, c, dev[c].to_numpy())
        tot = res[[f"imp_{g}" for g in groups]].sum(axis=1)
        res["kept"] = tot > 0
        for g in groups:
            res[f"share_{g}"] = np.where(res["kept"], res[f"imp_{g}"] / tot.where(tot > 0), np.nan)
        parts.append(res)
    post = pd.concat(parts, ignore_index=True)
    post.to_parquet(POST_FILE, index=False)
    kw = kw_tests(post, list(groups))
    kw.to_csv(KW_FILE, index=False)
    share_ci(post, list(groups), kw).to_csv(CI_FILE, index=False)
    meta = {"plan": PLAN_FILE.relative_to(ROOT).as_posix(), "plan_sha256": sha256(PLAN_FILE),
            "n_dev": len(dev), "n_users": int(dev["uid"].nunique()),
            "groups": {g: len(c) for g, c in groups.items()}, "dropped_near_constant": dropped,
            "checks": checks, "n_boot": N_BOOT, "seed": SEED, "seconds": time.time() - t0,
            "versions": {"shap": shap.__version__, "lightgbm": lgb.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__}}
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("results ->", POST_FILE.name, KW_FILE.name, CI_FILE.name, META_FILE.name)


# ------------------------------------------------------------------ figures + report
def heatmap(ci: pd.DataFrame, variant: str, groups: list[str]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [5, 4]})
    d = ci[ci.variant == variant]
    vmax = d["mean_share"].max()
    for a, (ax, (types, names, ax_vi)) in zip(axs, AXES.items()):
        m = d[d.axis == ax].pivot(index="group", columns="type", values="mean_share").loc[groups, types]
        im = a.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(groups)):
            for j in range(len(types)):
                val = m.iat[i, j]
                a.text(j, i, vi(100 * val, 1), ha="center", va="center", fontsize=9,
                       color="white" if val > 0.6 * vmax else "black")
        a.set_xticks(range(len(types)), [names[t] for t in types], fontsize=9)
        a.set_yticks(range(len(groups)), [GROUP_VI[g] for g in groups] if ax == "form" else [], fontsize=9)
        a.set_title(f"Trục {ax_vi}", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.8, label="tỷ phần SHAP trung bình (0-1)")
    fig.suptitle(f"H3 (khám phá, dev SMP): tỷ phần |SHAP| theo nhóm nội dung, %, bản {VARIANTS[variant]}",
                 fontsize=11)
    path = FIG_DIR / f"h3_share_heatmap_{variant}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def share_table(ci: pd.DataFrame, variant: str, ax: str, groups: list[str]) -> list[str]:
    types, names, _ = AXES[ax]
    d = ci[(ci.variant == variant) & (ci.axis == ax)].set_index(["type", "group"])
    rows = [[names[t], vint(d.loc[(t, groups[0]), "n"]), *[pct(d.loc[(t, g), "mean_share"]) for g in groups]]
            for t in types]
    return md_table(["Loại", "Số bài", *[GROUP_VI[g] for g in groups]], rows)


def control_table(post: pd.DataFrame, variant: str, groups: list[str]) -> list[str]:
    d = post[(post.variant == variant)]
    ctrls = [c[4:] for c in d.columns if c.startswith("abs_") and d[c].notna().any()]
    rows = []
    for ax, (types, names, ax_vi) in AXES.items():
        for t in types:
            s = d[d[ax] == t]
            content = s[[f"imp_{g}" for g in groups]].sum(axis=1)
            rows.append([ax_vi, names[t], vint(len(s)), *[vi(s[f"abs_{c}"].mean(), 3) for c in ctrls],
                         vi(s["imp_control"].mean(), 3), vi(content.mean(), 3),
                         pct((s["imp_control"] / (s["imp_control"] + content)).mean())])
    s = d
    content = s[[f"imp_{g}" for g in groups]].sum(axis=1)
    rows.append(["tất cả", "", vint(len(s)), *[vi(s[f"abs_{c}"].mean(), 3) for c in ctrls],
                 vi(s["imp_control"].mean(), 3), vi(content.mean(), 3),
                 pct((s["imp_control"] / (s["imp_control"] + content)).mean())])
    return md_table(["Trục", "Loại", "Số bài", *[f"\\|SHAP\\| {CONTROL_VI[c]}" for c in ctrls],
                     "Tổng biến kiểm soát", "Tổng 6 nhóm nội dung", "Tỷ phần kiểm soát / tổng"], rows)


def report() -> None:
    post = pd.read_parquet(POST_FILE)
    kw, ci = pd.read_csv(KW_FILE), pd.read_csv(CI_FILE)
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    groups = list(meta["groups"])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figs = {v: heatmap(ci, v, groups) for v in VARIANTS}
    ck = meta["checks"]
    fam = kw[kw.family].copy()
    n_sig = int(fam.q_sig.sum())
    L = ["# P3 - H3 (khám phá): mô hình dựa vào nhóm đặc trưng nào ở từng dạng video?", "",
         f"Sinh tự động bởi `{CMD}` từ `data/results/h3_post.parquet`, `h3_kw.csv`, `h3_share_ci.csv`, "
         f"`h3_meta.json`. Theo kế hoạch đã khoá `{meta['plan']}` mục 2 (sha256 `{meta['plan_sha256'][:12]}…`, "
         "khoá 1 ngày 2026-12-05). **Phân tích khám phá, chỉ trên tập phát triển SMP**; tập giữ lại không dùng.", "",
         "## Dữ liệu và cách tính", "",
         f"- Tập phát triển: {vint(meta['n_dev'])} bài / {vint(meta['n_users'])} user; 5 fold theo user "
         "(cột `fold` của `split.parquet`).",
         "- Mỗi fold: nhãn vượt kỳ vọng fit trên phần train; mô hình `all` (biến kiểm soát + 6 nhóm) đúng như "
         "`h1_ablation.py` (LightGBM tham số cố định, seed 42, PCA(16) embedding fit trong fold).",
         "- SHAP: `shap.TreeExplainer`, `feature_perturbation` mặc định (`tree_path_dependent`), thang log-odds. "
         f"Sai số cộng tính lớn nhất (tổng SHAP + giá trị gốc so với điểm thô): "
         + "; ".join(f"{VARIANTS[v]} {sci(ck[v]['shap_additivity_max_err'])}" for v in VARIANTS) + ".",
         "- imp_g = Σ |SHAP| các đặc trưng của nhóm g (PC embedding tính vào nhóm của chúng; biến kiểm soát là "
         "nhóm riêng). share_g = imp_g / Σ imp của 6 nhóm nội dung; số liệu theo loại = **trung bình các tỷ phần "
         "theo bài**.",
         "- Bài bị bỏ vì tổng imp nội dung bằng 0: " + "; ".join(
             f"{VARIANTS[v]} {vint((~post[post.variant == v].kept).sum())}" for v in VARIANTS) + ".",
         "- Đặc trưng theo nhóm (sau khi bỏ gần hằng): " + "; ".join(
             f"{GROUP_VI[g]} {n}" + (f" + {N_PCA} PC" if g in EMBEDDINGS else "") for g, n in meta["groups"].items())
         + ". Đã bỏ (gần hằng, tính trên dev): " + ", ".join(f"`{c}`" for c in meta["dropped_near_constant"]) + ".",
         "- Trục hình thức (5 nhóm) và ý định (4 nhóm): Haiku v3, cột `form`/`intent` của `model_table.parquet`.", "",
         "## Kiểm tra lặp lại", ""]
    for v in VARIANTS:
        c = ck[v]
        L += [f"- Bản {VARIANTS[v]}: dự đoán OOF của mô hình `all` so với `data/results/h1_oof.parquet` - "
              f"chênh tuyệt đối lớn nhất {vi(c['oof_max_abs_diff'], 1) if c['oof_max_abs_diff'] == 0 else sci(c['oof_max_abs_diff'])} → "
              + ("**trùng**." if c["oof_match"] else "**không trùng**.")
              + (" (bắt buộc theo kế hoạch)" if v == "with_duration" else " (kiểm thêm, không bắt buộc)")]
    L += ["", "## Họ 12 kiểm định Kruskal-Wallis (bản có thời lượng)", "",
          "share_g giữa các loại, 6 nhóm × 2 trục. Hiệu chỉnh Benjamini-Hochberg trên 12 giá trị p; ngưỡng q < 0,05. "
          "ε² = H / (n − 1). Cách đọc ghi trước: ε² < 0,01 không đáng kể (dù q < 0,05), 0,01-0,06 nhỏ, ≥ 0,06 "
          "trung bình trở lên.", ""]
    L += md_table(["Trục", "Nhóm", "n", "H", "bậc tự do", "p", "q (BH)", "ε²", "Cách đọc", "q < 0,05"],
                  [[AXES[r.axis][2], GROUP_VI[r.group], vint(r.n), vi(r.H, 2), vint(r.k - 1), pval(r.p), pval(r.q),
                    vi(r.eps2, 5), r.reading, "có" if r.q_sig else "không"] for r in fam.itertuples()])
    n_sig_nonneg = int((fam.q_sig & (fam.eps2 >= 0.01)).sum())
    L += [f"**Tóm tắt:** {n_sig}/12 kiểm định có q < 0,05; trong đó {n_sig_nonneg} có ε² ≥ 0,01 (ít nhất "
          f"\"nhỏ\"), {n_sig - n_sig_nonneg} không đáng kể theo cách đọc ghi trước. ε² lớn nhất "
          f"{vi(fam.eps2.max(), 5)} ({GROUP_VI[fam.loc[fam.eps2.idxmax(), 'group']]}, trục "
          f"{AXES[fam.loc[fam.eps2.idxmax(), 'axis']][2]}).", ""]
    L += ["## Kiểm định có q < 0,05: trung bình share theo loại, CI95% bootstrap theo user", "",
          f"Rút user có hoàn lại ({vint(meta['n_boot'])} lần, seed {meta['seed']}), tính trung bình share theo loại "
          "trên mọi bài của các user được rút.", ""]
    sig = fam[fam.q_sig]
    if sig.empty:
        L += ["Không có kiểm định nào đạt q < 0,05.", ""]
    for r in sig.itertuples():
        types, names, ax_vi = AXES[r.axis]
        d = ci[(ci.variant == "with_duration") & (ci.axis == r.axis) & (ci.group == r.group)].set_index("type")
        hi, lo = d["mean_share"].idxmax(), d["mean_share"].idxmin()
        L += [f"### {GROUP_VI[r.group]} - trục {ax_vi} (q = {pval(r.q)}, ε² = {vi(r.eps2, 5)}, {r.reading})", ""]
        L += md_table(["Loại", "Số bài", "Share trung bình", "CI95%"],
                      [[names[t], vint(d.loc[t, "n"]), pct(d.loc[t, "mean_share"]),
                        f"[{pct(d.loc[t, 'ci_lo'])}; {pct(d.loc[t, 'ci_hi'])}]"] for t in types])
        L += [f"Cao nhất: {names[hi]} ({pct(d.loc[hi, 'mean_share'])}); thấp nhất: {names[lo]} "
              f"({pct(d.loc[lo, 'mean_share'])}). Số lần bootstrap dùng được: {vint(d['n_boot'].iloc[0])}.", ""]
    for v, title in [("with_duration", "Mô tả - bản có thời lượng"), ("no_duration", "Bản không thời lượng (chỉ mô tả)")]:
        L += [f"## {title}", ""]
        if v == "no_duration":
            L += ["Cùng cách tính, chỉ để mô tả: không có giá trị p/q, không có kết luận kiểm định. ε² dưới đây chỉ là "
                  "cỡ khác biệt mô tả.", ""]
        allp = post[(post.variant == v) & post.kept]
        L += ["Share trung bình trên mọi bài: " + "; ".join(
            f"{GROUP_VI[g]} {pct(allp[f'share_{g}'].mean())}" for g in groups) + ".", ""]
        for ax, (_, _, ax_vi) in AXES.items():
            L += [f"### Share trung bình theo loại - trục {ax_vi}", ""]
            L += share_table(ci, v, ax, groups)
        if v == "no_duration":
            nd = kw[kw.variant == v]
            L += ["### ε² mô tả (bản không thời lượng)", ""]
            L += md_table(["Nhóm", *[f"ε² trục {AXES[a][2]}" for a in AXES]],
                          [[GROUP_VI[g], *[f"{vi(nd[(nd.axis == a) & (nd.group == g)].eps2.iloc[0], 5)} "
                                           f"({nd[(nd.axis == a) & (nd.group == g)].reading.iloc[0]})" for a in AXES]]
                           for g in groups])
        L += [f"Heatmap: `{figs[v]}`", "", f"![H3 {VARIANTS[v]}](figures/{figs[v].split('/')[-1]})", "",
              "### Trung bình |SHAP| của biến kiểm soát theo loại (log-odds)", ""]
        L += control_table(post, v, groups)
    L += ["## Diễn giải (ghi trước trong kế hoạch)", "",
          "- Khác biệt tỷ phần SHAP chỉ cho biết mô hình **dựa vào** nhóm nào ở dạng nào. Nó có thể đến từ phân phối "
          "đặc trưng khác nhau giữa các dạng (ví dụ dạng nói có nhiều lời nên đặc trưng ASR có nhiều biến thiên hơn), "
          "không nhất thiết từ \"ngữ pháp\" nội dung khác nhau, và không nói gì về nhân quả.",
          "- Đây là khám phá: không có tiêu chí \"đạt\", không phải phát hiện xác nhận, không dùng để sửa mô hình.",
          "- SHAP giải thích mô hình `all`, mà mô hình này chỉ thêm tín hiệu nhỏ so với biến kiểm soát (xem "
          "`reports/p3_h1.md`); tỷ phần là của một mô hình yếu.",
          "", "## Hạn chế", "",
          "- Kruskal-Wallis giả định các bài độc lập, trong khi 267 user có > 1 bài, nên p hơi lạc quan (CI bootstrap "
          "theo user không có hạn chế này).",
          "- Trục ý định chỉ suy từ nhãn cũ; cả hai trục do Haiku v3 gán tự động.",
          "- SHAP `tree_path_dependent` phân bổ đóng góp theo cấu trúc cây; khi đặc trưng tương quan, phần chia giữa "
          "các nhóm có thể dịch chuyển.",
          "- `popularity` chưa rõ đo gì; followers có thể đã tăng nhờ chính video.",
          "- *(Ghi chú thêm khi thực thi, sau khi thấy kết quả - không có trong kế hoạch):* imp_g là tổng |SHAP| nên "
          "tăng theo số cột của nhóm; ba nhóm có embedding (caption/tag, ASR, OCR) có thêm 16 PC mỗi nhóm nên mức tỷ "
          "phần của chúng cao hơn một phần vì số cột. So sánh giữa các loại trong cùng một nhóm không bị ảnh hưởng trực "
          "tiếp bởi điều này, nhưng không nên đọc mức tỷ phần giữa các nhóm như thứ hạng tầm quan trọng.",
          "- *(Ghi chú thêm khi thực thi, sau khi thấy kết quả):* với n = 3.400 gần như mọi khác biệt đều có q < 0,05; "
          "theo cách đọc ghi trước, chỉ ε² mới phân biệt khác biệt đáng kể với khác biệt không đáng kể.", "",
          "## Mức tin cậy", "",
          "- Số liệu mô tả (tỷ phần, ε²): **Medium** - tính tự động, mô hình lặp lại đúng H1, nhưng SHAP của mô hình "
          "yếu và Haiku gán nhãn trục.",
          "- Bất kỳ diễn giải nào về \"ngữ pháp\" khác nhau theo dạng video: **Low** - khám phá, có giải thích thay thế "
          "(phân phối đặc trưng).", "",
          f"Thời gian chạy: {vi(meta['seconds'] / 60, 1)} phút. Phiên bản: "
          + ", ".join(f"{k} {x}" for k, x in meta["versions"].items()) + ".", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-locked", action="store_true", help="verify the P3 final plan sha256 (PLAN.md section 7)")
    ap.add_argument("--report-only", action="store_true", help="rewrite the report from data/results/h3_*")
    a = ap.parse_args()
    if DATASET != "smp":
        raise SystemExit("p3_h3 runs on SMP only (SVV_DATASET=smp)")
    if not a.plan_locked:
        raise SystemExit("H3 runs only under the locked P3 final plan: pass --plan-locked")
    require_plan_lock(block=P3_FINAL)
    if not a.report_only:
        compute()
    report()


if __name__ == "__main__":
    main()
