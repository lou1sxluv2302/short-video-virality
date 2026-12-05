"""Section 5 of the frozen plan (reports/analysis_plan_tiktok_self.md): labels R-acc and R-smp on the
self-collected TikTok set, their description (5.1) and the label-revision triggers T1/T2 (5.2).

Reads views, controls and sensitivity flags only: no content feature, no Haiku label, no model table (plan 5.1).
All labels are out-of-fold on fold_s42 (labeler and threshold fit on the training folds).
  R-acc: acc_label.oof_acc on the account deviation d (with / without duration).
  R-smp: ExpectedLabeler with y = log10(views), controls log_followers + post_day (+ log_duration).

    PYTHONUTF8=1 SVV_DATASET=tiktok_self .venv/Scripts/python.exe -m src.labeling.t2_labels --plan-locked

Writes data/labels_tiktok_self/labels.parquet, data/labels_tiktok_self/t2_summary.json, reports/t2_labels.md.
The report never names an account (decision A1): accounts appear only as counts or distributions.
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import argparse
import json

import numpy as np
import pandas as pd

from src.extract.common import DS_LABELS, ROOT, SEED, md_table
from src.labeling import acc_label as A
from src.labeling.expected_label import ExpectedLabeler, jaccard
from src.labeling.plan_lock import require_plan_lock

LABELS_FILE = DS_LABELS / "labels.parquet"
SUMMARY_FILE = DS_LABELS / "t2_summary.json"
REPORT = ROOT / "reports" / "t2_labels.md"
FOLD = f"fold_s{SEED}"
TOPS = (0.10, 0.20, 0.30)
TIER_ORDER = ["<1k", "1k-10k", "10k-100k", "100k-1m", "1m+"]
LABELS = {"acc": "R-acc", "acc_nodur": "R-acc không TL", "smp": "R-smp", "smp_nodur": "R-smp không TL"}


# ------------------------------------------------------------------ number format (Vietnamese)
def vi(x: float, nd: int = 3, sign: bool = False) -> str:
    s = f"{x:+,.{nd}f}" if sign else f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def vint(x) -> str:
    return vi(float(x), 0)


def pct(x: float, nd: int = 1) -> str:
    return vi(100 * x, nd) + "%"


# ------------------------------------------------------------------ data
def load_data() -> tuple[pd.DataFrame, list[str], pd.DataFrame, dict]:
    """Analysis sample + account deviation (main variant) + fold_s42. Excluded accounts (< MIN_REF) dropped."""
    s = A.analysis_sample()
    acc = A.load_accounts()
    listing = A.load_listing(with_views=True)
    ref = A.reference_set(listing, acc)
    views = listing.set_index("id")["view_count"]
    dev = A.account_deviation(s, ref, views)
    excluded = list(dev.attrs["excluded"])
    folds = pd.read_parquet(A.FOLDS_FILE)
    keep = ["pid", "handle", "id", "ts", "followers", "log_followers", "log_duration", "log_age", "post_day",
            "age_days", "entry_route", "tier", "market", "stratum"]
    df = (s[keep].merge(dev, on="pid", validate="1:1")
          .merge(folds[["pid", "handle", FOLD]].rename(columns={"handle": "handle_f"}), on="pid", validate="1:1"))
    if not (df["handle"] == df["handle_f"]).all():
        raise SystemExit("folds.parquet handle mismatch")
    df["views"] = df["id"].map(views).astype(float)
    df = df.drop(columns="handle_f").sort_values("pid").reset_index(drop=True)
    n_ref = ref.groupby("handle").size()
    meta = {"n_sample": len(s), "n_accounts_sample": int(s["handle"].nunique()),
            "excl_nref": sorted(int(n_ref.get(h, 0)) for h in excluded)}
    return df, excluded, ref[ref["handle"].isin(df["handle"].unique())].reset_index(drop=True), meta


# ------------------------------------------------------------------ out-of-fold labels
def oof_labels(df: pd.DataFrame, kind: str, controls: str, top: float = A.TOP) -> pd.DataFrame:
    """z, label, threshold and dz/dlog10(views) per row, each fold scored by a labeler fit on the other folds.

    kind "acc": AccLabeler on d (z = (d - f) / sd, d = (log10 v - m) / s_a -> dz/dlog v = 1 / (s_a sd)).
    kind "smp": ExpectedLabeler on log_views (z = resid / scale -> dz/dlog v = 1 / scale)."""
    out = pd.DataFrame(index=df.index, columns=["z", "label", "thr", "dz"], dtype=float)
    for k in range(A.N_FOLDS):
        tr, te = df[FOLD] != k, df[FOLD] == k
        if kind == "acc":
            y = df["d"].to_numpy(float)
            lab = A.AccLabeler(controls, top).fit(df[tr], y[tr])
            dz = 1.0 / (df.loc[te, "s_a"].to_numpy(float) * lab.sd_)
        else:
            y = df["log_views"].to_numpy(float)
            lab = ExpectedLabeler(controls, top).fit(df[tr], y[tr])
            dz = 1.0 / lab._scale(df[te])
        z = lab.residual(df[te], y[te])
        out.loc[te, "z"], out.loc[te, "thr"], out.loc[te, "dz"] = z, lab.threshold_, dz
        out.loc[te, "label"] = (z >= lab.threshold_).astype(float)
    return out


def all_labels(df: pd.DataFrame) -> dict[tuple[str, float], pd.DataFrame]:
    res = {}
    for top in TOPS:
        for key in LABELS:
            kind, controls = ("acc" if key.startswith("acc") else "smp"), ("no_duration" if key.endswith("nodur") else "with_duration")
            res[(key, top)] = oof_labels(df, kind, controls, top)
    # cross-check against the reference implementations (acc_label.oof_acc, label_source R-smp)
    from src.model.label_source import tiktok_sources
    src = tiktok_sources(FOLD)["r_smp"]
    for key, controls in [("acc", "with_duration"), ("acc_nodur", "no_duration")]:
        ref = A.oof_acc(df, FOLD, controls)
        if not (np.allclose(ref["z_acc"], res[(key, A.TOP)]["z"]) and (ref["label"] == res[(key, A.TOP)]["label"]).all()):
            raise SystemExit(f"{key}: mismatch with acc_label.oof_acc")
    for key, controls in [("smp", "with_duration"), ("smp_nodur", "no_duration")]:
        if not np.allclose(src.oof_gap(df, controls), res[(key, A.TOP)]["z"]):
            raise SystemExit(f"{key}: mismatch with label_source r_smp.oof_gap")
    return res


def straddle(df: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """Rounding interval [v - u/2, v + u) of the video's own views crosses its threshold (m, s_a, fold fit held)."""
    v = df["views"].to_numpy(float)
    u = A.round_unit(v)
    lo, hi = np.log10(np.maximum(v - u / 2, 1)) - np.log10(v), np.log10(v + u) - np.log10(v)
    z, thr, dz = r["z"].to_numpy(float), r["thr"].to_numpy(float), r["dz"].to_numpy(float)
    return pd.Series((u > 0) & (z + lo * dz < thr) & (z + hi * dz >= thr), index=df.index)


def neighbour_span_days(df: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    """Days between the first and last of the N_LOCAL reference posts used for m_i (as acc_label._centre)."""
    span = pd.Series(np.nan, index=df.index)
    for h, r in ref.groupby("handle"):
        s = df[df["handle"] == h]
        if s.empty:
            continue
        r = r.sort_values("timestamp")
        ts, ids = r["timestamp"].to_numpy(float), r["id"].to_numpy()
        pos = {x: i for i, x in enumerate(ids)}
        for idx, row in s.iterrows():
            keep = np.ones(len(ts), bool)
            if row["id"] in pos:
                keep[pos[row["id"]]] = False
            t = ts[keep]
            k = min(A.N_LOCAL, len(t))
            start = int(np.clip(np.searchsorted(t, row["ts"]) - A.N_LOCAL // 2, 0, len(t) - k))
            span[idx] = (t[start + k - 1] - t[start]) / 86400
    return span


def sa_quintile(df: pd.DataFrame) -> pd.Series:
    """Quintile of s_a over accounts, as label_triggers (rank method=first in handle order)."""
    acc_s = df.groupby("handle")["s_a"].first().sort_index()
    q = pd.qcut(acc_s.rank(method="first"), 5, labels=False)
    return df["handle"].map(q)


# ------------------------------------------------------------------ report
def dist_table(cols: dict[str, pd.Series]) -> list[str]:
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    stats = {n: [vint(s.notna().sum()), vi(s.mean()), vi(s.std()), vi(s.skew()), vi(s.min()),
                 *[vi(s.quantile(q)) for q in qs], vi(s.max())] for n, s in cols.items()}
    names = ["n", "Trung bình", "SD", "Skewness", "Min", *[f"P{int(q * 100)}" for q in qs], "Max"]
    return md_table(["Thống kê", *cols], [[nm, *[stats[c][i] for c in cols]] for i, nm in enumerate(names)])


def group_table(df: pd.DataFrame, lab: pd.DataFrame, g: pd.Series, title: str, order=None) -> list[str]:
    t = lab.assign(g=g.to_numpy(), handle=df["handle"].to_numpy())
    keys = order if order is not None else sorted(t["g"].dropna().unique())
    rows = []
    for k in keys:
        v = t[t["g"] == k]
        if v.empty:
            continue
        rows.append([str(k), vint(len(v)), vint(v["handle"].nunique()), *[pct(v[c].mean()) for c in LABELS]])
    return [f"**{title}**", ""] + md_table([title, "Video", "Tài khoản", *LABELS.values()], rows)


def build(df: pd.DataFrame, excluded: list[str], ref: pd.DataFrame, meta: dict, res: dict, trig: dict) -> tuple[list[str], dict]:
    main = pd.DataFrame({k: res[(k, A.TOP)]["label"] for k in LABELS})
    z = {k: res[(k, A.TOP)]["z"] for k in LABELS}
    n_ref_acc = df.groupby("handle")["n_ref"].first()
    span = neighbour_span_days(df, ref)
    acc_span = span.groupby(df["handle"]).median()
    qa = sa_quintile(df)
    per_acc = main.assign(handle=df["handle"]).groupby("handle")
    rate_acc, sum_acc, n_acc = per_acc.mean(), per_acc.sum(), per_acc.size()
    both = {k: int(((sum_acc[k] > 0) & (sum_acc[k] < n_acc)).sum()) for k in LABELS}
    strad = {k: int(straddle(df, res[(k, A.TOP)]).sum()) for k in LABELS}
    jac = {top: {"acc_vs_smp": jaccard(res[("acc", top)]["label"], res[("smp", top)]["label"]),
                 "acc_nodur_vs_smp_nodur": jaccard(res[("acc_nodur", top)]["label"], res[("smp_nodur", top)]["label"]),
                 "acc_vs_acc_nodur": jaccard(res[("acc", top)]["label"], res[("acc_nodur", top)]["label"]),
                 "smp_vs_smp_nodur": jaccard(res[("smp", top)]["label"], res[("smp_nodur", top)]["label"])}
           for top in TOPS}
    floor_n = int((df.groupby("handle")["s_a"].first() <= A.SCALE_FLOOR + 1e-12).sum())

    summary = {"n_videos": len(df), "n_accounts": int(df["handle"].nunique()), "n_excluded_accounts": len(excluded),
               "positive_rate": {k: float(main[k].mean()) for k in LABELS},
               "positives": {k: int(main[k].sum()) for k in LABELS},
               "jaccard": {f"{t:.2f}": v for t, v in jac.items()},
               "rounding_straddle": strad, "accounts_both_classes": both,
               "s_a_at_floor_accounts": floor_n, "triggers": trig,
               "neighbour_span_days": {"median": float(span.median()), "max": float(span.max())}}

    L = ["# Bộ TikTok tự thu - mô tả nhãn R-acc, R-smp và điều kiện sửa nhãn (kế hoạch mục 5)", "",
         "Sinh tự động bởi `SVV_DATASET=tiktok_self python -m src.labeling.t2_labels --plan-locked` "
         "(kiểm sha256 của kế hoạch, `acc_label.py`, `folds.parquet` theo `PLAN.md` mục 7 trước khi chạy). "
         "Script chỉ đọc lượt xem, biến kiểm soát và cờ độ nhạy; **không đọc đặc trưng nội dung, nhãn Haiku hay bảng mô hình**. "
         f"Mọi nhãn là out-of-fold trên `{FOLD}` (labeler và ngưỡng fit trên 4 fold train, chấm fold còn lại). "
         "Không gọi tên tài khoản (quyết định A1). Kết quả: `data/labels_tiktok_self/labels.parquet`, `t2_summary.json`.", "",
         "Ký hiệu: TL = thời lượng; R-acc = vượt mức thường của chính tài khoản (nhãn chính); "
         "R-smp = vượt kỳ vọng theo followers như SMP, với log10(lượt xem). Tương quan, không nhân quả.", "",
         "## 1. Mẫu và tài khoản", ""]
    L += [f"- Mẫu phân tích: {vint(meta['n_sample'])} video / {vint(meta['n_accounts_sample'])} tài khoản; "
          f"có nhãn: {vint(len(df))} video / {vint(df['handle'].nunique())} tài khoản.",
          f"- Tài khoản bị loại vì < {A.MIN_REF} bài tham chiếu (`MIN_REF`): **{vint(len(excluded))}**"
          + ("." if not excluded else f" (n bài tham chiếu: {', '.join(vint(x) for x in meta['excl_nref'])})."),
          f"- Bài tham chiếu của các tài khoản có nhãn: {vint(len(ref))}.",
          f"- Số bài tham chiếu mỗi tài khoản: min {vint(n_ref_acc.min())}, P25 {vint(n_ref_acc.quantile(.25))}, "
          f"trung vị {vint(n_ref_acc.median())}, P75 {vint(n_ref_acc.quantile(.75))}, max {vint(n_ref_acc.max())}; "
          f"{vint((n_ref_acc < A.N_LOCAL + 1).sum())} tài khoản có ≤ {A.N_LOCAL} bài khác (m dùng mọi bài khác).",
          f"- Khoảng ngày của {A.N_LOCAL} bài lân cận dùng cho m_i (theo video): trung vị {vi(span.median(), 1)} ngày, "
          f"max {vi(span.max(), 1)} ngày. Theo tài khoản (trung vị của tài khoản): min {vi(acc_span.min(), 1)}, "
          f"trung vị {vi(acc_span.median(), 1)}, max {vi(acc_span.max(), 1)} ngày.",
          f"- s_a chạm sàn {vi(A.SCALE_FLOOR, 2)}: {vint(floor_n)} tài khoản.",
          "- Số tài khoản có cả hai lớp (ngưỡng 20%): " + "; ".join(f"{LABELS[k]} {vint(both[k])}" for k in LABELS) + ".", ""]

    L += ["## 2. Phân phối d, z_acc, z_smp", "",
          "d = (log10 lượt xem - m_i) / s_a (không phụ thuộc fold). z là phần dư chuẩn hoá out-of-fold.", ""]
    L += dist_table({"d": df["d"], "z_acc": z["acc"], "z_acc không TL": z["acc_nodur"],
                     "z_smp": z["smp"], "z_smp không TL": z["smp_nodur"]})
    L += ["Tỷ lệ nhãn dương chung (ngưỡng 20%): " + "; ".join(
        f"{LABELS[k]} {pct(main[k].mean())} ({vint(main[k].sum())}/{vint(len(main))})" for k in LABELS) + ".", ""]

    L += ["## 3. Tỷ lệ nhãn dương theo nhóm (ngưỡng 20%)", "",
          "Nếu nhãn không còn gắn với nhóm, mỗi dòng gần 20%. Chỉ mô tả, không kiểm định.", "",
          "**Theo tài khoản** (phân phối tỷ lệ dương của từng tài khoản)", ""]
    L += md_table(["Nhãn", "Min", "P10", "P25", "Trung vị", "P75", "P90", "Max", "TK 0 dương", "TK toàn dương"],
                  [[LABELS[k], *[pct(rate_acc[k].quantile(q)) for q in (0, .1, .25, .5, .75, .9, 1)],
                    vint((sum_acc[k] == 0).sum()), vint((sum_acc[k] == n_acc).sum())] for k in LABELS])
    L += group_table(df, main, df["tier"], "Tầng followers", [t for t in TIER_ORDER if t in set(df["tier"])])
    L += group_table(df, main, df["market"], "Thị trường")
    L += group_table(df, main, df["stratum"], "Tầng thời gian")
    age_q = pd.qcut(df["age_days"], 5)
    age_lbl = age_q.map(lambda iv: f"{vi(iv.left, 0)}-{vi(iv.right, 0)} ngày").astype(str)
    L += group_table(df, main, age_lbl, "Tuổi bài (ngũ phân vị)",
                     [age_lbl[age_q == c].iloc[0] for c in age_q.cat.categories])
    L += group_table(df, main, df["entry_route"], "Đường vào")
    rng = df.groupby(qa)["s_a"].agg(["min", "max"])
    qa_lbl = qa.map(lambda q: f"Q{int(q) + 1} (s_a {vi(rng.loc[q, 'min'])}-{vi(rng.loc[q, 'max'])})")
    L += group_table(df, main, qa_lbl, "Ngũ phân vị s_a (theo tài khoản)",
                     [f"Q{q + 1} (s_a {vi(rng.loc[q, 'min'])}-{vi(rng.loc[q, 'max'])})" for q in range(5)])

    L += ["## 4. Trùng khớp R-acc và R-smp (Jaccard)", ""]
    L += md_table(["Ngưỡng top", "R-acc vs R-smp", "R-acc vs R-smp (không TL)", "R-acc có/không TL", "R-smp có/không TL"],
                  [[pct(t, 0), *[vi(jac[t][c], 3) for c in ("acc_vs_smp", "acc_nodur_vs_smp_nodur",
                                                             "acc_vs_acc_nodur", "smp_vs_smp_nodur")]] for t in TOPS])

    L += ["## 5. Độ nhạy với ngưỡng 10/20/30%", "", "Số nhãn dương và tỷ lệ (out-of-fold, ngưỡng fit trên fold train).", ""]
    L += md_table(["Ngưỡng top", *LABELS.values()],
                  [[pct(t, 0), *[f"{vint(res[(k, t)]['label'].sum())} ({pct(res[(k, t)]['label'].mean())})" for k in LABELS]]
                   for t in TOPS])

    L += ["## 6. Làm tròn lượt xem cắt qua ngưỡng", "",
          "Video có khoảng làm tròn [v - u/2; v + u) của chính nó cắt qua ngưỡng nhãn (u: 0 dưới 10.000, 100 đến 1.000.000, "
          "100.000 từ 1.000.000; giữ nguyên m_i, s_a và labeler của fold). Ảnh hưởng của làm tròn lên m_i của video khác "
          "không tính ở đây (độ nhạy 12 lo phần đó).", ""]
    L += md_table(["Nhãn (20%)", "Video cắt qua ngưỡng", "Tỷ lệ trên mẫu"],
                  [[LABELS[k], vint(strad[k]), pct(strad[k] / len(df), 2)] for k in LABELS])

    t2r = trig["t2_rates"]
    L += ["## 7. Điều kiện sửa nhãn T1/T2 (kế hoạch mục 5.2, nhãn R-acc OOF bản chính)", ""]
    L += md_table(["Điều kiện", "Giá trị quan sát", "Ngưỡng kích hoạt", "Kích hoạt?"], [
        [f"T1: {trig['t1_top_accounts']} tài khoản nhiều nhãn dương nhất chiếm",
         pct(trig["t1_share"]), f"> {pct(A.TRIGGER_T1_SHARE, 0)}", "**CÓ**" if trig["t1"] else "không"],
        ["T2: tỷ lệ dương theo ngũ phân vị s_a",
         "; ".join(f"Q{int(q) + 1} {pct(r)}" for q, r in sorted(t2r.items())),
         f"ngoài {pct(A.TRIGGER_T2_RANGE[0], 0)}-{pct(A.TRIGGER_T2_RANGE[1], 0)}", "**CÓ**" if trig["t2"] else "không"]])
    fired = [n for n in ("t1", "t2") if trig[n]]
    if fired:
        L += [f"**Kết luận: {' và '.join(n.upper() for n in fired)} kích hoạt.** Theo mục 5.2, định nghĩa R-acc phải sửa "
              "bằng phụ lục có ngày (phương án duy nhất: `within_account_top`, độ nhạy 10c) **trước khi chạy H1**; định nghĩa "
              "cũ chuyển thành độ nhạy. Script này không đổi gì.", ""]
    else:
        L += ["**Kết luận: T1 và T2 đều không kích hoạt.** Giữ định nghĩa R-acc như kế hoạch; chuyển sang H1.", ""]
    return L, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-locked", action="store_true", help="verify the PLAN.md section 7 sha256 lock (required)")
    a = ap.parse_args()
    if not a.plan_locked:
        raise SystemExit("labels on real views run only under the frozen plan: pass --plan-locked")
    require_plan_lock()
    df, excluded, ref, meta = load_data()
    print(f"{len(df):,} videos / {df['handle'].nunique()} accounts; excluded (< {A.MIN_REF} ref): {len(excluded)}")
    res = all_labels(df)
    trig = A.label_triggers(df, res[("acc", A.TOP)]["label"])
    trig = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in trig.items()}
    trig["t2_rates"] = {int(q): float(r) for q, r in trig["t2_rates"].items()}
    out = df[["pid", "handle", "d", "m", "s_a", "n_ref", "log_views"]].copy()
    for k in LABELS:
        sfx = "" if k in ("acc", "smp") else "_nodur"
        base = "acc" if k.startswith("acc") else "smp"
        out[f"z_{base}{sfx}"] = res[(k, A.TOP)]["z"].astype(float)
        out[f"label_{base}{sfx}"] = res[(k, A.TOP)]["label"].astype(int)
    DS_LABELS.mkdir(parents=True, exist_ok=True)
    out.to_parquet(LABELS_FILE, index=False)
    L, summary = build(df, excluded, ref, meta, res, trig)
    SUMMARY_FILE.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"labels -> {LABELS_FILE}\nsummary -> {SUMMARY_FILE}\nreport -> {REPORT}")
    print("triggers:", trig)


if __name__ == "__main__":
    main()
