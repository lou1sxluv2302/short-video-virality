"""Frozen TikTok plan (reports/analysis_plan_tiktok_self.md) section 4.6: H2 with z_acc and H2-smp with z_smp.

Exactly PLAN.md 1.1: posts with >= 3 cuts; z = out-of-fold standardized gap (labeler fit on the other folds of
fold_s42); M = (Haiku v6 + feature rule) / 2; z ~ beat_cut_R * M + log_duration * M + cut_rate * M, OLS, SE
clustered by account; conclusion on the slope of beat_cut_R at M = 1 with an account-bootstrap CI (2,000, seed 42).
The κ >= 0.6 condition for M cannot be checked on this set (Long 2026-12-05: no blind labels); SMP's κ 0.75 is used.
The exploratory sensitivities listed in PLAN.md 1.1 are run as in src/model/h2_beat.py.

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.t3_h2 --plan-locked

Outputs in data/results_tiktok_self/: t3_h2_main.csv, t3_h2_sens.csv, t3_h2_coef.csv, t3_h2_sample.parquet,
t3_h2_boot.parquet. Report: reports/t3_h2.md.
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import json
import time

import numpy as np
import pandas as pd

from src.extract.common import ROOT, SEED, md_table
from src.model import t3_core as C
from src.model.h2_beat import fit as ols_fit, slope_at_m1

REPORT = ROOT / "reports" / "t3_h2.md"
F_MAIN, F_SENS, F_COEF = C.OUT / "t3_h2_main.csv", C.OUT / "t3_h2_sens.csv", C.OUT / "t3_h2_coef.csv"
F_SAMPLE, F_BOOT, F_META = C.OUT / "t3_h2_sample.parquet", C.OUT / "t3_h2_boot.parquet", C.OUT / "t3_h2_meta.json"
SMP_H2 = ROOT / "data" / "results" / "h2_main.csv"
ZNAME = {"r_acc": "z_acc", "r_smp": "z_smp"}


def sensitivities(s: pd.DataFrame, label: str) -> list[dict]:
    """PLAN.md 1.1 exploratory sensitivities, as h2_beat.main (CI from the cluster SE)."""
    F = C.H2_FORMULA
    main_f = F.format(y="z", x="beat_cut_R")
    out = []

    def add(name, df, formula, x="beat_cut_R", at_m1=True):
        if len(df) < 30:
            out.append({"label": label, "analysis": name, "n": len(df), "slope": np.nan, "lo": np.nan, "hi": np.nan,
                        "note": "mẫu quá nhỏ"})
            return
        r = ols_fit(df, formula, group="uid")
        est = slope_at_m1(r, x) if at_m1 else r.params[x]
        if at_m1:
            g = np.zeros(len(r.params)); g[list(r.params.index).index(x)] = 1
            if f"{x}:M" in r.params:
                g[list(r.params.index).index(f"{x}:M")] = 1
            se = float(np.sqrt(g @ r.cov_params().to_numpy() @ g))
        else:
            se = r.bse[x]
        out.append({"label": label, "analysis": name, "n": len(df), "n_accounts": int(df["uid"].nunique()), "slope": est,
                    "lo": est - 1.96 * se, "hi": est + 1.96 * se, "note": "tại M = 1" if at_m1 else "hồi quy riêng"})

    add("Chính (nhắc lại, CI theo SE cụm)", s, main_f)
    add("Nhóm con M = 1", s[s["M"] == 1], "z ~ beat_cut_R + log_duration + cut_rate", at_m1=False)
    add("M = R (chỉ quy tắc đặc trưng)", s.assign(M=s["R"]), main_f)
    add("M = H (chỉ Haiku v6)", s.assign(M=s["H"]), main_f)
    add("Chỉ video Haiku tin cậy 3 và nói có", s[(s["haiku_conf"] == 3) & (s["H"] == 1)],
        "z ~ beat_cut_R + log_duration + cut_rate", at_m1=False)
    add("Không thời lượng (z không TL, bỏ log_duration)", s, C.H2_FORMULA_NODUR.format(y="z_nodur", x="beat_cut_R"))
    for x in ["beat_cut_R_excess", "beat_cut_lag_ms", "onset_strength_at_cut", "av_xcorr_max", "av_xcorr_zero"]:
        d = s.dropna(subset=[x])
        add(f"Thay R bằng `{x}` (chuẩn hoá theo SD)", d.assign(**{x: d[x] / d[x].std()}), F.format(y="z", x=x), x=x)
    return out


H2_VARS = ["beat_cut_R", "M", "cut_rate", "log_duration"]
APPENDIX = "reports/analysis_plan_tiktok_self_appendix.md"


def missing_vars(dev: pd.DataFrame, label: str) -> dict:
    """Posts with >= 3 cuts dropped from the H2 sample: missing count per model variable (z from h2_sample)."""
    d = dev[dev[C.SRC[label].target].notna()]
    s = d[d["has_cuts"] == 1].merge(C.m_frame(), left_on="pid", right_index=True, how="left")
    return {v: int(s[v].isna().sum()) for v in H2_VARS if s[v].isna().any()}


def run() -> None:
    t0 = time.time()
    D = C.Data()
    dev = D.main_frame()
    mains, sens, coefs, samples, boots = [], [], [], [], []
    n_cuts, missing = {}, {}
    for label in ("r_acc", "r_smp"):
        print(f"[{label}] H2 ...", flush=True)
        s = C.h2_sample(dev, label)
        n_cuts[label] = int((dev["has_cuts"] == 1).sum())
        missing[label] = missing_vars(dev, label)
        for nodur in (False, True):
            r = C.h2_slope(s, nodur=nodur)
            res = r.pop("res")
            boots.append(pd.DataFrame({"slope": r.pop("draws"), "label": label, "nodur": nodur}))
            mains.append({"label": label, "nodur": nodur, **r, "b_R": res.params["beat_cut_R"],
                          "b_RxM": res.params["beat_cut_R:M"], "p_RxM": res.pvalues["beat_cut_R:M"]})
            if not nodur:
                ci = res.conf_int()
                coefs += [{"label": label, "term": k, "est": res.params[k], "se": res.bse[k], "lo": ci.loc[k, 0],
                           "hi": ci.loc[k, 1], "p": res.pvalues[k]} for k in res.params.index]
        sens += sensitivities(s, label)
        samples.append(s[["pid", "uid", "z", "z_nodur", "M", "H", "R", "haiku_conf", "beat_cut_R", "cut_rate",
                          "log_duration"]].assign(label=label))
    pd.DataFrame(mains).to_csv(F_MAIN, index=False)
    pd.DataFrame(sens).to_csv(F_SENS, index=False)
    pd.DataFrame(coefs).to_csv(F_COEF, index=False)
    pd.concat(samples, ignore_index=True).to_parquet(F_SAMPLE, index=False)
    pd.concat(boots, ignore_index=True).to_parquet(F_BOOT, index=False)
    F_META.write_text(json.dumps({"seconds": time.time() - t0, "n_has_cuts": n_cuts, "missing": missing}, indent=2), encoding="utf-8")


def _missing_text(meta: dict, label: str, n: int) -> str:
    miss = meta.get("missing", {}).get(label)
    n_drop = meta["n_has_cuts"][label] - n
    if not n_drop:
        return ""
    if miss is None:
        return f" ({C.vint(n_drop)} video bị bỏ vì thiếu biến mô hình)"
    what = ", ".join(f"`{v}` ({C.vint(k)})" for v, k in miss.items()) or "z"
    return f" ({C.vint(n_drop)} video bị bỏ vì thiếu: {what})"


def _explore_note(sens: pd.DataFrame) -> str:
    """B10: exploratory replacement / subgroup rows whose cluster-SE CI excludes 0, with the sign under the other label."""
    e = sens[~sens["analysis"].str.startswith("Chính")].copy()
    e["ex"] = (e["lo"] > 0) | (e["hi"] < 0)
    hits = e[e["ex"]]
    if hits.empty:
        return (f"Ở {C.vint(len(e))} dòng độ nhạy khám phá (cả hai nhãn), không CI nào (SE cụm) không chứa 0.")
    parts = []
    for r in hits.itertuples():
        other = e[(e["analysis"] == r.analysis) & (e["label"] != r.label)]
        opp = (not other.empty) and np.sign(other["slope"].iloc[0]) != np.sign(r.slope)
        parts.append(f"{r.analysis} với {ZNAME[r.label]} ({C.vi(r.slope, 3, True)} {C.fmt_ci(r.lo, r.hi)})"
                     + (f", ngược dấu ở {ZNAME[other['label'].iloc[0]]} ({C.vi(other['slope'].iloc[0], 3, True)})" if opp else ""))
    return (f"**Ghi chú khám phá:** {C.vint(len(hits))}/{C.vint(len(e))} CI khám phá (cả hai nhãn, SE cụm) không chứa 0: "
            + "; ".join(parts) + ". Không hiệu chỉnh đa kiểm định, không diễn giải (với ~"
            + C.vint(len(e)) + " CI ở mức 5%, kỳ vọng ~" + C.vi(0.05 * len(e), 0) + " CI không chứa 0 do ngẫu nhiên).")


def report() -> None:
    mains = pd.read_csv(F_MAIN)
    sens = pd.read_csv(F_SENS)
    coefs = pd.read_csv(F_COEF)
    sample = pd.read_parquet(F_SAMPLE)
    meta = json.loads(F_META.read_text(encoding="utf-8"))
    smp = pd.read_csv(SMP_H2).iloc[0]
    L = ["# Bộ TikTok tự thu - H2: cắt khớp beat và mức vượt chính tài khoản (phụ, lực thấp)", "",
         f"Sinh tự động bởi `{C.CMD.format(mod='t3_h2')}` từ `data/results_tiktok_self/t3_h2_*.csv` (kế hoạch khoá mục 4.6 "
         "= `PLAN.md` 1.1; sha256 kiểm trước khi chạy). **H2 và H2-smp đều là phân tích phụ** (mục 4.2); tuyên bố chính "
         "của bộ này là H1-acc (`reports/t3_h1.md`). Diễn giải theo hướng tương quan, không nhân quả. Không gọi tên tài khoản.", "",
         "Đặc tả: video có ≥ 3 cắt; z = phần dư kỳ vọng chuẩn hoá out-of-fold (labeler fit trên 4 fold train của "
         f"`{C.FOLD}`); M = (H + R) / 2 (H: Haiku v6 trên bộ mới; R: quy tắc đặc trưng); "
         f"`{C.H2_FORMULA.format(y='z', x='beat_cut_R')}`, OLS, SE cụm theo tài khoản; kết luận theo độ dốc của `beat_cut_R` "
         f"tại M = 1, CI95% bootstrap theo tài khoản ({C.vint(C.N_BOOT)} lần, seed {SEED}).", "",
         "**Điều kiện κ ≥ 0,6 của M không kiểm được trên bộ mới** (Long quyết 2026-12-05 không gán mù): dùng κ của SMP (0,75), "
         "chưa kiểm trên bộ mới - ghi trong hạn chế.", "",
         f"Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở `{APPENDIX}`.", ""]
    for label, title, role in [("r_acc", "H2 (z_acc)", "phụ, lực thấp"), ("r_smp", "H2-smp (z_smp)", "phụ")]:
        m = mains.query("label == @label and not nodur").iloc[0]
        nd = mains.query("label == @label and nodur").iloc[0]
        s = sample.query("label == @label")
        det = m.lo > 0 or m.hi < 0
        k = m.sd_x / m.sd_z
        L += [f"## {'1' if label == 'r_acc' else '2'}. {title} - {role}", "",
              f"- Mẫu: {C.vint(meta['n_has_cuts'][label])} video có ≥ 3 cắt; đủ dữ liệu: {C.vint(m.n)} video / "
              f"{C.vint(m.n_accounts)} tài khoản{_missing_text(meta, label, m.n)}. M trung bình {C.vi(s['M'].mean(), 2)}; M = 1: {C.vint((s['M'] == 1).sum())}; "
              f"M = 0: {C.vint((s['M'] == 0).sum())}; M ≥ 0,75: {C.vint((s['M'] >= 0.75).sum())}.",
              f"- `beat_cut_R`: trung vị {C.vi(s['beat_cut_R'].median())}, SD {C.vi(m.sd_x)}; z: SD {C.vi(m.sd_z)}.", "",
              f"**Độ dốc của `beat_cut_R` tại M = 1: {C.vi(m.slope, 3, True)}** z trên 1 đơn vị R (CI95% bootstrap theo "
              f"tài khoản {C.fmt_ci(m.lo, m.hi)}). 1 SD của R ↔ {C.vi(m.slope * k, 3, True)} SD của z "
              f"(CI {C.fmt_ci(m.lo * k, m.hi * k)}).", ""]
        if det:
            L += ["→ CI95% không chứa 0 → **phát hiện tương quan** (chiều "
                  + ("dương" if m.slope > 0 else "âm") + "), với lưu ý lực thấp và thước đo khớp beat yếu.", ""]
        else:
            L += ["→ CI95% chứa 0 → **không phát hiện tương quan** giữa cắt khớp beat và "
                  + ("mức vượt chính tài khoản" if label == "r_acc" else "mức vượt kỳ vọng theo followers")
                  + f" ở video dựng theo nhạc. Dữ liệu loại trừ được tương quan dương lớn hơn {C.vi(m.hi * k, 3, True)} SD "
                  "của z trên 1 SD của R (không nới định nghĩa để chạy lại).", ""]
        L += [f"Hệ số tương tác `beat_cut_R:M` = {C.vi(m.b_RxM, 3, True)} (p = {C.vi(m.p_RxM, 3)}); độ dốc ở M = 0: "
              f"{C.vi(m.b_R, 3, True)}.", "",
              f"Bản không thời lượng (`{nd.formula}`): độ dốc tại M = 1 = {C.vi(nd.slope, 3, True)} "
              f"(CI95% bootstrap {C.fmt_ci(nd.lo, nd.hi)}).", ""]
        if label == "r_acc":
            L += ["Bản bỏ followers (N-14): z_acc không dùng followers, nên H2 với z_acc chính là bản này "
                  "(SMP chưa làm được).", ""]
        c = coefs.query("label == @label")
        L += md_table(["Hệ số", "Ước lượng", "SE cụm", "CI95%", "p"],
                      [[f"`{r.term}`", C.vi(r.est, 4, True), C.vi(r.se, 4), C.fmt_ci(r.lo, r.hi, 4), C.vi(r.p, 3)]
                       for r in c.itertuples()])
        L += [f"**Độ nhạy theo `PLAN.md` 1.1 ({title}, khám phá, CI theo SE cụm, không thay kết luận)**", ""]
        L += md_table(["Phân tích", "n", "Độ dốc", "CI95% (SE cụm)", "Ghi chú"],
                      [[r.analysis, C.vint(r.n), "" if pd.isna(r.slope) else C.vi(r.slope, 3, True),
                        "" if pd.isna(r.lo) else C.fmt_ci(r.lo, r.hi), r.note]
                       for r in sens.query("label == @label").itertuples()])
        if label == "r_smp":
            L += [_explore_note(sens), ""]
    L += ["## 3. Mức tin cậy và hạn chế", "",
          "- Mức tin cậy: **Low** cho cả H2 và H2-smp (mục 4.6: 113 tài khoản, CI rộng; không đủ để xác nhận hay bác bỏ, "
          "chỉ báo cáo hướng và CI).",
          f"- Tham chiếu SMP (không so trực tiếp ở đây, xem `reports/t3_compare.md`): độ dốc {C.vi(smp.slope_m1, 3, True)}, "
          f"CI {C.fmt_ci(smp.ci_lo, smp.ci_hi)}.",
          "- Thước đo khớp beat chỉ phân biệt yếu (AUC ~0,7 so với tai người, `PLAN.md` A3) → tương quan thật có thể bị pha loãng.",
          "- M dựa trên Haiku v6 chưa kiểm bằng gán tay trên bộ mới (κ suy từ SMP).",
          "- Kết quả độ nhạy bắt buộc (mục 6) và quy tắc bền: `reports/t3_sensitivity.md`.", "",
          "## 4. Ghi chú thực thi", "",
          "- Bản không thời lượng dùng `z_nodur ~ beat_cut_R * M + cut_rate * M` như bản không thời lượng của SMP (`p3_h2.md`); "
          "CI bootstrap theo tài khoản.",
          f"- Thời gian chạy: {C.vi(meta['seconds'] / 60, 1)} phút.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    a = C.locked_args(__doc__.split("\n")[0], lambda ap: ap.add_argument("--report-only", action="store_true"))
    if not a.report_only:
        run()
    report()


if __name__ == "__main__":
    main()
