"""Practical reference ranges: auto-generated texts from result files only (no computation on data).

* write_step0_appendix(): fills the block between the step-0 markers of reports/practical_ranges_plan_appendix.md
  (appendix 1: MDE of B1 / B2 with pseudo outcomes, exact m of the two BH families).
* build(dryrun): reports/practical_ranges.md (real run) or data/results/dryrun_pr/practical_ranges_dryrun.md.
  Output labels per plan section 6 (D4) and the null stop rule of section 7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model import pr_common as C
from src.model.pr_common import md_table, pct, pp, pval, vi, vint

STEP0_BEGIN, STEP0_END = "<!-- step0:begin -->", "<!-- step0:end -->"
CAND_VI = {"thấp": "thấp (Q1)", "cao": "cao (Q5)", "giữa": "giữa (Q2-Q4)", "bằng 0": "bằng 0", "có": "có", "≥ 3": "≥ 3"}


def mde_txt(x) -> str:
    return "> 20 điểm %" if not np.isfinite(x) else vi(100 * x, 0) + " điểm %"


def truthy(x) -> bool:
    return bool(x) if not (isinstance(x, float) and np.isnan(x)) else False


# ------------------------------------------------------------------ step 0 (appendix 1)
def step0_lines() -> list[str]:
    d = C.SELF_RES
    b1, b2 = pd.read_csv(d / "pr_step0_b1.csv"), pd.read_csv(d / "pr_step0_b2.csv")
    meta = C.load_json(d / "pr_step0_meta.json")
    L = [f"Sinh tự động bởi `-m src.model.pr_self --step0` lúc **{meta['finished']}** (chạy {vi(meta['seconds'] / 60, 1)} phút), "
         "trước mọi phép tính dùng quan hệ đặc trưng - nhãn thật. Đầu ra giả: (z_acc, label_acc) hoán vị trong từng tài khoản, "
         f"cài hiệu ứng {vint(100 * C.MDE_GRID[0])}-{vint(100 * C.MDE_GRID[-1])} điểm % bằng cách đổi chỗ cặp (z, nhãn) trong tài khoản "
         f"(tỷ lệ dương chung giữ nguyên), {vint(C.MDE_SIMS)} lần mỗi mức, seed {C.SEED}. MDE = mức nhỏ nhất có lực ≥ {pct(C.POWER, 0)} "
         f"ở α {vi(C.ALPHA, 2)} chưa hiệu chỉnh. Lực rất thấp = MDE > {mde_txt(C.VERY_LOW_POWER)} hoặc không kiểm được "
         f"(< {C.MIN_INFO_ACC} tài khoản mang thông tin).", "",
         f"- **m họ BH chính = {meta['m_main']}**, **m họ phụ = {meta['m_secondary']}** "
         f"(`face_frame_ratio` có {meta['face_frame_bins']} khoảng khác 0 sau khi gộp ranh giới trùng).",
         f"- sha256: kế hoạch `{meta['plan_sha256'][:12]}…`, `pr_bins.json` `{meta['bins_sha256'][:12]}…`, "
         f"`labels.parquet` `{meta['labels_sha256'][:12]}…`.", ""]
    for fam, title in [("main", "B1 - họ chính"), ("secondary", "B1 - họ phụ")]:
        t = b1[b1["family"] == fam]
        ok = t[t["testable"]]
        L += [f"**{title}:** {vint(len(t))} ứng viên; kiểm được {vint(len(ok))}; MDE ≤ 5 điểm %: "
              f"{vint((ok['mde_b1'] <= C.D1).sum())}; 6-10: {vint(((ok['mde_b1'] > C.D1) & (ok['mde_b1'] <= C.VERY_LOW_POWER)).sum())}; "
              f"> 10 hoặc > 20: {vint((~(ok['mde_b1'] <= C.VERY_LOW_POWER)).sum())}; không kiểm được: {vint(len(t) - len(ok))}.", ""]
    rows = [[f"`{r.feature}`", CAND_VI.get(r.cand, r.cand), r.family, vint(r.n_videos), vint(r.n_rows_info), vint(r.accounts_info),
             mde_txt(r.mde_b1) if r.testable else "không kiểm được",
             pp(r.realized_at_mde, 1, False) if np.isfinite(r.realized_at_mde) else "-", "có" if r.very_low_power else ""]
            for r in b1.itertuples()]
    L += md_table(["Đặc trưng", "Ứng viên", "Họ", "Video có giá trị", "Video ở TK mang thông tin", "TK mang thông tin",
                   "MDE B1", "Hiệu ứng thực cài ở MDE", "Lực rất thấp"], rows)
    L += ["**B2 - từng đặc trưng** (hiệu ứng = chênh tỷ lệ `label_acc` giữa tam phân vị trên và dưới trong kênh):", ""]
    rows = [[f"`{r.feature}`", vint(r.n_rows_info), vint(r.accounts_info), vint(r.accounts_tertile),
             mde_txt(r.mde_b2) if r.testable else "không kiểm được",
             pp(r.realized_at_mde, 1, False) if np.isfinite(r.realized_at_mde) else "-", "có" if r.very_low_power else ""]
            for r in b2.itertuples()]
    L += md_table(["Đặc trưng", "Video ở TK mang thông tin", "TK mang thông tin", "TK có tam phân vị (≥ 6 video)", "MDE B2",
                   "Hiệu ứng thực cài ở MDE", "Lực rất thấp"], rows)
    return L


def write_step0_appendix() -> None:
    text = C.APPENDIX.read_text(encoding="utf-8")
    if STEP0_BEGIN not in text or STEP0_END not in text:
        raise SystemExit(f"{C.APPENDIX}: step-0 markers missing")
    head, rest = text.split(STEP0_BEGIN, 1)
    _, tail = rest.split(STEP0_END, 1)
    C.APPENDIX.write_text(head + STEP0_BEGIN + "\n" + "\n".join(step0_lines()) + "\n" + STEP0_END + tail, encoding="utf-8")
    print("appendix 1 (step 0) ->", C.APPENDIX)


# ------------------------------------------------------------------ output labels (plan 6, D4)
def output_labels(a: dict, b: dict) -> pd.DataFrame:
    a_ok, b_ok = a["meta"]["fwer"] <= C.FWER_STOP, b["meta"]["fwer"] <= C.FWER_STOP
    reg, b1 = a["regions"], b["b1"].set_index("id")
    chk_a = a["holdout"].set_index("id") if len(a["holdout"]) else pd.DataFrame()
    chk_b = b["checkb"].set_index("id") if len(b["checkb"]) else pd.DataFrame()
    rows = []
    for r in reg[reg["region_A"] & (reg["family"] == "main")].itertuples():
        x = b1.loc[r.id] if r.id in b1.index else None
        b1_ok = x is not None and x.get("null_pass_rate", 0) <= C.FWER_STOP   # per-region null rate (R27)
        b1_pass = x is not None and truthy(x["b1_pass"]) and b1_ok
        mde = x["mde_b1"] if x is not None else np.nan
        testable = x is not None and truthy(x["testable"])
        if not a_ok:
            lab = "Không dùng (null A > 10%)"
        elif b1_pass:
            lab = "Hướng dẫn trong kênh"
        elif testable and np.isfinite(mde) and mde <= C.D1:
            lab = "Đặc điểm kênh"
        else:
            lab = "Chưa đủ lực trong kênh"
        a_same = r.id in chk_a.index and chk_a.loc[r.id, "same_sign"] == 1
        b_pass = r.id in chk_b.index and truthy(chk_b.loc[r.id, "pass"])
        conf = "Medium" if lab == "Hướng dẫn trong kênh" and a_same and b_pass else "Low"
        rows.append({"source": "vùng A", "id": r.id, "label": lab, "confidence": conf})
    for r in b["b2"][b["b2"]["dev_B2"]].itertuples():
        rows.append({"source": "lệch B2", "id": r.feature,
                     "label": "Hướng dẫn trong kênh" if b_ok else "Không dùng (null B > 10%)", "confidence": "Low-Medium"})
    for r in b["b3"][b["b3"]["inter_B"]].itertuples():
        rows.append({"source": "tương tác B", "id": r.pair,
                     "label": "Hướng dẫn trong kênh" if b_ok else "Không dùng (null B > 10%)", "confidence": "Low-Medium"})
    return pd.DataFrame(rows, columns=["source", "id", "label", "confidence"])


# ------------------------------------------------------------------ report
def load_results(dryrun: bool) -> tuple[dict, dict]:
    ad, bd = C.out_dir("smp", dryrun), C.out_dir("tiktok_self", dryrun)
    rd = lambda d, n: pd.read_csv(d / n) if (d / n).exists() else pd.DataFrame()   # noqa: E731
    a = {"meta": C.load_json(ad / "pr_meta.json"), "regions": rd(ad, "pr_regions.csv"), "act": rd(ad, "pr_act.csv"),
         "sens": rd(ad, "pr_regions_sens.csv"), "inter": rd(ad, "pr_inter.csv"), "cells": rd(ad, "pr_inter_cells.csv"),
         "shap_pairs": rd(ad, "pr_shap_pairs.csv"), "null": rd(ad, "pr_null.csv"), "pos": rd(ad, "pr_poscontrol.csv"),
         "holdout": rd(ad, "pr_holdout.csv"), "form": rd(ad, "pr_form_regions.csv")}
    b = {"meta": C.load_json(bd / "pr_meta.json"), "b1": rd(bd, "pr_b1.csv"), "b2": rd(bd, "pr_b2.csv"),
         "b2t": rd(bd, "pr_b2_tertiles.csv"), "b3": rd(bd, "pr_b3.csv"), "null": rd(bd, "pr_null_b.csv"),
         "sens": rd(bd, "pr_sens_b.csv"), "checkb": rd(bd, "pr_checkb.csv"), "step0_b1": rd(C.SELF_RES, "pr_step0_b1.csv"),
         "step0_b2": rd(C.SELF_RES, "pr_step0_b2.csv")}
    # presentation-only inputs added after the real run (appendix 2): calibration, dry-run positive control, post-hoc.
    # Real-label files (h1 holdout AUC, post-hoc) never enter the dry-run report.
    b["cal"] = rd(bd, "pr_null_b2_calibration.csv")
    a["pos_dry"], a["h1_hold"], a["posthoc"], a["posthoc_meta"] = pd.DataFrame(), pd.DataFrame(), {}, {}
    if not dryrun:
        a["pos_dry"] = rd(C.out_dir("smp", True), "pr_poscontrol.csv")
        a["h1_hold"] = rd(C.SMP_RES, "p3_holdout_h1.csv")
        a["posthoc"] = {f: rd(C.SMP_RES, f"pr_posthoc_{f}.csv") for f in ("beat_cut_R_excess", "n_cuts", "beat_cut_R")}
        if (C.SMP_RES / "pr_posthoc_meta.json").exists():
            a["posthoc_meta"] = C.load_json(C.SMP_RES / "pr_posthoc_meta.json")
    return a, b


# ------------------------------------------------------------------ wording helpers (appendix 2, after the real run)
SIGNALS_A = {   # feature -> plain signal; the 8 main-family regions of the real run map onto 4 signals
    "brightness_mean": "tối/tương phản thấp", "contrast_mean": "tối/tương phản thấp", "saturation_mean": "bão hoà cao",
    "face_frame_ratio": "không có mặt người", "face_area_ratio": "không có mặt người", "beat_cut_R": "`beat_cut_R` thô thấp"}
SENS_VI = {"within_account_top": "đổi nhãn (within_account_top)", "no_pilot": "bỏ tài khoản pilot"}


def smp_duration_txt(reg: pd.DataFrame) -> str:
    """Between-channel SMP direction of video_duration (no-duration label), to set beside the within-channel B2 result."""
    ids = ("video_duration|thấp", "video_duration|cao")
    r = reg.set_index("id")
    if not all(i in r.index for i in ids):
        return ""
    lo, hi = r.loc[ids[0]], r.loc[ids[1]]
    return (f"Ở SMP giữa các kênh (nhãn không thời lượng), chiều ngược lại và chưa đạt: video ngắn (Q1) {pp(lo['diff'])} "
            f"(q {vi(lo['q'], 2)}), video dài (Q5) {pp(hi['diff'])} (q {vi(hi['q'], 2)}). ")


def sign_of(x: float) -> int:
    return int(np.sign(x)) if np.isfinite(x) else 0


def check_a_txt(h) -> str:
    """Check (a), holdout: descriptive only (plan 4.4) -> difference + same / opposite sign."""
    if h is None or not truthy(h["testable"]):
        return "không kiểm được"
    return f"{pp(h['diff'])}, " + (f"cùng chiều (p {pval(h['p'])})" if h["same_sign"] == 1 else "ngược chiều")


def check_b_txt(k, dev_diff: float) -> str:
    """Check (b), self-collected between channels: pass = same sign and CI excludes 0 (plan 4.4)."""
    if k is None or not truthy(k["testable"]):
        return "không kiểm được"
    if truthy(k["pass"]):
        d = "đạt"
    elif sign_of(k["diff"]) == sign_of(dev_diff):
        d = "cùng chiều chưa đạt"
    else:
        d = "ngược chiều"
    return f"{pp(k['diff'])}, {d}"


def form_same(form: pd.DataFrame, rid: str, dev_diff: float) -> tuple[int, int]:
    t = form[(form["id"] == rid) & (form["n_in"] > 0) & (form["n_out"] > 0)]
    return int((np.sign(t["rate_in"] - t["rate_out"]) == sign_of(dev_diff)).sum()), len(t)


def posthoc_lines(a: dict) -> list[str]:
    """Post-hoc descriptive check of raw beat_cut_R (src/explain/pr_posthoc.py; not pre-registered)."""
    ph, meta = a.get("posthoc", {}), a.get("posthoc_meta", {})
    if not meta or any(v.empty for v in ph.values()):
        return []
    ex, nc, raw = ph["beat_cut_R_excess"], ph["n_cuts"], ph["beat_cut_R"]
    top = nc.loc[nc["quintile"].idxmax()]
    rest = nc[nc["quintile"] != top["quintile"]]
    q1, q5 = raw.loc[raw["quintile"].idxmin()], raw.loc[raw["quintile"].idxmax()]
    rng = lambda s: f"{pct(s.min())}-{pct(s.max())}"   # noqa: E731
    L = ["**Hậu kiểm mô tả `beat_cut_R` (không ghi trước; thêm sau phản biện, phụ lục 2; `src/explain/pr_posthoc.py`).** "
         f"Trên {vint(meta['n_posts'])} bài SMP dev có ≥ 3 cắt ({vint(meta['n_users'])} user, tỷ lệ dương chung {pct(meta['base_rate'])}; "
         f"nhãn `h1_oof.parquet` bản có thời lượng; CI bootstrap user {vint(meta['n_boot'])} lần, seed {meta['seed']}):", "",
         f"- Theo 5 phân vị của `beat_cut_R_excess` (R trừ mức trung bình của bộ cắt ngẫu nhiên cùng số cắt): tỷ lệ dương {rng(ex['rate'])}, "
         "không có xu hướng, CI các phân vị chồng nhau.",
         f"- Theo phân vị `n_cuts`: phân vị cao nhất có tỷ lệ {pct(top['rate'])} "
         f"[{pct(top['ci_lo'])}; {pct(top['ci_hi'])}], các phân vị còn lại {rng(rest['rate'])}.",
         f"- R thô: phân vị thấp nhất có tỷ lệ {pct(q1['rate'])}, trung vị {vint(q1['median_n_cuts'])} cắt; phân vị cao nhất trung vị "
         f"{vint(q5['median_n_cuts'])} cắt. Spearman R thô - `n_cuts` {vi(meta['spearman_R_ncuts'], 2, True)}; "
         f"`beat_cut_R_excess` - `n_cuts` {vi(meta['spearman_Rexcess_ncuts'], 2, True)}.", "",
         "Đọc (mô tả, Low): tín hiệu của vùng \"R thô thấp\" đi theo số lần cắt; khi R đã hiệu chỉnh theo số cắt, mức khớp beat không đi kèm "
         "khác biệt tỷ lệ rõ. Số cắt lại gắn với thời lượng và kiểu dựng, nên \"nhiều cắt\" cũng không phải ngưỡng để chỉnh.", ""]
    rows = []
    for f, t in [("beat_cut_R_excess", ex), ("n_cuts", nc), ("beat_cut_R", raw)]:
        rows += [[f"`{f}`", f"Q{int(r.quintile)}", vint(r.n), pct(r.rate),
                  f"[{pct(r.ci_lo)}; {pct(r.ci_hi)}]", vint(r.median_n_cuts)] for r in t.itertuples()]
    L += md_table(["Biến", "Phân vị", "n", "Tỷ lệ dương", "CI95% (bootstrap user)", "Trung vị số cắt"], rows)
    return L


def region_row(r, bins) -> list:
    return [f"`{r.feature}`", CAND_VI.get(r.cand, r.cand), vint(r.n_in), pct(r.rate_in), pct(r.rate_out),
            pp(r.diff), f"[{pp(r.ci_lo)}; {pp(r.ci_hi)}]", pval(r.q), f"{int(r.folds_same)}/5", vi(r.ale_eff, 3, True)]


def build(dryrun: bool) -> str:
    a, b = load_results(dryrun)
    bins = C.load_json(C.BINS_FILE)
    am, bm = a["meta"], b["meta"]
    reg = a["regions"]
    L = ["# Vùng tham chiếu thực hành: hình ảnh, âm thanh, đồng bộ A-V và thời lượng", ""]
    if dryrun:
        L += ["> **CHẠY THỬ BẰNG NHÃN HOÁN VỊ** - mọi số dưới đây vô nghĩa về nội dung, chỉ để kiểm pipeline (kế hoạch mục 9 bước 4).", ""]
    L += [f"Sinh tự động bởi `src.model.pr_smp` / `src.model.pr_self` (`--report-only`) từ `data/results{'/dryrun_pr' if dryrun else ''}/pr_*` "
          f"và `data/results_tiktok_self{'/dryrun_pr' if dryrun else ''}/pr_*`. Kế hoạch `reports/practical_ranges_plan.md` "
          f"(sha256 `{am['plan_sha256'][:12]}…`, khoá 1 ngày 2026-12-05), cách đọc ở `reports/practical_ranges_plan_appendix.md`. "
          "**Khám phá**, chỉ là tương quan; không gọi là \"viral\". SMP: \"vượt kỳ vọng\" (so với followers, ngày đăng, thời lượng). "
          "Bộ tự thu: \"vượt mức thường của kênh\".", ""]

    # null and positive control
    fa, fb = am["fwer"], bm["fwer"]
    pos = a["pos"]
    lab = output_labels(a, b)
    b1_any = bool(b["b1"]["b1_pass"].map(truthy).any()) if len(b["b1"]) else False
    L += ["## Kiểm null và đối chứng dương", "",
          f"- **Null A** ({vint(len(a['null']))} hoán vị nhãn OOF trong từng fold theo khối user; ALE giữ cố định): "
          f"tỷ lệ lần có ≥ 1 vùng A (họ chính) hoặc tương tác A = **{pct(fa)}** (mục tiêu {pct(C.FWER_TARGET, 0)}, "
          f"dừng nếu > {pct(C.FWER_STOP, 0)}); bỏ tiêu chí ALE: {pct(am['fwer_noale'])}. "
          + ("→ giữ." if fa <= C.FWER_STOP else "→ **vượt ngưỡng dừng: mọi vùng A chỉ còn là mô tả.**"),
          f"- **Null B** ({vint(len(b['null']))} hoán vị chung `z_acc`/`label_acc` trong từng tài khoản): tỷ lệ lần có ≥ 1 lệch B2 "
          f"hoặc tương tác B = **{pct(fb)}** " + ("→ giữ." if fb <= C.FWER_STOP else "→ **vượt ngưỡng dừng: B2/B3 chỉ còn là mô tả.**")
          + (f" B1 (mỗi vùng A một phép kiểm) không có hiệu chỉnh bội: tỷ lệ đạt dưới null lớn nhất theo vùng "
             f"{pct(bm['b1_null_rate_max'])}; gộp cả B1: {pct(bm['fwer_with_b1'])}."
             + ("" if b1_any else " Không nhãn đầu ra nào phụ thuộc B1 (không vùng A nào đạt B1).")
             if np.isfinite(bm.get("b1_null_rate_max", np.nan)) else "")]
    cal = b.get("cal", pd.DataFrame())
    if len(cal):
        bad = cal[cal["null_p05_rate"] > 2 * C.ALPHA]
        ok = cal[cal["null_p05_rate"] <= 2 * C.ALPHA]["null_p05_rate"]
        L += [f"- **Hiệu chuẩn Wald B2** (tỷ lệ p < {vi(C.ALPHA, 2)} dưới null B, danh nghĩa {pct(C.ALPHA, 0)}): "
              + ("; ".join(f"`{r.feature}` **{pct(r.null_p05_rate, 0)}** → lệch hiệu chuẩn, đọc p/q của đặc trưng này thận trọng"
                           for r in bad.itertuples()) + "; " if len(bad) else "")
              + f"các đặc trưng còn lại {pct(ok.min(), 1)}-{pct(ok.max(), 1)}."]
    if len(pos):
        g = pos.groupby("feature").agg(det=("detected", "mean"), det_noale=("detected_noale", "mean"),
                                       before=("diff_before", "first"), after=("diff_after", "mean"))
        n_f = len(g)
        hit = g[g["det_noale"] == 1]
        dry = a.get("pos_dry", pd.DataFrame())
        L += [f"- **Đối chứng dương A:** cộng thêm {pp(C.D1, 0, False)} vào chênh thật của ứng viên \"cao\" ở {n_f} đặc trưng "
              f"({C.N_POS_REPS} lần mỗi đặc trưng). {vint((g['det'] == 1).sum())}/{n_f} đặc trưng được phát hiện đủ 4 tiêu chí, "
              f"{vint((g['det_noale'] == 1).sum())}/{n_f} nếu bỏ tiêu chí ALE. Các lần lặp gần như giống nhau, và ALE giữ cố định "
              "nên tiêu chí ALE không phản ứng với hiệu ứng cài."
              + (f" Phát hiện được khi chênh tổng đạt khoảng {pp(hit['after'].min(), 0, False)} và có các tín hiệu khác trong họ."
                 if len(hit) else "")
              + (f" Trên nền null (chạy thử), một hiệu ứng {pp(C.D1, 0, False)} đứng riêng chỉ được phát hiện khoảng "
                 f"{pct(dry['detected_noale'].mean(), 0)}." if len(dry) else "")
              + " Vì vậy lực ở mức D1 thấp: không đạt không có nghĩa là không có hiệu ứng.", ""]
        L += md_table(["Đặc trưng", "Chênh trước khi cài", "Chênh sau khi cài (TB)", "Phát hiện (4 tiêu chí)", "Phát hiện (bỏ ALE)"],
                      [[f"`{f}`", pp(r.before), pp(r.after), pct(r.det, 0), pct(r.det_noale, 0)] for f, r in g.iterrows()])

    # output labels
    L += ["## Hướng dẫn trong kênh", ""]
    guide = lab[lab["label"] == "Hướng dẫn trong kênh"]
    if guide.empty:
        L += ["**Chưa tìm được ngưỡng nào áp được trong một kênh; không nên tối ưu video theo các ngưỡng giữa kênh.** "
              "(Đúng như kết quả dự kiến ghi trước, Low.)", ""]
    else:
        L += md_table(["Nguồn", "Mục", "Mức tin cậy"], [[r.source, f"`{r.id}`", r.confidence + (" (README: Low, phụ lục 2)"
                                                         if r.id == "video_duration" else "")] for r in guide.itertuples()])
        if list(guide["id"]) == ["video_duration"] and list(guide["source"]) == ["lệch B2"]:
            r = b["b2"].set_index("feature").loc["video_duration"]
            s0 = b["step0_b2"].set_index("feature")
            sens = b["sens"]
            fails = [SENS_VI.get(x, x) for x in sens[sens["changed"] & (sens["id"] == "video_duration")]["sensitivity"]]
            n_rest = len(C.FEATURES) - len(guide)
            L += [f"Chỉ `video_duration` đạt \"lệch B2\" (bộ tự thu, nhãn không kiểm soát thời lượng): video dài hơn mức thường của chính kênh "
                  f"có tỷ lệ vượt mức thường cao hơn khoảng {pp(r['gap'], 0, False)} (tam phân vị trên so với dưới). Kết quả mong manh: "
                  f"q {vi(r['q'], 3)}, lực thấp (MDE {mde_txt(s0.loc['video_duration', 'mde_b2'])})"
                  + (", không giữ được khi " + " hay ".join(fails) if fails else "") + ". "
                  "Có thể phản ánh cách nền tảng phân phối video dài, hoặc video dài là loại nội dung khác trong kênh. "
                  + smp_duration_txt(reg)
                  + "Không nên đọc \"dài hơn = tốt hơn\" như một quy tắc. "
                  "Tin cậy theo quy tắc mục 6: Low-Medium; README ghi Low (phụ lục 2). "
                  f"Với {n_rest} đặc trưng hình ảnh, âm thanh, đồng bộ A-V và phụ: chưa tìm được ngưỡng nào áp được trong một kênh; "
                  "không nên tối ưu video theo các ngưỡng giữa kênh.", ""]

    # pipeline A
    act = a["act"].set_index("variant")
    L += ["## Bản đồ giữa các kênh (SMP dev, pipeline A)", "",
          f"Họ BH chính m = {am['m_main']} (22 đặc trưng chính), họ phụ m = {am['m_secondary']}. Vùng A = q < 0,05, "
          f"|chênh| ≥ {pp(C.D1, 0, False)}, ALE cùng chiều, cùng chiều ở ≥ 4/5 fold.", ""]
    for v, t in [("with_duration", "có thời lượng"), ("no_duration", "không thời lượng")]:
        r = act.loc[v]
        L += [f"- Mô hình hành động được ({t}): AUC {vi(r.auc_act, 3)} (baseline {vi(r.auc_base, 3)}, all {vi(r.auc_all, 3)}); "
              f"tỷ phần hành động được {vi(r.share, 2)} [{vi(r.share_lo, 2)}; {vi(r.share_hi, 2)}]."]
    L += ["- \"Hành động được\" nghĩa là đo được và có thể chỉnh, không có nghĩa là chỉnh thì kết quả đổi.", ""]
    ra = reg[reg["region_A"] & (reg["family"] == "main")]
    if len(ra) and set(ra["feature"]) <= set(SIGNALS_A):
        sig = list(dict.fromkeys(SIGNALS_A[f] for f in ra["feature"]))
        L += [f"**{vint(len(ra))} vùng A ứng với {vint(len(sig))} tín hiệu:** {', '.join(sig)}. Các cột kiểm phụ ghi chênh kèm chiều; "
              "(a) tập giữ lại chỉ mô tả cùng/ngược chiều (kế hoạch 4.4); (b) đạt = cùng chiều và CI không chứa 0. "
              "Cột \"cùng chiều theo form\" đếm số nhóm hình thức (trong 5) có chênh cùng dấu với SMP dev, chỉ mô tả.", ""]
    hdr = ["Đặc trưng", "Ứng viên", "n trong", "Tỷ lệ trong", "Tỷ lệ ngoài", "Chênh", "CI95% (bootstrap user)",
           "q", "Cùng chiều fold", "ALE (log-odds)"]
    if ra.empty:
        L += ["Không có vùng A nào trong họ chính.", ""]
    else:
        lmap = lab.set_index("id")
        hold = a["holdout"].set_index("id") if len(a["holdout"]) else pd.DataFrame()
        chk = b["checkb"].set_index("id") if len(b["checkb"]) else pd.DataFrame()
        b1 = b["b1"].set_index("id")
        rows, form_k = [], []
        for r in ra.itertuples():
            h = hold.loc[r.id] if r.id in hold.index else None
            k = chk.loc[r.id] if r.id in chk.index else None
            x = b1.loc[r.id] if r.id in b1.index else None
            fk, fn = form_same(a["form"], r.id, r.diff) if len(a["form"]) else (0, 0)
            form_k.append((fk, fn))
            rows.append(region_row(r, bins) + [
                check_a_txt(h), check_b_txt(k, r.diff), f"{fk}/{fn}",
                ("đạt" if truthy(x["b1_pass"]) else "không đạt") + f", MDE {mde_txt(x['mde_b1'])}" if x is not None and truthy(x["testable"]) else "không kiểm được",
                lmap.loc[r.id, "label"] if r.id in lmap.index else "-", lmap.loc[r.id, "confidence"] if r.id in lmap.index else "-"])
        L += md_table(hdr + ["(a) tập giữ lại", "(b) bộ tự thu giữa kênh", "Cùng chiều theo form", "B1 trong kênh", "Nhãn đầu ra",
                             "Tin cậy"], rows)
        # replication notes (descriptive): a feature "does not replicate on the holdout" when none of its regions keeps the
        # dev sign with |difference| >= D1 there
        notes = []
        for f, t in ra.groupby("feature", sort=False):
            hs = [hold.loc[i] for i in t["id"] if i in hold.index and truthy(hold.loc[i, "testable"])]
            if hs and not any(h["same_sign"] == 1 and abs(h["diff"]) >= C.D1 for h in hs):
                notes.append(f"`{f}`: không lặp lại ở tập giữ lại (" + "; ".join(
                    f"{CAND_VI.get(i.split('|')[1], i.split('|')[1])} {pp(hold.loc[i, 'diff'])}" for i in t["id"] if i in hold.index) + ").")
        for r in ra.itertuples():
            k = chk.loc[r.id] if r.id in chk.index else None
            if r.feature == "face_frame_ratio" and k is not None and truthy(k["testable"]) and sign_of(k["diff"]) != sign_of(r.diff):
                notes.append(f"`face_frame_ratio` = 0: lặp lại ở tập giữ lại nhưng ngược chiều ở bộ tự thu ({pp(k['diff'])}).")
        if notes:
            L += ["- " + n for n in notes] + [""]
        fk = [k for k, n in form_k]
        L += [f"Theo nhóm hình thức (chỉ mô tả): mỗi vùng cùng chiều trong {vint(min(fk))}-{vint(max(fk))}/5 nhóm. "
              "Không do khác biệt giữa 5 nhóm hình thức (cùng chiều trong hầu hết nhóm), nhưng vẫn có thể là dấu vết của thể loại, "
              "tài khoản hoặc thị trường; SMP không tách được. \"Không có mặt người\" có thể trùng một phần với video tối do bộ dò mặt "
              "khó bắt mặt trong cảnh tối (chưa kiểm).", ""]
        if "beat_cut_R" in set(ra["feature"]):
            L += ["**Về `beat_cut_R`:** `beat_cut_R` thô phụ thuộc số lần cắt (ít cắt làm R cao giả; docstring "
                  "`src/extract/av_sync_features.py` khuyên dùng `beat_cut_R_excess` khi so video khác số cắt). Vùng \"R thấp\" chủ yếu "
                  "là video nhiều cắt, không chứng minh cắt lệch nhạc tốt hơn; không mâu thuẫn và không thay kết luận H2.", ""]
            L += posthoc_lines(a)
    top = reg[reg["family"] == "main"].nsmallest(10, "p")
    L += ["Mười ứng viên họ chính có p nhỏ nhất (mọi ứng viên trong `pr_regions.csv`):", ""]
    L += md_table(hdr + ["Vùng A"], [region_row(r, bins) + ["có" if r.region_A else ""] for r in top.itertuples()])
    if len(a["sens"]):
        ch = a["sens"][a["sens"]["changed"]]
        L += [f"**Độ nhạy (4 đặc trưng gắn thời lượng với nhãn không thời lượng):** "
              + ("không vùng nào đổi kết luận." if ch.empty else "đổi kết luận: " + ", ".join(
                  f"`{r.id}` ({'thành vùng A' if r.region_A else 'mất vùng A'})" for r in ch.itertuples()) + "."), ""]
    if len(a["form"]):
        f = a["form"].groupby("form")["mde"].median()
        n = a["form"].groupby("form")[["n_in", "n_out"]].max().sum(1)
        L += ["**Theo dạng video (chỉ mô tả, không kiểm định):** MDE trung vị của các ứng viên theo nhóm hình thức: "
              + "; ".join(f"{k} {pp(f[k], 0, False)}" for k in C.FORMS5 if k in f) + ". Đường tỷ lệ theo khoảng: `pr_bin_rates.csv`.", ""]

    # interactions
    it = a["inter"]
    L += ["## Hình ảnh × âm thanh (8 cặp ghi trước)", "",
          "Chênh trong chênh Δ trên 4 ô góc của bảng tam phân vị SMP dev (nhãn có thời lượng); p: Wald hệ số tương tác logistic, "
          "SE cụm theo user; BH trên 8 cặp. Tương tác A = q < 0,05 và |Δ| ≥ 5 điểm %.", ""]
    L += md_table(["Cặp", "Δ", "CI95%", "Cận trên |Δ|", "q", "Ô góc nhỏ nhất", "Δ (không thời lượng)", "SHAP tương tác / chính",
                   "Biên độ ALE 2 chiều", "Tương tác A"],
                  [[f"`{r.pair}`", pp(r.delta), f"[{pp(r.delta_lo)}; {pp(r.delta_hi)}]", pp(r.abs_upper, 1, False), pval(r.q),
                    vint(r.min_corner), pp(r.delta_nodur), vi(r.shap_ratio, 3), vi(r.ale2d_range, 3), "có" if r.inter_A else ""]
                   for r in it.itertuples()])
    if len(it) and not it["inter_A"].any():
        top = it.loc[it["delta"].abs().idxmax()]
        b3i = b["b3"].set_index("pair")
        d3 = b3i.loc[top["pair"]] if top["pair"] in b3i.index else None
        L += [f"**Không cặp nào đạt.** Với từng cặp, CI 95% (chưa hiệu chỉnh bội) cho phép loại trừ chênh trong chênh ở các góc tam phân vị "
              f"lớn hơn khoảng {vint(100 * it['abs_upper'].min())}-{vint(100 * it['abs_upper'].max())} điểm %; không loại trừ được tương tác "
              "nhỏ hơn, tương tác ở vùng giữa, hay tương tác chỉ có ở một dạng video. Trong kênh chưa ước được lực nên không nêu cận.", "",
              f"Gợi ý khám phá yếu: `{top['pair']}` Δ {pp(top['delta'])} [{pp(top['delta_lo'])}; {pp(top['delta_hi'])}]"
              + (", không lặp lại trong kênh" if d3 is not None and not truthy(d3["inter_B"]) else "")
              + (", dùng R thô" if "beat_cut_R" in top["pair"] else "") + ".", ""]
    if len(a["shap_pairs"]):
        sp = a["shap_pairs"].head(8)
        L += ["Khám phá ngoài 8 cặp (không ghi trước, không kiểm định): cặp hình ảnh × âm thanh có SHAP tương tác lớn nhất: "
              + "; ".join(f"`{r.a} × {r.b}` {vi(r.shap_inter, 4)}" + (" (ghi trước)" if r.preregistered else "")
                          for r in sp.itertuples()) + ".", ""]
    b3 = b["b3"]
    L += ["**Trong kênh (B3):**", ""]
    L += md_table(["Cặp", "TK mang thông tin", "Hệ số tương tác (z)", "q", "Δ tỷ lệ (tam phân vị trong kênh)", "Tương tác B"],
                  [[f"`{r.pair}`", vint(r.accounts_info), vi(r.b_int, 3, True), pval(r.q), pp(r.delta), "có" if r.inter_B else ""]
                   for r in b3.itertuples()])

    # B2
    b2 = b["b2"]
    s0 = b["step0_b2"].set_index("feature") if len(b["step0_b2"]) else pd.DataFrame()
    L += ["## Lệch khỏi mức thường của kênh (B2, bộ tự thu)", "",
          "`z_acc ~ x_c + FE(tài khoản)`, x_c = x trừ trung bình kênh chia SD trong kênh gộp; p Wald cụm theo tài khoản; BH trên 28 đặc trưng. "
          "Chênh = tỷ lệ `label_acc` tam phân vị trên - dưới trong kênh (kênh ≥ 6 video). Lệch B2 = q < 0,05, |chênh| ≥ 5 điểm %, cùng dấu.", ""]
    L += md_table(["Đặc trưng", "Nhóm", "TK", "Hệ số (z / 1 SD)", "CI95% (bootstrap TK)", "q", "Chênh tam phân vị", "Bậc hai x_c²",
                   "MDE (bước 0)", "Lệch B2"],
                  [[f"`{r.feature}`", r.group, vint(r.accounts_info), vi(r.slope, 3, True), f"[{vi(r.lo, 3, True)}; {vi(r.hi, 3, True)}]",
                    pval(r.q), pp(r.gap), vi(r.quad_sq, 3, True),
                    mde_txt(s0.loc[r.feature, "mde_b2"]) if r.feature in s0.index and truthy(s0.loc[r.feature, "testable"]) else "không kiểm được",
                    "có" if r.dev_B2 else ""] for r in b2.itertuples()])
    sens = b["sens"]
    if len(sens):
        ch = sens[sens["changed"]]
        L += ["**Độ nhạy B (5.6):** " + ("không kết quả nào đổi kết luận." if ch.empty else
              "; ".join(f"{r.sensitivity}: `{r.id}` ({r.test}: {'đạt' if r.sens else 'không đạt'})" for r in ch.itertuples()) + "."),
              f"Bỏ tài khoản pilot còn {vint(bm['n_no_pilot'])} video / {vint(bm['accounts_no_pilot'])} tài khoản.", ""]

    # secondary family
    rs = reg[reg["family"] == "secondary"]
    L += ["## Mục phụ (D2): lời nói, chữ trên màn hình, caption", "",
          f"Họ BH riêng m = {am['m_secondary']}; cùng bốn tiêu chí. `caption_*` có thể đã bị sửa sau khi đăng.", ""]
    L += md_table(hdr + ["Vùng (họ phụ)"], [region_row(r, bins) + ["có" if r.region_A else ""] for r in rs.nsmallest(8, "p").itertuples()])

    # limitations
    hh = a.get("h1_hold", pd.DataFrame())
    auc_all = hh[(hh["variant"] == "with_duration") & (hh["config"] == "all")]["auc"] if len(hh) else pd.Series(dtype=float)
    m_tests = am["m_main"] + am["m_secondary"] + len(it) + len(b2) + len(b3)
    L += ["## Hạn chế", "",
          "- Chỉ là tương quan; tín hiệu tổng khiêm tốn"
          + (f" (AUC tập giữ lại {vi(float(auc_all.iloc[0]), 2)})" if len(auc_all) else "")
          + "; SMP ~1 bài/user nên không tách được video khỏi tài khoản.",
          f"- Khoảng {vint(m_tests)} phép kiểm chia trong 5 họ BH riêng (A chính, A phụ, tương tác A, B2, B3); "
          "không hiệu chỉnh chung giữa các họ, B1 và kiểm phụ không hiệu chỉnh bội.",
          "- Nhiều kênh của bộ tự thu được tìm qua hashtag kiểu transition/montage nên quần thể kênh khác SMP (ví dụ phân bố có mặt người khác).",
          "- Bộ dò cắt còn sai số đếm (`reports/p1_cut_validation.md`) và thước đo khớp beat chỉ phân biệt yếu so với nhãn tai người "
          "(`reports/p3_beat_validation.md`); sai số đo làm pha loãng các chênh A-V.",
          "- Ranh giới khoảng tính từ SMP là dẫn xuất của dữ liệu SMP: không công bố ngưỡng số; báo cáo này và README chỉ ghi tên phân vị (Q1, Q2-Q4, Q5, bằng 0). Ranh giới nằm trong `data/results/pr_bins.json` (không commit).",
          "- Lực trong kênh thấp (bước 0, phụ lục 1); không đạt B1 không có nghĩa là không có hiệu ứng trong kênh.",
          "- Followers không rõ ghi lúc nào; `caption_chars`, `caption_generic_tags` có thể đã sửa sau khi đăng.",
          "- `form`: SMP dùng Haiku v3, bộ tự thu Haiku v6 (κ trục hình thức v6 chưa kiểm bằng gán tay).",
          "- Phân phối đặc trưng lệch giữa hai bộ (ví dụ `rms_db_mean`, `face_frame_ratio`, thời lượng tới 600 s so với 180 s); "
          "ranh giới SMP áp lên bộ tự thu có thể rơi vào vùng thưa.",
          "- Tiêu chí ALE không được hiệu chuẩn bởi null (ALE giữ cố định), chỉ làm điều kiện chặt thêm.", "",
          "## Chạy", "",
          f"- Pipeline A: {vi(am['seconds'] / 60, 1)} phút (null {vi(am['null_seconds'] / 60, 1)}); pipeline B: {vi(bm['seconds'] / 60, 1)} phút. "
          f"Nhãn OOF lệch so với `h1_oof.parquet`: {am['label_check_mismatches']}.", ""]
    return "\n".join(L)
