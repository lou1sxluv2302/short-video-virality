"""Frozen TikTok plan (reports/analysis_plan_tiktok_self.md) section 6: mandatory sensitivity analyses.

H1-acc (pooled and per-account-mean ΔAUC, all vs baseline only, fold_s42) and H2 (slope at M = 1) per sensitivity;
H1-smp only for sensitivities 1 and 12. Label recompute rules (A3):
  * subsets (2-9, 13): d kept (full reference set); labeler + 20 % threshold refit in each fold on the subset;
  * 10a, 10b, 10d, 12: d recomputed (acc_label.account_deviation variant), then as the main analysis; 10d drops NaN d;
  * 1: label and baseline without duration, d kept;
  * 10c: top 20 % within each account (acc_label.within_account_top); not run for H2 (B5).
Robustness rule (N-3, B4): a sensitivity is not robust when the point estimate (pooled ΔAUC for H1-acc, slope at
M = 1 for H2) changes sign or, if the main estimate is > 0, falls by more than 50 %. >= 3 non-robust among 1-5,
7-10d, 12 -> confidence of the conclusion lowered by one level. 6 and 13 are descriptive only.
Rounding (12): 20 draws from one RNG seeded 42 (draw i uses the i-th jitter of all listing views).

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.t3_sensitivity --plan-locked

Resumable: one JSON per sensitivity (and per rounding draw) in data/results_tiktok_self/sens/; --force refits.
Outputs: data/results_tiktok_self/t3_sensitivity.csv; report reports/t3_sensitivity.md.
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

REPORT = ROOT / "reports" / "t3_sensitivity.md"
SENS_DIR = C.OUT / "sens"
F_ALL = C.OUT / "t3_sensitivity.csv"
N_ROUND = 20
SIGNAL_NEAR_ZERO = 0.01   # report wording only: main estimate below the plan's practical threshold (0.01)
# id -> (description, planned "videos / accounts", kind, arg, counted in the robustness rule)
SENS = {
    "1": ("Bỏ thời lượng (nhãn và biến kiểm soát)", "2.812 / 117", "nodur", None, True),
    "2": ("Chỉ tầng s1", "1.318 / 109", "subset", lambda d: d["stratum"] == "s1", True),
    "3": ("Bỏ tài khoản pilot", "2.519 / 105", "subset", lambda d: d["entry_route"] != "pilot", True),
    "4": ("Bỏ tài khoản quen (`known`)", "2.604 / 108", "subset", lambda d: d["entry_route"] != "known", True),
    "5": ("Bỏ tài khoản tìm qua hashtag dựng", "1.484 / 62", "subset", lambda d: d["entry_route"] != "hashtag_edit", True),
    "6": ("Chỉ tài khoản A:users (chỉ mô tả)", "391 / 17", "subset", lambda d: d["entry_route"] == "a_users", False),
    "7": ("Bỏ video mồi (#transition… / #montage…)", "2.758 / 117", "subset", lambda d: ~d["is_seed_tag"].astype(bool), True),
    "8": ("Bỏ tài khoản đăng lại/tổng hợp hoặc < 1.000 followers", "2.600 / 109", "subset",
          lambda d: ~d["flag_reupload"].astype(bool), True),
    "9": ("Chỉ video ≤ 90 s", "2.697 / 116", "subset", lambda d: ~d["over_90s"].astype(bool), True),
    "10a": ("R-acc với trung vị cả cửa sổ thay cho cục bộ", "2.812 / 117", "deviation", {"centre": "window"}, True),
    "10b": ("R-acc không chia s_a", "2.812 / 117", "deviation", {"scale": False}, True),
    "10c": ("Ngưỡng top 20% trong từng tài khoản (không áp dụng cho H2)", "2.811 / 116", "within", None, True),
    "10d": ("Bài lân cận = bài tham chiếu trong ±45 ngày", "2.803 / 117", "deviation", {"centre": "days45"}, True),
    "13_en": ("Thị trường en (chỉ mô tả)", "1.196 video", "subset", lambda d: d["market"] == "en", False),
    "13_vn": ("Thị trường vn (chỉ mô tả)", "791 video", "subset", lambda d: d["market"] == "vn", False),
    "13_unk": ("Thị trường unk (chỉ mô tả)", "825 video", "subset", lambda d: d["market"] == "unk", False),
}
KEEP = ("n_videos", "n_accounts", "n_pos", "n_accounts_both", "d_pooled", "d_pooled_lo", "d_pooled_hi",
        "d_per_account", "d_per_account_lo", "d_per_account_hi")


def h1_part(dev, label, variant="with_duration", within=False, groups=None) -> dict:
    pred = C.fold_fit(dev, label, variant, C.main_cfg(groups), groups, within=within)
    m, _ = C.h1_metrics(pred, light=True)
    return {**{k: m[k] for k in KEEP}, **C.h1_verdict(m)}


def h2_part(dev, nodur=False) -> dict:
    s = C.h2_sample(dev, "r_acc")
    r = C.h2_slope(s, nodur=nodur)
    return {"h2_n": r["n"], "h2_accounts": r["n_accounts"], "h2_slope": r["slope"], "h2_lo": r["lo"], "h2_hi": r["hi"],
            "h2_sd_x": r["sd_x"], "h2_sd_z": r["sd_z"]}


def run_one(D, main, sid) -> dict:
    desc, planned, kind, arg, counted = SENS[sid]
    groups = D.groups
    out = {"id": sid, "desc": desc, "planned": planned, "counted": counted}
    if kind == "nodur":
        out |= h1_part(main, "r_acc", "no_duration", groups=groups) | h2_part(main, nodur=True)
        smp = h1_part(main, "r_smp", "no_duration", groups=groups)
        out |= {f"smp_{k}": v for k, v in smp.items()}
    elif kind == "subset":
        dev = main[arg(main)].reset_index(drop=True)
        out |= h1_part(dev, "r_acc", groups=groups) | h2_part(dev)
    elif kind == "deviation":
        dev = D.frame(D.deviation(**arg))
        out["n_nan_d"] = int(dev["d"].isna().sum())
        out |= h1_part(dev, "r_acc", groups=groups) | h2_part(dev)
    elif kind == "within":
        out |= h1_part(main, "r_acc", within=True, groups=groups)
    return out


def run_rounding(D, force: bool) -> int:
    """Returns the number of draws read from existing files."""
    rng = np.random.default_rng(SEED)
    reused = 0
    v = D.views.astype(float).to_numpy()
    for i in range(N_ROUND):
        f = SENS_DIR / f"12_{i:02d}.json"
        if f.exists() and not force:
            C.A.jitter_views(v, rng)   # advance the RNG exactly as account_deviation would
            reused += 1
            continue
        print(f"[12] rounding draw {i + 1}/{N_ROUND} ...", flush=True)
        dev = D.frame(D.deviation(rng=rng))
        out = {"id": "12", "draw": i} | h1_part(dev, "r_acc", groups=D.groups) | h2_part(dev)
        out |= {f"smp_{k}": x for k, x in h1_part(dev, "r_smp", groups=D.groups).items()}
        f.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return reused


def run(force: bool) -> None:
    t0 = time.time()
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    D = C.Data()
    main = D.main_frame()
    n_reused = 0
    for sid in SENS:
        f = SENS_DIR / f"{sid}.json"
        if f.exists() and not force:
            n_reused += 1
            continue
        print(f"[{sid}] {SENS[sid][0]} ...", flush=True)
        f.write_text(json.dumps(run_one(D, main, sid), indent=2, default=float), encoding="utf-8")
    n_reused += run_rounding(D, force)
    rows = [json.loads((SENS_DIR / f"{sid}.json").read_text(encoding="utf-8")) for sid in SENS]
    rows += [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SENS_DIR.glob("12_*.json"))]
    pd.DataFrame(rows).to_csv(F_ALL, index=False)
    (C.OUT / "t3_sensitivity_meta.json").write_text(json.dumps({"seconds_last_run": time.time() - t0, "n_reused": n_reused}), encoding="utf-8")


# ------------------------------------------------------------------ report
def not_robust(est: float, main: float) -> bool:
    """Rule N-3 / B4 on point estimates."""
    if np.isnan(est):
        return False
    if np.sign(est) != np.sign(main):
        return True
    return bool(main > 0 and est < 0.5 * main)


BASE_CONF_H1, BASE_CONF_H2 = "Medium", "Low"   # starting levels set by the analyst at run time (not pre-registered)
APPENDIX = "reports/analysis_plan_tiktok_self_appendix.md"


def robustness() -> dict:
    """Rule N-3 / B4 applied to the result files; shared by this report and reports/t3_h1.md."""
    t = pd.read_csv(F_ALL, dtype={"id": str})
    h1 = pd.read_csv(C.OUT / "t3_h1_metrics.csv").set_index(["label", "variant"])
    h2m = pd.read_csv(C.OUT / "t3_h2_main.csv").query("label == 'r_acc' and not nodur").iloc[0]
    a = h1.loc[("r_acc", "with_duration")]
    main_auc, main_slope = float(a["d_pooled"]), float(h2m["slope"])
    single = t[t["draw"].isna()].set_index("id")
    rnd = t[t["draw"].notna()]
    nr_h1 = [s for s in SENS if SENS[s][4] and not_robust(single.loc[s, "d_pooled"], main_auc)]
    nr_h2 = [s for s in SENS if SENS[s][4] and s != "10c" and not pd.isna(single.loc[s, "h2_slope"])
             and not_robust(single.loc[s, "h2_slope"], main_slope)]
    med_auc, med_slope = float(rnd["d_pooled"].median()), float(rnd["h2_slope"].median())
    nr_h1 += ["12"] if not_robust(med_auc, main_auc) else []
    nr_h2 += ["12"] if not_robust(med_slope, main_slope) else []
    lv = ["High", "Medium", "Low"]
    conf_h1 = lv[min(lv.index(BASE_CONF_H1) + 1, 2)] if len(nr_h1) >= 3 else BASE_CONF_H1
    conf_h2 = lv[min(lv.index(BASE_CONF_H2) + 1, 2)] if len(nr_h2) >= 3 else BASE_CONF_H2
    same = (single["c3"].astype(bool) == bool(a["c3"])) & (single["c4"].astype(bool) == bool(a["c4"]))
    same_rnd = (rnd["c3"].astype(bool) == bool(a["c3"])) & (rnd["c4"].astype(bool) == bool(a["c4"]))
    return {"t": t, "single": single, "rnd": rnd, "a": a, "h2m": h2m, "h1": h1, "main_auc": main_auc,
            "main_slope": main_slope, "med_auc": med_auc, "med_slope": med_slope, "nr_h1": nr_h1, "nr_h2": nr_h2,
            "conf_h1": conf_h1, "conf_h2": conf_h2, "n_h1_rule": sum(bool(SENS[s][4]) for s in SENS) + 1,
            "n_same_single": int(same.sum()), "n_single": len(single), "n_same_rnd": int(same_rnd.sum()),
            "n_rnd": len(rnd)}


def conf_h1_text(R: dict) -> str:
    """A2 wording of the H1-acc confidence (same sentence in t3_h1.md and t3_sensitivity.md)."""
    return (f"Mức tin cậy của kết luận H1-acc: **{R['conf_h1']}**. Kế hoạch chỉ ghi trước **quy tắc hạ bậc** (N-3, B4: "
            f"≥ 3 độ nhạy không bền → hạ một bậc); mức khởi điểm {BASE_CONF_H1} do người phân tích đặt lúc chạy, không ghi "
            f"trước. Việc hạ bậc ({len(R['nr_h1'])}/{R['n_h1_rule']} độ nhạy không bền) mang tính cơ học: ước lượng chính "
            f"chỉ {C.vi(R['main_auc'], 4, True)} nên điều kiện \"giảm > 50%\" bị kích hoạt bởi dao động nhỏ; kết luận nhị "
            f"phân (tiêu chí (3) và (4)) giữ nguyên ở {R['n_same_single']}/{R['n_single']} độ nhạy đơn và "
            f"{R['n_same_rnd']}/{R['n_rnd']} lần rút làm tròn.")


def report() -> None:
    R = robustness()
    t, single, rnd, a, h2m, h1 = R["t"], R["single"], R["rnd"], R["a"], R["h2m"], R["h1"]
    smp_main = h1.loc[("r_smp", "with_duration")]
    main_auc, main_slope = R["main_auc"], R["main_slope"]
    meta = json.loads((C.OUT / "t3_sensitivity_meta.json").read_text(encoding="utf-8"))

    def yes(x):
        return "đạt" if bool(x) else "không"

    rows = []
    for sid in SENS:
        r = single.loc[sid]
        counted = bool(r["counted"])
        rb1 = not_robust(r["d_pooled"], main_auc)
        has_h2 = not pd.isna(r.get("h2_slope", np.nan))
        rb2 = not_robust(r["h2_slope"], main_slope) if has_h2 else False
        tag = "" if counted else " (mô tả)"
        rows.append([sid + tag, SENS[sid][0], SENS[sid][1], f"{C.vint(r['n_videos'])} / {C.vint(r['n_accounts'])}",
                     f"{C.vi(r['d_pooled'], 4, True)} {C.fmt_ci(r['d_pooled_lo'], r['d_pooled_hi'], 4)}",
                     f"{C.vi(r['d_per_account'], 4, True)} {C.fmt_ci(r['d_per_account_lo'], r['d_per_account_hi'], 4)}",
                     f"{yes(r['c3'])} / {yes(r['c4'])}", ("**không bền**" if rb1 else "bền") if counted else "-",
                     (f"{C.vi(r['h2_slope'], 3, True)} {C.fmt_ci(r['h2_lo'], r['h2_hi'])} (n {C.vint(r['h2_n'])})"
                      if has_h2 else "không áp dụng"),
                     (("**không bền**" if rb2 else "bền") if counted and has_h2 else "-")])
    # rounding: point estimate of the sensitivity = median of the 20 draws (execution note)
    med_auc, med_slope = R["med_auc"], R["med_slope"]
    rb1, rb2 = not_robust(med_auc, main_auc), not_robust(med_slope, main_slope)
    nr_h1, nr_h2 = R["nr_h1"], R["nr_h2"]
    n_draw_nr1 = int(sum(not_robust(x, main_auc) for x in rnd["d_pooled"]))
    n_draw_nr2 = int(sum(not_robust(x, main_slope) for x in rnd["h2_slope"]))
    same_c3 = int((rnd["c3"].astype(bool) == bool(a["c3"])).sum())
    same_c4 = int((rnd["c4"].astype(bool) == bool(a["c4"])).sum())
    h2_det_main = h2m["lo"] > 0 or h2m["hi"] < 0
    same_h2 = int((((rnd["h2_lo"] > 0) | (rnd["h2_hi"] < 0)) == h2_det_main).sum())
    rows.append(["12", f"Làm tròn lượt xem ({N_ROUND} lần rút, seed {SEED}); điểm = trung vị", "2.812 / 117",
                 f"{C.vint(rnd['n_videos'].iloc[0])} / {C.vint(rnd['n_accounts'].iloc[0])}",
                 f"{C.vi(med_auc, 4, True)} (khoảng {C.vi(rnd['d_pooled'].min(), 4, True)} đến {C.vi(rnd['d_pooled'].max(), 4, True)})",
                 f"{C.vi(rnd['d_per_account'].median(), 4, True)} (khoảng {C.vi(rnd['d_per_account'].min(), 4, True)} đến "
                 f"{C.vi(rnd['d_per_account'].max(), 4, True)})",
                 f"giữ nguyên (3) {same_c3}/{N_ROUND}, (4) {same_c4}/{N_ROUND}", "**không bền**" if rb1 else "bền",
                 f"{C.vi(med_slope, 3, True)} (khoảng {C.vi(rnd['h2_slope'].min(), 3, True)} đến {C.vi(rnd['h2_slope'].max(), 3, True)}); "
                 f"kết luận giữ nguyên {same_h2}/{N_ROUND}", "**không bền**" if rb2 else "bền"])

    base_h1, base_h2 = BASE_CONF_H1, BASE_CONF_H2
    conf_h1, conf_h2 = R["conf_h1"], R["conf_h2"]
    n_h1_rule = R["n_h1_rule"]
    n_h2_rule = n_h1_rule - 1
    L = ["# Bộ TikTok tự thu - phân tích độ nhạy bắt buộc (kế hoạch mục 6)", "",
         f"Sinh tự động bởi `{C.CMD.format(mod='t3_sensitivity')}` từ `data/results_tiktok_self/t3_sensitivity.csv` "
         "(kế hoạch khoá; sha256 kiểm trước khi chạy). Mọi dòng ở đây là **phụ** (độ nhạy của H1-acc và H2); dòng 6 và 13 "
         "**chỉ mô tả**. Kết luận chính chỉ dựa trên bản chính (`reports/t3_h1.md`, `reports/t3_h2.md`). Tương quan, không nhân quả. "
         f"Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở `{APPENDIX}`.", "",
         "Cách tính: H1-acc chỉ `all` và `baseline`, `fold_s42`; CI bootstrap theo tài khoản (2.000 lần, seed 42). Theo tập con "
         "(2-9, 13): d giữ nguyên (tập tham chiếu đầy đủ), labeler và ngưỡng 20% fit lại trong từng fold trên tập con. 10a, 10b, 10d, 12: "
         "tính lại d theo biến thể; 10d bỏ video có d = NaN. 1: nhãn và baseline bỏ thời lượng (H2: `z_nodur ~ beat_cut_R * M + "
         "cut_rate * M`). 10c chỉ đổi ngưỡng nhị phân nên không chạy cho H2 và không tính vào quy tắc bền của H2.", "",
         f"Bản chính: H1-acc ΔAUC gộp {C.vi(main_auc, 4, True)} {C.fmt_ci(a['d_pooled_lo'], a['d_pooled_hi'], 4)}; "
         f"H2 độ dốc tại M = 1 {C.vi(main_slope, 3, True)} {C.fmt_ci(h2m['lo'], h2m['hi'])}.", "",
         "## 1. Bảng độ nhạy", ""]
    L += md_table(["#", "Độ nhạy", "Kế hoạch (video / TK)", "Thực tế (video / TK)", "H1-acc ΔAUC gộp [CI95%]",
                   "ΔAUC TB theo TK [CI95%]", "(3) / (4)", "Bền (H1)", "H2 độ dốc M = 1 [CI95%]", "Bền (H2)"], rows)
    L += ["## 2. Quy tắc bền (N-3, B4)", "",
          "Không bền = ước lượng điểm đổi dấu, hoặc giảm > 50% khi ước lượng chính > 0 (ước lượng chính ≤ 0 thì chỉ xét đổi dấu). "
          "CI rộng ra do ít tài khoản không tính. Đếm trên 1-5, 7-10d, 12.", "",
          f"- **H1-acc:** {len(nr_h1)}/{n_h1_rule} độ nhạy không bền"
          + (f" ({', '.join(nr_h1)})" if nr_h1 else "") + " → "
          + (f"hạ một bậc từ {base_h1}. " if conf_h1 != base_h1 else "giữ nguyên. ") + conf_h1_text(R),
          f"- **H2:** {len(nr_h2)}/{n_h2_rule} độ nhạy không bền (không tính 10c)"
          + (f" ({', '.join(nr_h2)})" if nr_h2 else "") + f" → mức tin cậy của H2: **{conf_h2}**"
          + (" (đã ở mức thấp nhất)." if len(nr_h2) >= 3 and base_h2 == "Low" else "."), "",
          f"Làm tròn (12): {n_draw_nr1}/{N_ROUND} lần rút không bền theo ΔAUC gộp, {n_draw_nr2}/{N_ROUND} theo độ dốc H2.", "",
          f"Kết luận nhị phân qua các độ nhạy (đối chiếu, không thay quy tắc bền): tiêu chí (3) của H1-acc đạt ở "
          f"{int(single['c3'].astype(bool).sum())}/{len(single)} dòng độ nhạy đơn và {int(rnd['c3'].astype(bool).sum())}/{N_ROUND} "
          f"lần rút làm tròn; CI độ dốc H2 không chứa 0 ở "
          f"{int(((single['h2_lo'] > 0) | (single['h2_hi'] < 0)).sum())}/{int(single['h2_slope'].notna().sum())} dòng có H2. "
          + ("Ước lượng chính của H1-acc gần 0 (CI chứa 0), nên điều kiện \"giảm > 50%\" dễ bị kích hoạt bởi dao động nhỏ; "
             "quy tắc vẫn áp dụng đúng chữ." if abs(main_auc) < SIGNAL_NEAR_ZERO else ""), "",
          "## 3. H1-smp (độ nhạy 1 và 12, phụ)", ""]
    s1 = single.loc["1"]
    ref_sign = np.sign(smp_main["d_pooled"])
    L += md_table(["Độ nhạy", "ΔAUC gộp R-smp", "CI95%", "(3)"],
                  [["Bản chính (có thời lượng, nhắc lại)", C.vi(smp_main["d_pooled"], 4, True),
                    C.fmt_ci(smp_main["d_pooled_lo"], smp_main["d_pooled_hi"], 4), yes(smp_main["c3"])],
                   ["1. Bỏ thời lượng", C.vi(s1["smp_d_pooled"], 4, True), C.fmt_ci(s1["smp_d_pooled_lo"], s1["smp_d_pooled_hi"], 4),
                    yes(s1["smp_c3"])],
                   [f"12. Làm tròn, trung vị {N_ROUND} lần rút", C.vi(rnd["smp_d_pooled"].median(), 4, True),
                    f"khoảng điểm {C.vi(rnd['smp_d_pooled'].min(), 4, True)} đến {C.vi(rnd['smp_d_pooled'].max(), 4, True)}",
                    f"giữ nguyên {int((rnd['smp_c3'].astype(bool) == bool(smp_main['c3'])).sum())}/{N_ROUND}"]])
    L += [f"Dấu ΔAUC R-smp giữ nguyên ở {int((np.sign(rnd['smp_d_pooled']) == ref_sign).sum())}/{N_ROUND} lần rút làm tròn.", "",
          "## 4. Ghi chú thực thi", "",
          "- Độ nhạy 12 có 20 lần rút nhưng quy tắc bền nói về \"ước lượng điểm\": dùng **trung vị** của 20 ước lượng điểm làm ước "
          "lượng của độ nhạy; báo cáo kèm số lần rút riêng lẻ không bền và khoảng min-max.",
          "- Độ nhạy 12: một RNG seed 42, lần rút i dùng lần jitter thứ i của toàn bộ lượt xem trong danh sách liệt kê "
          "(`acc_label.jitter_views`), rồi tính lại m, s_a, d và log10 lượt xem (R-smp) từ cùng lần rút.",
          "- Độ nhạy 1 cho H1-acc trùng bản không thời lượng ở `t3_h1.md` (cùng dự đoán).",
          "- 13: thị trường là thuộc tính của video (ASR), một tài khoản có thể có video ở nhiều thị trường.",
          f"- Thời gian chạy lần cuối: {C.vi(meta['seconds_last_run'] / 60, 1)} phút"
          + (f" ({C.vint(meta['n_reused'])} file độ nhạy có sẵn được dùng lại)." if meta.get("n_reused")
             else " (chạy sạch, không dùng lại file độ nhạy nào)." if "n_reused" in meta
             else " (có thể đã dùng lại file độ nhạy có sẵn)."), ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    def extra(ap):
        ap.add_argument("--report-only", action="store_true")
        ap.add_argument("--force", action="store_true")
    a = C.locked_args(__doc__.split("\n")[0], extra)
    if not a.report_only:
        run(a.force)
    report()


if __name__ == "__main__":
    main()
