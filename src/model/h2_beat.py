"""Step 3.4 (PLAN.md): H2 primary analysis, exactly as pre-registered in PLAN.md 1.1.

Sample: dev posts with has_cuts (>= 3 cuts). Target: z = out-of-fold standardized expectation gap
(ExpectedLabeler fit on the other 4 folds). M = (Haiku v6 score + feature rule) / 2.
Model: z ~ beat_cut_R * M + log_duration * M + cut_rate * M, OLS, SE clustered by user.
Primary quantity: slope of beat_cut_R at M = 1 (= b_R + b_RxM); CI95% by user bootstrap (2,000, seed 42).
"Duration" enters as log(duration), as in the labeler. z comes from a LabelSource (default SMP).

    python -m src.model.h2_beat          # SMP only; the TikTok run is added once its plan is locked
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.extract.common import DATASET, RESULTS, ROOT, md_table
from src.labeling.music_score import HAIKU_FILE, m_score
from src.labeling.vlm_classify import load_results
from src.model.bootstrap import N_BOOT, ci95, user_bootstrap
from src.model.features import TABLE
from src.model.label_source import SMP, LabelSource, smp_dev

REPORT = ROOT / "reports" / "p3_h2.md"


def load_sample(dev: pd.DataFrame | None = None, src: LabelSource = SMP) -> pd.DataFrame:
    """Posts with >= 3 cuts, out-of-fold z / z_nodur from src, and the M score. dev: rows with src.target."""
    dev = smp_dev(pd.read_parquet(TABLE)) if dev is None else dev.reset_index(drop=True)
    dev["z"] = src.oof_gap(dev, "with_duration")
    dev["z_nodur"] = src.oof_gap(dev, "no_duration")
    haiku = load_results(HAIKU_FILE).set_index("pid")
    ms = m_score(haiku)
    ms["haiku_conf"] = haiku.loc[ms.index, "edited_to_music_confidence"].astype(int)
    s = dev[dev["has_cuts"] == 1].merge(ms, left_on="pid", right_index=True, how="left")
    return s


def fit(df: pd.DataFrame, formula: str, group: str = SMP.group):
    return smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[group])[0]})


def slope_at_m1(res, x="beat_cut_R") -> float:
    return res.params[x] + res.params.get(f"{x}:M", 0.0)


def boot_slope(df: pd.DataFrame, formula: str, x="beat_cut_R", group: str = SMP.group) -> tuple[float, float]:
    return ci95(user_bootstrap(df[group], lambda idx: slope_at_m1(smf.ols(formula, df.iloc[idx]).fit(), x)))


def main() -> None:
    if DATASET != "smp":
        raise SystemExit("h2_beat runs SMP only; the TikTok run is added after its analysis plan is locked")
    s = load_sample()
    n_all = len(s)
    s = s.dropna(subset=["beat_cut_R", "M", "z", "cut_rate", "log_duration"]).reset_index(drop=True)
    F = "{y} ~ {x} * M + log_duration * M + cut_rate * M"
    main_f = F.format(y="z", x="beat_cut_R")
    res = fit(s, main_f)
    lo, hi = boot_slope(s, main_f)
    slope = slope_at_m1(res)
    sd_z, sd_r = s["z"].std(), s["beat_cut_R"].std()
    verdict = "CI95% không chứa 0 → **phát hiện tương quan**" if lo > 0 or hi < 0 else \
        "CI95% chứa 0 → **không phát hiện tương quan** giữa cắt khớp beat và mức vượt kỳ vọng ở video dựng theo nhạc"

    L = ["# Bước 3.4 - H2: cắt khớp beat và mức vượt kỳ vọng (phân tích chính, ghi trước ở PLAN.md 1.1)", "",
         "Sinh tự động bởi `python -m src.model.h2_beat`. Tập phát triển; tập giữ lại chưa mở. "
         "Diễn giải theo hướng tương quan, không nhân quả.", "",
         "## Mẫu", "",
         f"- Video dev có ≥ 3 cắt: {n_all:,}; đủ dữ liệu cho mô hình: {len(s):,} ({s['uid'].nunique():,} user).",
         f"- M: trung bình {s['M'].mean():.2f}; M = 1: {(s['M'] == 1).sum():,}; M = 0: {(s['M'] == 0).sum():,}; "
         f"M ≥ 0,75: {(s['M'] >= 0.75).sum():,}.",
         f"- `beat_cut_R`: trung vị {s['beat_cut_R'].median():.3f}, SD {sd_r:.3f}. z: SD {sd_z:.3f}.",
         "- Điều kiện dùng M: κ Haiku v6 với nhãn tay = 0,75 ≥ 0,6 (`reports/p1_video_type_vlm.md`) → dùng M = (H + R) / 2.", "",
         "## Kết quả chính", "",
         f"Mô hình: `{main_f}`, OLS, sai số chuẩn cụm theo user.", "",
         f"**Độ dốc của `beat_cut_R` tại M = 1: {slope:+.3f}** đơn vị z trên 1 đơn vị R "
         f"(CI95% bootstrap theo user, {N_BOOT:,} lần: [{lo:+.3f}; {hi:+.3f}]). "
         f"Quy đổi: tăng 1 SD của R ứng với {slope * sd_r:+.3f} z ({slope * sd_r / sd_z:+.3f} SD của z).", "",
         f"→ {verdict}.", "",
         f"Theo CI, tăng 1 SD của R ứng với khoảng [{lo * sd_r / sd_z:+.3f}; {hi * sd_r / sd_z:+.3f}] SD của z ở video "
         "dựng theo nhạc: dữ liệu loại trừ được tương quan dương lớn hơn cận trên này (không nới định nghĩa để chạy lại, "
         "PLAN.md mục 1).", ""]
    rows = []
    for k in res.params.index:
        rows.append([f"`{k}`", f"{res.params[k]:+.4f}", f"{res.bse[k]:.4f}",
                     f"[{res.conf_int().loc[k, 0]:+.4f}; {res.conf_int().loc[k, 1]:+.4f}]", f"{res.pvalues[k]:.3f}"])
    L += md_table(["Hệ số", "Ước lượng", "SE cụm", "CI95%", "p"], rows)
    L += [f"Hệ số tương tác `beat_cut_R:M` = {res.params['beat_cut_R:M']:+.3f} (p = {res.pvalues['beat_cut_R:M']:.3f}): "
          "cho biết độ dốc ở video dựng theo nhạc khác bao nhiêu so với video không dựng theo nhạc (M = 0, độ dốc "
          f"{res.params['beat_cut_R']:+.3f}).", "",
          "## Độ nhạy (khám phá, không thay kết luận chính)", ""]
    sens = []

    def add(name, df, formula, x="beat_cut_R", at_m1=True):
        if len(df) < 30:
            sens.append([name, len(df), "mẫu quá nhỏ", "", ""]); return
        r = fit(df, formula)
        est = slope_at_m1(r, x) if at_m1 else r.params[x]
        if at_m1:
            g = np.zeros(len(r.params)); g[list(r.params.index).index(x)] = 1
            if f"{x}:M" in r.params: g[list(r.params.index).index(f"{x}:M")] = 1
            se = float(np.sqrt(g @ r.cov_params().to_numpy() @ g))
        else:
            se = r.bse[x]
        sens.append([name, f"{len(df):,}", f"{est:+.3f}", f"[{est - 1.96 * se:+.3f}; {est + 1.96 * se:+.3f}]",
                     "tại M = 1" if at_m1 else "hồi quy riêng"])

    add("Chính (nhắc lại, CI theo SE cụm)", s, main_f)
    add("Nhóm con M = 1", s[s["M"] == 1], "z ~ beat_cut_R + log_duration + cut_rate", at_m1=False)
    add("M = R (chỉ quy tắc đặc trưng)", s.assign(M=s["R"]), main_f)
    add("M = H (chỉ Haiku v6)", s.assign(M=s["H"]), main_f)
    add("Chỉ video Haiku tin cậy 3 và nói có", s[(s["haiku_conf"] == 3) & (s["H"] == 1)],
        "z ~ beat_cut_R + log_duration + cut_rate", at_m1=False)
    add("Không thời lượng (z không TL, bỏ log_duration)", s, "z_nodur ~ beat_cut_R * M + cut_rate * M")
    for x in ["beat_cut_R_excess", "beat_cut_lag_ms", "onset_strength_at_cut", "av_xcorr_max", "av_xcorr_zero"]:
        d = s.dropna(subset=[x])
        sc = d[x].std()
        add(f"Thay R bằng `{x}` (chuẩn hoá theo SD)", d.assign(**{x: d[x] / sc}), F.format(y="z", x=x), x=x)
    L += md_table(["Phân tích", "n", "Độ dốc", "CI95% (SE cụm)", "Ghi chú"], sens)
    L += ["Chưa làm: bản bỏ followers (z được định nghĩa qua followers, cần định nghĩa lại nhãn để làm).", "",
          "## Hạn chế", "",
          "- `beat_cut_R` đo khoá pha cắt-beat trên tempo ứng viên tốt nhất; video có ít cắt cho R nhiễu.",
          "- M là nhãn model + quy tắc (κ ~0,8 với nhãn tay 1 người), sai số đo của M làm loãng tương tác.",
          "- Followers không rõ đo lúc nào; `popularity` chưa rõ định nghĩa; có trần ~13,35.", ""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    s[["pid", "uid", "z", "M", "H", "R", "beat_cut_R", "cut_rate", "log_duration"]].to_parquet(RESULTS / "h2_sample.parquet", index=False)
    pd.DataFrame(sens, columns=["analysis", "n", "slope", "ci", "note"]).to_csv(RESULTS / "h2_sensitivity.csv", index=False)
    pd.DataFrame({"slope_m1": [slope], "ci_lo": [lo], "ci_hi": [hi], "n": [len(s)]}).to_csv(RESULTS / "h2_main.csv", index=False)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
