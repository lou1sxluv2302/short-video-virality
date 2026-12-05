"""Validate automatic cut detection against hand counts -> reports/p1_cut_validation.md.

Run from the project root (any time; it uses whatever rows are already labelled):
    python -m src.labeling.validate_cuts

Compares `so_cat_15s_dau` (hand count of cuts in the first 15 s) in
annotation/annotation_sheet.csv with the cuts stored by src/extract/visual.py in
data/interim/visual/<pid>.npz. Also re-runs detect_cuts on the stored frame
scores with other thresholds (no video decoding) and cross-tabulates the hand
`cat_theo_beat` with the automatic beat-lock features.

The report identifies videos only by sheet row (stt), never by SMP id.
Per-video details (with pid) go to data/labels/cut_validation.csv (gitignored).
All numbers in the report are computed here - do not edit the report by hand.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from src.extract.common import INTERIM, LABELS, REVIEW_STATE, ROOT, SEED, SHEET, load_stage, md_table
from src.extract.visual import ADAPTIVE_RATIO, MIN_SCORE, MIN_SHOT_S, detect_cuts

REPORT = ROOT / "reports" / "p1_cut_validation.md"
DETAIL = LABELS / "cut_validation.csv"
WINDOW_S = 15.0
MIN_CUTS = 3              # same threshold as has_cuts in av_sync_features
N_BOOT = 2000
RATIOS = [2.0, 2.5, 3.0, 4.0]
MIN_SCORES = [8.0, 10.0, 15.0, 20.0, 30.0]
MIN_N_RELIABLE = 30       # below this the report is marked provisional


TAP_BEFORE, TAP_AFTER = 0.8, 0.2   # a tap matches a machine cut in [tap - 0.8 s, tap + 0.2 s] (video time)
TOLERANCES = [(0.5, 0.2), (0.8, 0.2), (1.2, 0.3)]


def load_labels(sheet: Path, mark: str = "x") -> pd.DataFrame:
    """Rows of one cut-count round: "x" = round 1 (#1-#40), "x2" = blind round 2."""
    d = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d = d[d["kiem_tra_cat"].str.strip() == mark].copy()
    d["manual"] = pd.to_numeric(d["so_cat_15s_dau"].str.strip(), errors="coerce")
    return d


def match_taps(taps: list[float], cuts: np.ndarray, before: float, after: float) -> list[float]:
    """Greedy one-to-one matching in time order; returns tap - cut lags of matched pairs."""
    free = list(cuts)
    lags = []
    for t in sorted(taps):
        cand = [c for c in free if t - before <= c <= t + after]
        if cand:
            c = min(cand, key=lambda c: abs(t - c))
            free.remove(c)
            lags.append(t - c)
    return lags


def round2_section(sheet: Path) -> list[str]:
    lab = load_labels(sheet, "x2")
    L = ["## 7. Vòng 2: đếm mù có ghi thời điểm", "",
         "20 video chọn ngẫu nhiên trong #41-#150, phân tầng theo số cắt máy (10 video ≥ 3, 10 video < 3; "
         "người gán không biết). Người gán đếm **mù** (không thấy kết quả máy), nút \"+1\" bị khoá sau 15 s. "
         "Đây là ước lượng chính về chất lượng bộ phát hiện cắt (theo số lượng). Do phân tầng, các chỉ số "
         "không có trọng số không đại diện chính xác cho toàn bộ dữ liệu.", ""]
    done = lab[lab["manual"].notna()]
    if done.empty:
        return L + [f"Chưa có video nào được đếm (0/{len(lab)}).", ""]
    state = json.loads(REVIEW_STATE.read_text(encoding="utf-8")).get("blind", {}) if REVIEW_STATE.exists() else {}
    rows, all_cuts, all_taps = [], {}, {}
    for _, r in done.iterrows():
        z = np.load(INTERIM / "visual" / f"{r['pid']}.npz")
        window = min(WINDOW_S, float(z["duration"]))
        cuts = z["cuts"][z["cuts"] < window]
        taps = [t for t in state.get(r["stt"], {}).get("taps", []) if t <= window + 0.05]
        all_cuts[r["stt"]], all_taps[r["stt"]] = cuts, taps
        rows.append({"stt": int(r["stt"]), "manual": int(r["manual"]), "auto": len(cuts), "taps": len(taps)})
    v = pd.DataFrame(rows).sort_values("stt")
    m, a = v["manual"].to_numpy(float), v["auto"].to_numpy(float)
    hm, ha = m >= MIN_CUTS, a >= MIN_CUTS
    kap = cohen_kappa_score(hm, ha) if len(set(hm)) > 1 or len(set(ha)) > 1 else np.nan
    if len(done) < len(lab):
        L += [f"> **Tạm thời:** mới đếm {len(done)}/{len(lab)} video.", ""]
    L += md_table(["Chỉ số (số lượng)", "Giá trị"], [
        ["Video đã đếm", f"{len(done)}/{len(lab)}"],
        ["Tổng số cắt: tay / máy", f"{int(m.sum())} / {int(a.sum())}"],
        ["MAE (số cắt)", f2(float(np.mean(np.abs(a - m))))],
        ["Bias (máy - tay)", f2(float(np.mean(a - m)))],
        ["Spearman ρ", f2(rho(m, a))],
        ["Khớp chính xác", pct(int((a == m).sum()), len(v))],
        ["Lệch ≤ 1 cắt", pct(int((np.abs(a - m) <= 1).sum()), len(v))],
        [f"Cohen's κ (≥ {MIN_CUTS} cắt)", f2(kap)],
    ])
    # taps must be real-time: same count as the field, and not all at one instant (tapped while paused)
    v["frozen"] = [len(all_taps[str(s)]) >= 2 and np.ptp(all_taps[str(s)]) < 0.05 for s in v["stt"]]
    bad = v[(v["taps"] != v["manual"]) | v["frozen"]]
    use = [s for s in all_taps if s not in set(bad["stt"].astype(str))]
    L += ["### Theo thời điểm (precision/recall)", "",
          f"Một lần bấm khớp một cắt của máy nếu cắt nằm trong [bấm - {TAP_BEFORE} s; bấm + {TAP_AFTER} s] "
          "(thời gian video; người bấm thường trễ sau cắt). Precision = cắt máy khớp / tổng cắt máy; "
          "recall = lần bấm khớp / tổng lần bấm. Chỉ dùng video có số lần bấm bằng số đếm và các lần bấm "
          "không dồn vào một thời điểm (dấu hiệu bấm khi video dừng)."
          + (f" Bỏ {len(bad)} video (stt {', '.join(map(str, bad['stt']))})." if len(bad) else "")
          + f" Còn {len(use)} video.", ""]
    if len(use) < 5:
        return L + [f"Không đủ dữ liệu thời điểm ({len(use)} video hợp lệ, cần ≥ 5): gán nhãn trên điện thoại "
                    "khó bấm đúng lúc cắt, nên vòng 2 chỉ dùng **số lượng**. Muốn đo precision/recall mù cần "
                    "đánh dấu thời điểm cắt trên PC (ví dụ bấm phím khi xem).", ""]
    trows = []
    for before, after in TOLERANCES:
        tp = n_cut = n_tap = 0
        lags: list[float] = []
        for s in use:
            lg = match_taps(all_taps[s], all_cuts[s], before, after)
            tp, n_cut, n_tap, lags = tp + len(lg), n_cut + len(all_cuts[s]), n_tap + len(all_taps[s]), lags + lg
        prec = tp / n_cut if n_cut else np.nan
        rec = tp / n_tap if n_tap else np.nan
        cur = (before, after) == (TAP_BEFORE, TAP_AFTER)
        cells = [f"[-{before}; +{after}]", f"{tp}/{n_cut}", f2(prec), f"{tp}/{n_tap}", f2(rec),
                 f"{np.median(lags) * 1000:.0f}" if lags else "n/a"]
        trows.append([f"**{c}**" for c in cells] if cur else cells)
    L += md_table(["Cửa sổ khớp (s)", "Cắt máy khớp", "Precision", "Lần bấm khớp", "Recall", "Độ trễ bấm trung vị (ms)"],
                  trows)
    L += ["Dòng **in đậm** là cửa sổ chính; hai dòng còn lại để xem kết quả có nhạy với cách chọn cửa sổ không.", ""]
    return L


def count_window(times: np.ndarray, scores: np.ndarray, duration: float, **params) -> int:
    cuts = detect_cuts(times, scores, **params)
    return int((cuts < min(WINDOW_S, duration)).sum())


def boot_ci(x: np.ndarray, y: np.ndarray, stat, rng: np.random.Generator) -> tuple[float, float]:
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        v = stat(x[i], y[i])
        if np.isfinite(v):
            vals.append(v)
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def rho(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).statistic)


def f2(v: float) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.2f}"


def pct(k: int, n: int) -> str:
    return f"{k:,}/{n:,} ({k / n:.1%})" if n else "0/0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=SHEET)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--detail", type=Path, default=DETAIL)
    ap.add_argument("--per-video", action="store_true",
                    help="also print per-video tables (local review only: hand labels of SMP videos, do not publish)")
    args = ap.parse_args()

    lab = load_labels(args.sheet)
    n_target = len(lab)
    done = lab[lab["manual"].notna()].copy()
    if done.empty:
        raise SystemExit(f"Chưa có video nào được đếm cắt (0/{n_target}). Gán nhãn trước rồi chạy lại.")

    # --- automatic counts from stored frame scores --------------------------------
    store: dict[str, tuple] = {}
    rows = []
    for _, r in done.iterrows():
        f = INTERIM / "visual" / f"{r['pid']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        times, scores, duration = z["times"], z["scores"], float(z["duration"])
        store[r["pid"]] = (times, scores, duration)
        auto = count_window(times, scores, duration)
        rows.append({"stt": int(r["stt"]), "pid": r["pid"], "duration_s": duration,
                     "window_s": min(WINDOW_S, duration), "manual": int(r["manual"]), "auto": auto,
                     "auto_cut_times": ";".join(f"{t:.2f}" for t in z["cuts"] if t < min(WINDOW_S, duration)),
                     "cat_theo_beat": r["cat_theo_beat"].strip()})
    missing = len(done) - len(rows)
    v = pd.DataFrame(rows).sort_values("stt")
    v["diff"] = v["auto"] - v["manual"]
    n = len(v)
    m, a = v["manual"].to_numpy(float), v["auto"].to_numpy(float)
    rng = np.random.default_rng(SEED)

    mae = float(np.mean(np.abs(a - m)))
    bias = float(np.mean(a - m))
    bias_ci = boot_ci(m, a, lambda x, y: float(np.mean(y - x)), rng)
    mae_ci = boot_ci(m, a, lambda x, y: float(np.mean(np.abs(y - x))), rng)
    r_s = rho(m, a)
    r_ci = boot_ci(m, a, rho, rng)
    tol = np.maximum(1, np.round(0.2 * m))
    ratio_ok = m > 0
    ratio = a[ratio_ok] / m[ratio_ok]

    # --- has_cuts agreement (>= 3 cuts in the window) -----------------------------
    hm, ha = m >= MIN_CUTS, a >= MIN_CUTS
    kappa = cohen_kappa_score(hm, ha) if len(set(hm)) > 1 or len(set(ha)) > 1 else np.nan

    # --- sensitivity over detector thresholds ------------------------------------
    sens = []
    for ratio_p in RATIOS:
        for ms in MIN_SCORES:
            aa = np.array([count_window(*store[p][:2], store[p][2], ratio=ratio_p, min_score=ms,
                                        min_shot_s=MIN_SHOT_S) for p in v["pid"]], float)
            sens.append({"ratio": ratio_p, "min_score": ms, "mae": np.mean(np.abs(aa - m)),
                         "bias": np.mean(aa - m), "rho": rho(m, aa),
                         "within": np.mean(np.abs(aa - m) <= tol)})
    sens = pd.DataFrame(sens)

    # --- write detail ------------------------------------------------------------
    args.detail.parent.mkdir(parents=True, exist_ok=True)
    v.to_csv(args.detail, index=False, encoding="utf-8-sig")

    # --- report ------------------------------------------------------------------
    provisional = n < MIN_N_RELIABLE
    L = ["# P1 - Kiểm chứng phát hiện cắt", "",
         f"Ngày tạo: {date.today():%Y-%m-%d}. Sinh tự động bởi `python -m src.labeling.validate_cuts`, "
         "không sửa tay. Powered by SMP Challenge.", "",
         f"So sánh số cắt trong **{WINDOW_S:.0f} giây đầu** (hoặc cả video nếu ngắn hơn) giữa đếm tay "
         "(`so_cat_15s_dau`) và bộ phát hiện tự động (`src/extract/visual.py`, "
         f"ratio = {ADAPTIVE_RATIO}, min_score = {MIN_SCORE}, min_shot = {MIN_SHOT_S} s). "
         "Video chỉ ghi theo số thứ tự `stt` trong bảng gán nhãn. "
         "Mục 1-6 và 8 dùng **vòng 1** (#1-#40, có video đếm quá 15 s); mục 7 là **vòng 2 đếm mù**, "
         "là ước lượng chính.", ""]
    if provisional:
        L += [f"> **Tạm thời:** mới có {n} video (< {MIN_N_RELIABLE}). Khoảng tin cậy rất rộng, "
              "chưa dùng để kết luận.", ""]
    L += ["## 1. Độ phủ", ""]
    L += md_table(["Chỉ số", "Giá trị"], [
        ["Video cần đếm cắt", f"{n_target:,}"],
        ["Đã đếm tay", pct(len(done), n_target)],
        ["Dùng trong so sánh (có file đặc trưng)", f"{n:,}" + (f" (thiếu file: {missing})" if missing else "")],
        ["Tổng số cắt: tay / máy", f"{int(m.sum()):,} / {int(a.sum()):,}"],
    ])
    L += ["## 2. Mức khớp số cắt", "",
          "Sai lệch = máy - tay. Dương là máy đếm thừa, âm là máy đếm thiếu. CI95% bằng bootstrap "
          f"{N_BOOT:,} lần, seed {SEED}.", ""]
    L += md_table(["Chỉ số", "Giá trị", "CI95%"], [
        ["Sai số tuyệt đối trung bình (MAE, số cắt)", f2(mae), f"[{f2(mae_ci[0])}; {f2(mae_ci[1])}]"],
        ["Sai số tuyệt đối trung vị", f2(float(np.median(np.abs(a - m)))), ""],
        ["Sai lệch trung bình (bias)", f2(bias), f"[{f2(bias_ci[0])}; {f2(bias_ci[1])}]"],
        ["Spearman ρ (tay vs máy)", f2(r_s), f"[{f2(r_ci[0])}; {f2(r_ci[1])}]"],
        ["Khớp chính xác", pct(int((a == m).sum()), n), ""],
        ["Lệch ≤ 1 cắt", pct(int((np.abs(a - m) <= 1).sum()), n), ""],
        ["Lệch ≤ max(1; 20% số cắt tay)", pct(int((np.abs(a - m) <= tol).sum()), n), ""],
        ["Máy đếm thừa / đúng / thiếu",
         f"{int((a > m).sum())} / {int((a == m).sum())} / {int((a < m).sum())}", ""],
        ["Tỷ lệ máy/tay trung vị (video có ≥ 1 cắt tay)",
         f2(float(np.median(ratio))) if len(ratio) else "n/a", ""],
    ])
    L += [f"## 3. Khớp cờ `has_cuts` (≥ {MIN_CUTS} cắt trong cửa sổ)", "",
          "Ghi chú: `has_cuts` thật trong av_sync tính trên cả video, ở đây chỉ xét cửa sổ đầu "
          "để so được với đếm tay.", ""]
    L += md_table(["", "Máy < 3", "Máy ≥ 3"], [
        ["Tay < 3", int((~hm & ~ha).sum()), int((~hm & ha).sum())],
        ["Tay ≥ 3", int((hm & ~ha).sum()), int((hm & ha).sum())],
    ])
    L += [f"Cohen's κ = {f2(kappa)}.", ""]

    L += ["## 4. Độ nhạy theo ngưỡng (chỉ để chẩn đoán)", "",
          "Chạy lại `detect_cuts` trên điểm thay đổi frame đã lưu với các ngưỡng khác. "
          "**Cảnh báo:** chọn ngưỡng tốt nhất trên chính các video này sẽ làm kết quả lạc quan quá mức. "
          "Nếu đổi ngưỡng, cần kiểm chứng lại trên một nhóm video đếm tay khác. "
          "Dòng **in đậm** là ngưỡng đang dùng.", ""]
    srows = []
    for _, s in sens.sort_values(["ratio", "min_score"]).iterrows():
        cur = s.ratio == ADAPTIVE_RATIO and s.min_score == MIN_SCORE
        cells = [f"{s.ratio:g}", f"{s.min_score:g}", f2(s.mae), f2(s.bias), f2(s.rho), f"{s.within:.0%}"]
        srows.append([f"**{c}**" for c in cells] if cur else cells)
    L += md_table(["ratio", "min_score", "MAE", "Bias", "Spearman ρ", "Lệch ≤ 20%"], srows)

    big = v[np.abs(v["diff"]) > np.maximum(2, np.round(0.3 * v["manual"]))]
    L += ["## 5. Video lệch nhiều (nên xem lại)", "",
          "Lệch > max(2; 30% số cắt tay). Có thể do máy (flash, chuyển cảnh mờ, chuyển động nhanh) "
          "hoặc do đếm tay. Xem lại trên trang gán nhãn theo `stt`; thời điểm máy phát hiện "
          f"cắt nằm trong `{DETAIL.relative_to(ROOT).as_posix()}`.", ""]
    if not len(big):
        L += ["Không có video nào.", ""]
    else:
        L += [f"{len(big)} video lệch nhiều: máy đếm nhiều hơn tay {int((big['diff'] > 0).sum())}, ít hơn "
              f"{int((big['diff'] < 0).sum())}; lệch tuyệt đối trung vị {f2(float(big['diff'].abs().median()))} cắt, "
              f"lớn nhất {int(big['diff'].abs().max())}. Bảng theo từng video chỉ in khi chạy với `--per-video` "
              "(xem lại nội bộ; nhãn tay của từng video SMP là dẫn xuất, không công bố).", ""]
        if args.per_video:
            L += md_table(["stt", "Thời lượng (s)", "Tay", "Máy", "Lệch"],
                          [[r.stt, f"{r.duration_s:.1f}", r.manual, r.auto, f"{r.diff:+d}"]
                           for r in big.sort_values("diff", key=np.abs, ascending=False).itertuples()])

    # --- beat: hand label vs automatic beat lock ---------------------------------
    av = load_stage("av_sync")[["pid", "has_cuts", "beat_cut_p", "beat_cut_R_excess"]]
    b = v.merge(av, on="pid", how="left")
    b = b[b["cat_theo_beat"].isin(["co", "mot_phan", "khong", "na"])]
    L += ["## 6. Cắt theo beat: tay vs máy (mô tả)", "",
          "Máy: \"khoá pha\" = `beat_cut_p` < 0,05 trên cả video; \"không đủ cắt\" = `has_cuts` sai. "
          "Mẫu nhỏ, chỉ để xem hướng, không kiểm định.", ""]
    if len(b):
        order = ["co", "mot_phan", "khong", "na"]
        brow = []
        for c in order:
            g = b[b["cat_theo_beat"] == c]
            if not len(g):
                continue
            hc = g["has_cuts"].fillna(False).astype(bool)
            locked = hc & (g["beat_cut_p"] < 0.05)
            brow.append([c, len(g), int((~hc).sum()), int(locked.sum()), int((hc & ~locked).sum()),
                         f2(float(g.loc[hc, "beat_cut_R_excess"].median())) if hc.any() else "n/a"])
        L += md_table(["Tay", "n", "Máy: không đủ cắt", "Máy: khoá pha", "Máy: không khoá pha",
                       "R_excess trung vị"], brow)
    else:
        L += ["Chưa có nhãn `cat_theo_beat`.", ""]

    L += round2_section(args.sheet)

    # --- review results (app /review): verdict per automatic cut + missed cuts ----
    L += ["## 8. Kết quả xem lại các video lệch nhiều (vòng 1)", "",
          "Trên trang Xem lại, người gán xem quanh từng mốc cắt của máy và chọn đúng/sai, "
          "rồi đánh dấu thêm các cắt máy bỏ sót. Số đếm lần đầu ở các mục trên **giữ nguyên**, "
          "mục này chỉ bổ sung. Precision = máy đúng / (máy đúng + máy sai); "
          "recall = máy đúng / (máy đúng + máy sót).", ""]
    rv = [(int(k), s) for k, s in (json.loads(REVIEW_STATE.read_text(encoding="utf-8")).get("cut", {})
                                   if REVIEW_STATE.exists() else {}).items() if s.get("done")]
    if rv:
        auto_by = dict(zip(v["stt"], v["auto"]))
        man_by = dict(zip(v["stt"], v["manual"]))
        rrows, tp, fp, fn = [], 0, 0, 0
        for stt, s in sorted(rv):
            verd = [x for x in (s.get("verdicts") or {}).values() if x]
            y, nn, miss = verd.count("dung"), verd.count("sai"), len(s.get("missed") or [])
            tp, fp, fn = tp + y, fp + nn, fn + miss
            rrows.append([stt, man_by.get(stt, "?"), auto_by.get(stt, "?"), y, nn, miss, y + miss,
                          {"co": "có", "khong": "không", "khong_nho": "không nhớ"}.get(s.get("over15"), "")])
        if args.per_video:
            L += md_table(["stt", "Tay lần đầu", "Máy", "Máy đúng", "Máy sai", "Máy sót",
                           "Số cắt sau xem lại", "Lần đầu đếm quá 15 s?"], rrows)
        o15 = [r[7] for r in rrows]
        L += [f"Lần đầu đếm quá 15 s: có {o15.count('có')}, không {o15.count('không')}, "
              f"không nhớ {o15.count('không nhớ')} (trên {len(rrows)} video).", ""]
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        L += [f"Gộp {len(rv)} video đã xem lại: precision = {f2(prec)}, recall = {f2(rec)} "
              f"({tp} đúng, {fp} sai, {fn} sót). Các video này được chọn **vì lệch nhiều**, "
              "nên đây là trường hợp xấu nhất, không đại diện cho toàn bộ. "
              "**Lưu ý thiên lệch neo:** người xem lại thấy mốc của máy trước khi đánh giá, nên có xu hướng "
              "chọn \"đúng\" và ít tìm cắt bị sót; precision/recall ở đây có thể cao hơn thực tế.", ""]

        # agreement after replacing first-pass counts by the reviewed counts
        corr = {row[0]: row[6] for row in rrows}   # stt -> count after review
        mc = np.array([corr.get(s, mm) for s, mm in zip(v["stt"], v["manual"])], float)
        hc = mc >= MIN_CUTS
        kc = cohen_kappa_score(hc, ha) if len(set(hc)) > 1 or len(set(ha)) > 1 else np.nan
        L += ["### Mức khớp khi dùng số cắt sau xem lại", "",
              f"Thay số đếm lần đầu bằng \"số cắt sau xem lại\" cho {len(corr)} video trên, "
              f"giữ nguyên {n - len(corr)} video còn lại.", ""]
        L += md_table(["Chỉ số", "Lần đầu", "Sau xem lại"], [
            ["MAE (số cắt)", f2(mae), f2(float(np.mean(np.abs(a - mc))))],
            ["Bias (máy - tay)", f2(bias), f2(float(np.mean(a - mc)))],
            ["Spearman ρ", f2(r_s), f2(rho(mc, a))],
            ["Khớp chính xác", pct(int((a == m).sum()), n), pct(int((a == mc).sum()), n)],
            ["Lệch ≤ 1 cắt", pct(int((np.abs(a - m) <= 1).sum()), n), pct(int((np.abs(a - mc) <= 1).sum()), n)],
            [f"Cohen's κ (≥ {MIN_CUTS} cắt)", f2(kappa), f2(kc)],
        ])
        L += ["Con số \"sau xem lại\" lạc quan vì hai lý do: chỉ các video lệch nhiều được sửa, "
              "và việc sửa có nhìn mốc của máy. Cần một nhóm video đếm mù mới (đếm đúng 15 s) để có "
              "ước lượng không thiên lệch.", ""]
    else:
        L += ["Chưa có video nào xem lại xong.", ""]

    L += ["## 9. Hạn chế", "",
          "- Chỉ so **số lượng** cắt, không so **thời điểm**: một lần đếm thừa và một lần đếm thiếu "
          "có thể bù nhau. Muốn đo precision/recall cần đánh dấu thời điểm cắt bằng tay.",
          "- Đếm tay do một người làm, chưa đo độ nhất quán giữa người gán hoặc giữa hai lần gán.",
          "- Ngưỡng 15 giây cắt theo thời gian video; cắt đúng ở mốc 15 s có thể bị tính khác nhau.", ""]

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(L), encoding="utf-8")
    print(f"{args.report}: {n} video so sánh (đã đếm {len(done)}/{n_target}). "
          f"MAE {mae:.2f}, bias {bias:+.2f}, rho {f2(r_s)}")


if __name__ == "__main__":
    main()
