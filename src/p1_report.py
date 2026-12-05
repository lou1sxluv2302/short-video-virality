"""P1 pilot report -> reports/p1_pilot.md (aggregates only, all numbers computed here).

Run from the project root:  python -m src.p1_report --n 300
The popularity label is deliberately not used at this stage.
"""
from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from src.extract.common import ERROR_LOG, FEATURES, ROOT, load_stage, md_table, read_jsonl, sample_posts

REPORT = ROOT / "reports" / "p1_pilot.md"
STAGES = ["download", "text_meta", "visual", "audio", "av_sync", "asr", "ocr"]
NEAR_CONSTANT = 0.99
CUT_BINS = [(3, 5), (6, 10), (11, 20), (21, 10**6)]


def pct(mask: pd.Series) -> str:
    return f"{int(mask.sum()):,}/{len(mask):,} ({mask.mean():.1%})" if len(mask) else "0/0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    n = ap.parse_args().n
    pids = set(sample_posts(n)["pid"])
    data = {s: (d := load_stage(s))[d["pid"].isin(pids)] for s in STAGES}

    lines = ["# P1 - Báo cáo pilot", "",
             f"Ngày tạo: {date.today():%Y-%m-%d} - {len(pids):,} video train chọn ngẫu nhiên, seed 42.", "",
             "Powered by SMP Challenge. Sinh tự động bởi `python -m src.p1_report`, không sửa tay. "
             "Chỉ chứa số liệu tổng hợp, **không dùng nhãn `popularity`**.", "",
             "## 1. Kết quả chạy và thời gian", "",
             "Giây/video tính trong một tiến trình. Các bước visual, audio, av_sync chạy song song "
             "nhiều tiến trình nên thời gian thực tế ngắn hơn tổng số giây.", ""]
    lines += md_table(
        ["Bước", "Thành công", "Thiếu/lỗi", "Trung vị (s)", "Trung bình (s)", "Lớn nhất (s)"],
        [[s, f"{len(d):,}", f"{len(pids) - len(d):,}",
          *(f"{v:.2f}" for v in (d.seconds.median(), d.seconds.mean(), d.seconds.max()))]
         for s, d in data.items() if len(d)])
    if ERROR_LOG.exists():
        rows = read_jsonl(ERROR_LOG)
        done = {s: set(d["pid"]) for s, d in data.items()}
        left = {(r["stage"], r["pid"]): r["error"].split(":")[0] for r in rows
                if r["pid"] in pids and r["pid"] not in done.get(r["stage"], set())}
        counts = pd.Series([f"{k[0]}: {v}" for k, v in left.items()], dtype=object).value_counts()
        lines += ["Lỗi chưa xử lý: " + (", ".join(f"{k} ({v})" for k, v in counts.items()) or "không có") + ".", ""]

    vis, aud, av, asr, ocr = (data[s] for s in ("visual", "audio", "av_sync", "asr", "ocr"))
    lines += ["## 2. Độ phủ", ""]
    lines += md_table(["Chỉ số", "Kết quả"], [
        ["Có audio", pct(aud.has_audio)],
        ["Có audio nhưng im lặng", pct(aud.has_audio & aud.is_silent)],
        ["Có lời nói theo VAD (gồm cả giọng hát)", pct(asr.speech_ratio > 0)],
        ["VAD >= 20% thời lượng và ASR >= 5 từ", pct((asr.speech_ratio >= 0.2) & (asr.asr_words >= 5))],
        ["Có chữ trên màn hình (OCR, độ tin cậy >= 0,4)", pct(ocr.has_text.astype(bool))],
        ["Có chữ ở ít nhất một nửa số frame", pct(ocr.text_frame_ratio >= 0.5)],
        ["Có mặt người ở ít nhất 1 frame", pct(vis.face_frame_ratio > 0)],
        [">= 3 lần cắt", pct(vis.n_cuts >= 3)],
        ["Không có lần cắt nào", pct(vis.n_cuts == 0)],
    ])

    lines += ["## 3. Tempo", "",
              "Kiểm tra lỗi của luận văn cũ (86% giá trị dồn vào 122,5-123 BPM). "
              "`tempo_peak_ratio` gần 1 nghĩa là tempo mơ hồ.", ""]
    t1 = aud["tempo_1"].dropna()
    if len(t1):
        top_bin = t1.round().value_counts(normalize=True)
        lines += md_table(["Chỉ số", "Kết quả"], [
            ["Có ứng viên tempo", f"{len(t1):,}/{len(aud):,}"],
            ["`tempo_1`: Q1 / trung vị / Q3 (BPM)", " / ".join(f"{v:.1f}" for v in t1.quantile([.25, .5, .75]))],
            ["Nằm trong 122,5-123 BPM", f"{t1.between(122.5, 123).mean():.1%}"],
            ["Giá trị hay gặp nhất (làm tròn 1 BPM)", f"{top_bin.index[0]:.0f} BPM, {top_bin.iloc[0]:.1%}"],
            ["Tempo mơ hồ (`tempo_peak_ratio` >= 0,9)", pct(aud["tempo_peak_ratio"].dropna() >= 0.9)],
        ])

    lines += ["## 4. Đồng bộ cắt-beat", "",
              "Chỉ gồm video có >= 3 lần cắt và tìm được tempo. `R` thô bị thổi phồng khi có ít lần cắt, "
              "nên cần đọc cùng `beat_cut_p` và `beat_cut_R_excess` (đã so với các lần cắt ngẫu nhiên).", ""]
    b = av[av.beat_cut_R.notna()].merge(vis[["pid", "n_cuts"]], on="pid")
    rows = []
    for name, g in [("Tất cả", b)] + [
            (f"{lo}-{hi}" if hi < 10**6 else f">= {lo}", b[b.n_cuts.between(lo, hi)]) for lo, hi in CUT_BINS]:
        if len(g):
            rows.append([name, f"{len(g):,}", " / ".join(f"{v:.2f}" for v in g.beat_cut_R.quantile([.25, .5, .75])),
                         f"{g.beat_cut_R_excess.median():.3f}", pct(g.beat_cut_p < 0.05)])
    lines += md_table(["Số lần cắt", "Video", "R: Q1 / trung vị / Q3", "R_excess trung vị", "p < 0,05"], rows)
    lines += ["Nếu mọi video đều cắt ngẫu nhiên, khoảng 5% vẫn có p < 0,05. Chưa hiệu chỉnh kiểm định "
              "nhiều lần, nên không dùng ngưỡng này để kết luận cho từng video.", ""]
    locked = b[b.beat_cut_p < 0.05]
    if len(locked):
        lines += [f"Trong {len(locked):,} video có p < 0,05: độ lệch Q1 / trung vị / Q3 là "
                  + " / ".join(f"{v:.0f}" for v in locked.beat_cut_lag_ms.quantile([.25, .5, .75]))
                  + " ms (âm = cắt sớm hơn beat; chỉ xác định trong ±nửa beat).", ""]

    lines += ["## 5. Chất lượng đặc trưng", ""]
    skip = {"pid", "seconds", "bytes", "ocr_frames"}
    flagged, missing = [], []
    for s in ("text_meta", "visual", "audio", "av_sync", "asr", "ocr"):
        d = data[s]
        for col in d.columns:
            if col in skip or col.endswith("_text") and col != "has_text" or not len(d):
                continue
            top = d[col].value_counts(normalize=True, dropna=True)
            if top.empty or top.iloc[0] >= NEAR_CONSTANT:
                flagged.append([s, f"`{col}`", "toàn NaN" if top.empty else f"{top.iloc[0]:.1%}"])
            if d[col].isna().mean() >= 0.2:
                missing.append([s, f"`{col}`", f"{d[col].isna().mean():.1%}"])
    lines += ["### Gần hằng số (một giá trị chiếm >= 99%)", ""]
    lines += md_table(["Bước", "Đặc trưng", "Tỷ lệ giá trị phổ biến nhất"], flagged) if flagged else ["Không có.", ""]
    lines += ["### Thiếu >= 20%", ""]
    lines += md_table(["Bước", "Đặc trưng", "Tỷ lệ thiếu"], missing) if missing else ["Không có.", ""]

    embed_file = FEATURES / "text_embed.parquet"
    if embed_file.exists():
        e = pd.read_parquet(embed_file)
        e = e[e["pid"].isin(pids)]
        lines += ["### Embedding và sentiment", ""]
        lines += md_table(["Đặc trưng", "Có giá trị"],
                          [[f"`{c}`", pct(e[c].notna())] for c in e.columns if c != "pid"])

    if len(vis) and len(aud):
        known = vis.merge(load_meta_duration(), on="pid")
        diff = (known.duration_s - known.video_duration).abs()
        lines += ["### Kiểm tra chéo", "",
                  f"Thời lượng giải mã lệch quá 2 giây so với metadata: {pct(diff > 2)}. "
                  f"Độ lệch trung vị: {np.median(diff):.2f} s.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT}")


def load_meta_duration() -> pd.DataFrame:
    path = ROOT / "data/raw/SMP-Video/train/SMP-Video_anonymized_videos_train.jsonl"
    return pd.read_json(path, lines=True, dtype={"pid": str})[["pid", "video_duration"]]


if __name__ == "__main__":
    main()
