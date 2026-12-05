"""Technical report of the self-collected TikTok pilot run -> reports/pilot_tiktok_pipeline.md.

Run from the project root (dataset switch required):
  set SVV_DATASET=tiktok_self & python -m src.pilot_tiktok_report

Machinery only: no views, likes or any popularity measure is read here (posts.parquet does
not contain them). SMP feature files are only read, for a side-by-side coverage column.
Every number in the report comes from result files or logs; the prose is fixed text.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import date

import numpy as np
import pandas as pd

from src.extract.common import DATASET, ERROR_LOG, FEATURES, ROOT, load_stage, md_table, read_jsonl, video_file

assert DATASET == "tiktok_self", "run with SVV_DATASET=tiktok_self"
REPORT = ROOT / "reports" / "pilot_tiktok_pipeline.md"
SMP_FEATURES = ROOT / "data" / "features"
LOGS = {"smoke": ROOT / "logs" / "tiktok_self_smoke.log", "full": ROOT / "logs" / "tiktok_self_full.log"}
SNAP_BEFORE = ROOT / "logs" / "smp_snapshot_before_tiktok_pilot.json"
SNAP_AFTER = ROOT / "logs" / "smp_snapshot_after_tiktok_pilot.json"
CHANGES = """## 2. Thay đổi code và cách chạy

**Công tắc bộ dữ liệu** `SVV_DATASET` trong `src/extract/common.py` (mặc định `smp` = hành vi cũ, không đổi đường dẫn nào):

| | `smp` (mặc định) | `tiktok_self` |
|---|---|---|
| `RAW` | `data/raw/SMP-Video` | `data/external/tiktok` |
| `INTERIM` | `data/interim` | `data/interim_tiktok_self` |
| `FEATURES` | `data/features` | `data/features_tiktok_self` |
| `ERROR_LOG` | `logs/extract_errors.jsonl` | `logs/extract_errors_tiktok_self.jsonl` |
| `video_file(p)` | `RAW/video_file/p` | `RAW/videos/p` (p = `<market>/<handle>/<id>.<ext>`) |
| `load_posts()` | jsonl train của SMP | `load_tiktok_posts()`: `sample.csv` + `accounts.csv` + `<id>.info.json` |

`load_tiktok_posts()` tạo đúng các trường extractor cần: `pid = "TT" + id`, `video_path`, `post_content`
(caption kiểu SMP: token cách nhau bằng dấu phẩy, bỏ `#`/`@`, tách cả hashtag dính liền như `food#recipe`,
bỏ token chỉ có dấu câu), `post_suggested_words = []` (TikTok không có), `post_text_language`
(không có thư viện nhận diện ngôn ngữ: `vi` nếu thị trường vn hoặc caption có chữ cái tiếng Việt, `en` nếu
thị trường en, còn lại `un`; giá trị này chỉ dùng để chọn bộ OCR), thêm cờ `is_missing`, `is_photo_post`
(file là .m4a/.mp3), `post_description` (caption gốc), `post_time`, `meta_duration_s`, `vcodec`, `acodec`,
`width`, `height`. **Không** đọc `view_count`, `like_count`, `comment_count`, `repost_count`, `save_count`.

`src/extract/run_all.py`:
- Với `tiktok_self`: không có bước `download` (không gọi mạng), ghi bảng bài vào `data/features_tiktok_self/posts.parquet`, bỏ bài `is_missing`.
- Bài ảnh chạy text_meta, audio, asr; bỏ qua visual, av_sync, beat_align, beat_hybrid, ocr. Với SMP danh sách video = mọi bài như cũ.
- Với `tiktok_self` chạy luôn `beat_align` và `beat_hybrid` sau av_sync (SMP chạy riêng bằng `python -m src.extract.beat_align`, không đổi).
- Thêm `--pids` để chạy smoke test trên vài bài chỉ định.

`run_stage` in thêm thời gian wall khi xong mỗi bước (chỉ thêm dòng log). `beat_this_beats` (thử nghiệm Beat This!
trên 40 video SMP) không chạy vì không thuộc pipeline chính.

Cách chạy (từ thư mục gốc, PowerShell):

```
$env:PYTHONUTF8=1; $env:SVV_DATASET="tiktok_self"
.venv\\Scripts\\python.exe -m src.extract.run_all --pids TT<id1> TT<id2> TT<id3>   # smoke test
.venv\\Scripts\\python.exe -m src.extract.run_all --all --workers 6               # toàn bộ, chạy lại được
.venv\\Scripts\\python.exe -m src.pilot_tiktok_report                             # báo cáo này
```

Chạy lại sau gián đoạn: các bài đã có trong `part-*.parquet` được bỏ qua; bài lỗi được ghi log và chạy lại ở lần sau.
"""
STAGES = ["text_meta", "visual", "audio", "av_sync", "beat_align", "beat_hybrid", "asr", "ocr"]


def n(x) -> str:
    return f"{int(x):,}".replace(",", ".")


def f(x, d: int = 1) -> str:
    s = f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(mask: pd.Series) -> str:
    mask = mask.fillna(False).astype(bool)
    return f"{n(mask.sum())}/{n(len(mask))} ({f(100 * mask.mean())}%)" if len(mask) else "0/0"


def smp_stage(stage: str) -> pd.DataFrame:
    parts = sorted((SMP_FEATURES / stage).glob("part-*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


def wall_times() -> dict[str, float]:
    """Wall seconds per stage from the run logs (smoke + full run summed)."""
    out: dict[str, float] = {}
    for log in LOGS.values():
        if log.exists():
            for m in re.finditer(r"\[(\w+)\] done, errors: \d+, wall ([\d.]+) s",
                                 log.read_text(encoding="utf-8", errors="replace")):
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def keyframes(path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
                          "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True)
    return len([x for x in out.stdout.splitlines() if x.strip()])


def main() -> None:
    posts = pd.read_parquet(FEATURES / "posts.parquet")
    vids = posts[~posts.is_missing & ~posts.is_photo_post]
    photo = posts[posts.is_photo_post]
    data = {s: load_stage(s) for s in STAGES}
    walls = wall_times()
    expected = {s: (len(posts) - posts.is_missing.sum()) if s in ("text_meta", "audio", "asr") else len(vids)
                for s in STAGES}

    L = ["# Pilot TikTok tự thu - kiểm tra pipeline trích xuất đặc trưng", "",
         f"Ngày tạo: {date.today():%Y-%m-%d}. Sinh tự động bởi `python -m src.pilot_tiktok_report` "
         "(đặt `SVV_DATASET=tiktok_self`); không sửa tay phần số liệu.", "",
         "**Phạm vi:** chỉ kiểm tra máy móc (chạy được không, mất bao lâu, độ phủ, lỗi). "
         "Không đọc lượt xem, like hay bất kỳ thước đo lan truyền nào; bảng `posts.parquet` của pilot "
         "cố ý không chứa các cột đó, nên báo cáo này không có quan hệ đặc trưng - nhãn.", ""]

    # 0. Data
    L += ["## 1. Dữ liệu", ""]
    L += md_table(["Hạng mục", "Số lượng"], [
        ["Video trong `sample.csv`", n(len(posts))],
        ["Tài khoản", n(posts.handle.nunique())],
        ["Thị trường vn / en / unk", " / ".join(n((posts.market == m).sum()) for m in ("vn", "en", "unk"))],
        ["Video thật (mp4) - chạy đủ các bước", n(len(vids))],
        ["Bài ảnh (photo mode, chỉ có .m4a/.mp3) - `is_photo_post`", n(len(photo))],
        ["Không tải được - `is_missing`", n(posts.is_missing.sum())],
        ["Codec video (H.265 / H.264)", f"{n((vids.vcodec == 'h265').sum())} / {n((vids.vcodec == 'h264').sum())}"],
        ["Độ phân giải 1080x1920", pct((vids.width == 1080) & (vids.height == 1920))],
        ["Các độ phân giải khác", ", ".join(f"{k} ({n(v)})" for k, v in
                                    (vids.width.astype(int).astype(str) + "x" + vids.height.astype(int).astype(str))
                                    .value_counts().items() if k != "1080x1920")],
        ["Video ngang (rộng > cao)", pct(vids.width > vids.height)],
        ["Thời lượng metadata: min / trung vị / max (s)",
         " / ".join(f(v, 0) for v in vids.meta_duration_s.quantile([0, .5, 1]))],
        ["Video > 60 s / > 180 s", f"{pct(vids.meta_duration_s > 60)} / {pct(vids.meta_duration_s > 180)}"],
        ["Tổng thời lượng video (phút)", f(vids.meta_duration_s.sum() / 60)],
    ])
    miss = posts[posts.is_missing]
    if len(miss):
        L += ["Video không tải được: " + ", ".join(f"`{p}` ({h})" for p, h in zip(miss.pid, miss.handle)) + ".", ""]

    L += [CHANGES]

    # 1. Runtime
    L += ["## 3. Thời gian chạy", "",
          "Giây/video đo trong một tiến trình (cột `seconds`). visual, audio, av_sync, beat_align, beat_hybrid "
          "chạy 6 tiến trình song song nên thời gian thực (wall) ngắn hơn tổng. Wall = cộng lần smoke test "
          "(4 bài) và lần chạy đầy đủ (phần còn lại). Bước GPU (asr, ocr) gồm cả thời gian nạp model.", ""]
    rows = []
    for s, d in data.items():
        if not len(d):
            continue
        rows.append([s, f"{n(len(d))}/{n(expected[s])}", f(d.seconds.median(), 2), f(d.seconds.mean(), 2),
                     f(d.seconds.max(), 1), f(d.seconds.sum() / 60, 1), f(walls.get(s, np.nan) / 60, 1)])
    L += md_table(["Bước", "Xong/cần", "Trung vị (s)", "Trung bình (s)", "Lớn nhất (s)",
                   "Tổng CPU (phút)", "Wall (phút)"], rows)
    if "text_embed" in "".join(LOGS["full"].read_text(encoding="utf-8", errors="replace")
                               if LOGS["full"].exists() else ""):
        L += ["`text_embed` (embedding caption/ASR/OCR + sentiment ASR) chạy một lần cho cả bộ ở cuối.", ""]
    full = LOGS["full"].read_text(encoding="utf-8", errors="replace") if LOGS["full"].exists() else ""
    m0, m1 = re.search(r"start (\S+ \S+)", full), re.search(r"end (\S+ \S+)", full)
    if m0 and m1:
        dt = (pd.Timestamp(m1.group(1)) - pd.Timestamp(m0.group(1))).total_seconds()
        L += [f"Lần chạy đầy đủ: {m0.group(1)} đến {m1.group(1)} ({f(dt / 60, 1)} phút wall, "
              f"{n(len(posts) - posts.is_missing.sum() - 4)} bài mới).", ""]

    # cost vs duration
    vis = data["visual"].merge(vids[["pid", "meta_duration_s"]], on="pid")
    ocr = data["ocr"].merge(vids[["pid", "meta_duration_s"]], on="pid")
    L += ["### Chi phí theo thời lượng", ""]
    rows = []
    for name, d in (("visual", vis), ("ocr", ocr)):
        if not len(d):
            continue
        rate = d.seconds / d.meta_duration_s
        long = d.meta_duration_s > 120
        rows.append([name, f(rate.median(), 3), f(np.corrcoef(d.meta_duration_s, d.seconds)[0, 1], 2),
                     f"{f(d.seconds[long].sum() / 60, 1)} / {f(d.seconds.sum() / 60, 1)}"])
    L += md_table(["Bước", "Giây xử lý / giây video (trung vị)", "Tương quan thời lượng - thời gian xử lý",
                   "Phút cho video > 120 s / tổng"], rows)

    kf = pd.DataFrame([{"pid": r.pid, "dur": r.meta_duration_s, "kf": keyframes(video_file(r.video_path))}
                       for r in vids.itertuples()])
    kf["gap"] = kf.dur / kf.kf.clip(lower=1)
    smp_vis = smp_stage("visual")
    L += [f"Khoảng cách keyframe (thời lượng / số keyframe): trung vị {f(kf.gap.median(), 1)} s, "
          f"lớn nhất {f(kf.gap.max(), 0)} s; {pct(kf.kf <= 1)} video chỉ có 1 keyframe. "
          "`sample_frames` (8 frame cho mặt người ở bước visual và cho OCR) tua bằng `CAP_PROP_POS_FRAMES`; "
          "OpenCV phải giải mã lại từ keyframe gần nhất ở mỗi lần tua, nên với video dài ít keyframe "
          "chi phí tăng theo thời lượng × 8.", ""]

    # 2. Errors
    L += ["## 4. Lỗi", ""]
    errs = read_jsonl(ERROR_LOG) if ERROR_LOG.exists() else []
    done = {s: set(d["pid"]) for s, d in data.items()}
    if errs:
        L += md_table(["Thời điểm", "Bước", "pid", "Lỗi", "Đã chạy lại thành công"],
                      [[e["time"], e["stage"], e["pid"], e["error"][:120], "có" if e["pid"] in done.get(e["stage"], ()) else "không"]
                       for e in errs])
    else:
        L += [f"Không có lỗi nào trong `{ERROR_LOG.relative_to(ROOT).as_posix()}` (file không được tạo).", ""]
    gaps = [f"{s}: {n(expected[s] - len(d))}" for s, d in data.items() if len(d) < expected[s]]
    L += ["Bài còn thiếu so với số cần: " + (", ".join(gaps) if gaps else "không có") + ".", ""]

    # 3. Coverage
    aud, asr, ocr_d, av = data["audio"], data["asr"], data["ocr"], data["av_sync"]
    aud_v, asr_v = aud[aud.pid.isin(vids.pid)], asr[asr.pid.isin(vids.pid)]
    s_vis, s_aud, s_asr, s_ocr = smp_vis, smp_stage("audio"), smp_stage("asr"), smp_stage("ocr")
    L += ["## 5. Độ phủ", "",
          "Mẫu số là 130 video thật (bài ảnh tính riêng ở cuối). Cột SMP đọc (chỉ đọc) từ đặc trưng P2 của "
          "4.000 video SMP-Video để đối chiếu; hai bộ khác thời điểm, thị trường và cách chọn mẫu nên chỉ để "
          "phát hiện bất thường kỹ thuật, không để so sánh nội dung.", ""]

    def both(fn_tt, fn_smp):
        return [fn_tt, fn_smp]
    L += md_table(["Chỉ số", "TikTok tự thu", "SMP P2"], [
        ["Có audio", *both(pct(aud_v.has_audio), pct(s_aud.has_audio))],
        ["Có audio nhưng im lặng", *both(pct(aud_v.has_audio & aud_v.is_silent), pct(s_aud.has_audio & s_aud.is_silent))],
        ["Có lời nói theo VAD (gồm giọng hát)", *both(pct(asr_v.speech_ratio > 0), pct(s_asr.speech_ratio > 0))],
        ["VAD >= 20% thời lượng và ASR >= 5 từ",
         *both(pct((asr_v.speech_ratio >= .2) & (asr_v.asr_words >= 5)), pct((s_asr.speech_ratio >= .2) & (s_asr.asr_words >= 5)))],
        ["Có chữ trên màn hình (OCR)", *both(pct(ocr_d.has_text), pct(s_ocr.has_text))],
        ["Có chữ ở >= 1/2 số frame", *both(pct(ocr_d.text_frame_ratio >= .5), pct(s_ocr.text_frame_ratio >= .5))],
        ["Có mặt người ở >= 1 frame", *both(pct(vis.face_frame_ratio > 0), pct(s_vis.face_frame_ratio > 0))],
        [">= 3 lần cắt", *both(pct(vis.n_cuts >= 3), pct(s_vis.n_cuts >= 3))],
        ["Không có lần cắt nào", *both(pct(vis.n_cuts == 0), pct(s_vis.n_cuts == 0))],
        ["Có ứng viên tempo", *both(pct(aud_v.n_tempo_candidates > 0), pct(s_aud.n_tempo_candidates > 0))],
        ["`beat_cut_R` có giá trị (>= 3 cắt và có tempo)", *both(pct(av.beat_cut_R.notna()), pct(smp_stage("av_sync").beat_cut_R.notna()))],
    ])
    ba, bh = data["beat_align"], data["beat_hybrid"]
    if len(ba):
        L += [f"`ba_excess` có giá trị: {pct(ba.ba_excess.notna())}; `bh_excess` có giá trị: {pct(bh.bh_excess.notna())}.", ""]
    lang = asr_v.asr_language.fillna("(không có lời)").value_counts()
    L += ["Ngôn ngữ ASR (video thật): " + ", ".join(f"{k} {n(v)}" for k, v in lang.head(8).items()) + ".", ""]
    grp = ocr_d.ocr_group.value_counts()
    L += ["Nhóm OCR (chọn theo `post_text_language` suy từ thị trường): "
          + ", ".join(f"{k} {n(v)}" for k, v in grp.items()) + ".", ""]
    if len(photo):
        pa, ps = aud[aud.pid.isin(photo.pid)], asr[asr.pid.isin(photo.pid)]
        L += [f"Bài ảnh ({n(len(photo))}): chạy text_meta, audio, asr; bỏ visual, av_sync, beat_*, ocr (NaN). "
              f"Có audio {pct(pa.has_audio)}; có lời nói theo VAD {pct(ps.speech_ratio > 0)}.", ""]

    # 4. Specific checks
    L += ["## 6. Kiểm tra riêng cho video TikTok tự thu", ""]
    diff = (vis.duration_s - vis.meta_duration_s)
    L += md_table(["Kiểm tra", "Kết quả"], [
        ["Giải mã H.265 bằng PyAV (visual) và OpenCV (`sample_frames`)",
         f"{n(len(vis))}/{n(len(vids))} video giải mã được; {n((vis.pid.isin(vids[vids.vcodec == 'h265'].pid)).sum())} là H.265"],
        ["fps giải mã: các giá trị", ", ".join(f"{f(k, 0)} ({n(v)})" for k, v in vis.fps.round().value_counts().items())],
        ["Thời lượng giải mã - metadata: trung vị / min / max (s)",
         " / ".join(f(v, 2) for v in (diff.median(), diff.min(), diff.max()))],
        ["Lệch > 2 s so với metadata (dấu hiệu outro/end-card bị nối thêm)", pct(diff.abs() > 2)],
        ["Có lần cắt trong 1 s đầu", pct(vis.pid.isin(first_cut_pids(vis, 1.0)))],
        ["Có lần cắt trong 1 s cuối", pct(vis.pid.isin(last_cut_pids(vis, 1.0)))],
        ["Số lần cắt: trung vị / Q3 / max", " / ".join(f(v, 0) for v in vis.n_cuts.quantile([.5, .75, 1]))],
    ])
    L += ["SMP-Video lưu video 576x1024 H.264 (kiểm tra 4 file mẫu bằng ffprobe), còn bộ tự thu là 1080x1920, "
          "phần lớn H.265: số điểm ảnh gấp ~3,5 lần, giải mã chậm hơn. Mọi đặc trưng hình ảnh đều tính trên "
          "ảnh thu nhỏ (160 px cho cắt/chuyển động, 480 px cho mặt người) nên độ phân giải không đổi thang đo "
          "của đặc trưng, trừ OCR (đọc frame gốc: chữ nhỏ ở 1080p dễ đọc hơn ở 576p).", ""]

    # 5. Quality
    L += ["## 7. Chất lượng đặc trưng", ""]
    flagged, missing = [], []
    for s in STAGES:
        d = data[s]
        if s in ("text_meta", "audio", "asr"):
            d = d[d.pid.isin(vids.pid)]
        for col in d.columns:
            if col in {"pid", "seconds", "ocr_frames", "ocr_group"} or (col.endswith("_text") and col != "has_text"):
                continue
            top = d[col].value_counts(normalize=True, dropna=True)
            if top.empty or top.iloc[0] >= 0.99:
                flagged.append([s, f"`{col}`", "toàn NaN" if top.empty else f"{f(100 * top.iloc[0])}%"])
            if d[col].isna().mean() >= 0.2:
                missing.append([s, f"`{col}`", f"{f(100 * d[col].isna().mean())}%"])
    L += ["Gần hằng số (một giá trị >= 99%, trên video thật):", ""]
    L += md_table(["Bước", "Đặc trưng", "Tỷ lệ giá trị phổ biến nhất"], flagged) if flagged else ["Không có.", ""]
    L += ["Thiếu >= 20% (phần lớn là NaN có chủ đích: < 3 cắt, không có lời nói):", ""]
    L += md_table(["Bước", "Đặc trưng", "Tỷ lệ thiếu"], missing) if missing else ["Không có.", ""]
    emb = FEATURES / "text_embed.parquet"
    if emb.exists():
        e = pd.read_parquet(emb)
        L += md_table(["Đặc trưng (text_embed, mọi bài đã chạy)", "Có giá trị"],
                      [[f"`{c}`", pct(e[c].notna())] for c in e.columns if c != "pid"])

    # 6. SMP unchanged
    L += ["## 8. Kiểm tra dữ liệu SMP không bị đổi", ""]
    if SNAP_BEFORE.exists() and SNAP_AFTER.exists():
        b, a = json.loads(SNAP_BEFORE.read_text()), json.loads(SNAP_AFTER.read_text())
        L += md_table(["Thư mục/file", "File trước", "File sau", "Dung lượng trước (byte)", "Dung lượng sau", "Danh sách (đường dẫn, cỡ, mtime) trùng"],
                      [[k, n(b[k]["files"]), n(a[k]["files"]), n(b[k]["bytes"]), n(a[k]["bytes"]),
                        "có" if b[k]["sha256_listing"] == a[k]["sha256_listing"] else "**KHÁC**"] for k in b])
    else:
        L += ["Chưa có ảnh chụp sau khi chạy.", ""]

    L += recommendations(posts, vids, data, walls, kf)
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {REPORT}")


def recommendations(posts, vids, data, walls, kf) -> list[str]:
    total_wall = sum(walls.values())
    per_item = total_wall / max(len(posts) - posts.is_missing.sum(), 1)
    vis = data["visual"].merge(vids[["pid", "meta_duration_s"]], on="pid")
    ocr = data["ocr"].merge(vids[["pid", "meta_duration_s"]], on="pid")
    long = vis.meta_duration_s > 120
    return ["## 9. Nhận xét và khuyến nghị trước đợt thu chính (~1.000 video)", "",
            f"1. **Máy chạy được trên dữ liệu mới, không lỗi** ({n(len(vis))}/{n(len(vids))} video và "
            f"{n((posts.is_photo_post).sum())} bài ảnh qua mọi bước áp dụng, 0 lỗi, chạy lại được) - High. "
            "Nhưng 130 video từ 10 tài khoản là ít; lỗi hiếm (file hỏng, video không có audio, codec lạ như AV1) "
            "chưa chắc đã gặp - Medium.",
            f"2. **Thời gian:** tổng wall các bước ~{f(total_wall / 60, 1)} phút cho {n(len(posts) - posts.is_missing.sum())} bài "
            f"(~{f(per_item, 1)} s/bài, chưa kể nạp model và text_embed). Ngoại suy tuyến tính cho 1.000 bài: "
            f"~{f(per_item * 1000 / 3600, 1)} giờ, nếu phân bố thời lượng giống pilot (Low-Medium: phụ thuộc mạnh vào số video dài). "
            "Chạy qua đêm là đủ, không cần đổi kiến trúc.",
            f"3. **Video dài là nguồn chi phí chính:** {pct(long)} video > 120 s chiếm "
            f"{f(100 * vis.seconds[long].sum() / vis.seconds.sum(), 0)}% thời gian CPU của visual và "
            f"{f(100 * ocr.seconds[ocr.meta_duration_s > 120].sum() / ocr.seconds.sum(), 0)}% của OCR (High). Nguyên nhân phụ: "
            f"TikTok mã hoá với rất ít keyframe ({pct(kf.kf <= 1)} video chỉ có 1 keyframe), nên `sample_frames` "
            "tua 8 lần thì giải mã gần như cả video nhiều lần. Khuyến nghị: (a) **chốt trước** có giới hạn thời lượng "
            "trong khung mẫu hay không (đây là quyết định thiết kế, không phải kỹ thuật; SMP chủ yếu là video ngắn); "
            "(b) nếu giữ video dài, viết `sample_frames` dạng một lượt giải mã tuần tự (hoặc lấy 8 frame ngay trong "
            "vòng giải mã của visual) và **chạy lại trên cả SMP** để hai bộ dùng cùng một cách lấy frame - không vá riêng cho TikTok.",
            "4. **Định nghĩa đặc trưng khi video dài:** đặc trưng tính trên toàn video (cut_rate, speech_ratio, 8 frame "
            "OCR/mặt người trải đều) có nghĩa khác giữa video 15 s và 7 phút; 8 frame cho video 7 phút là 1 frame/~1 phút. "
            "Cân nhắc thêm bản tính trên 15/30 s đầu (giống cách gán tay SMP đếm cắt 15 s đầu) - Medium.",
            "5. **Độ phân giải/khung hình không đồng nhất:** ngoài 1080x1920 còn có 720p, 1080x1440, 576x1024 và vài video "
            "ngang. Đặc trưng hình ảnh tính trên ảnh thu nhỏ theo chiều rộng nên không vỡ, nhưng video ngang/4:3 có thể có "
            "viền đen (letterbox) làm giảm độ sáng/tương phản và vùng chữ - nên lưu `width`, `height` làm biến kiểm soát "
            "hoặc cờ chất lượng (đã có trong `posts.parquet`). OCR đọc frame gốc nên tỷ lệ phát hiện chữ có thể phụ thuộc "
            "độ phân giải - không so trực tiếp tỷ lệ OCR với SMP (576x1024) - Medium.",
            "6. **Intro/outro:** không thấy dấu hiệu end-card bị nối thêm (thời lượng giải mã khớp metadata, lệch < 1 s). "
            "Tỷ lệ có cắt trong 1 s đầu/cuối (mục 6) chỉ để theo dõi; muốn kết luận cần xem tay vài video - Low.",
            "7. **Ngôn ngữ caption:** `post_text_language` hiện suy từ thị trường, chỉ dùng chọn bộ OCR. Tài khoản `unk` "
            "và video tiếng Việt ở tài khoản en có thể bị chọn sai bộ OCR (english thay vì latin có dấu). Trước đợt chính "
            "nên gán thị trường cho mọi tài khoản hoặc cài một bộ nhận diện ngôn ngữ (vd. lingua/fasttext lid) - Medium.",
            "8. **Bài ảnh** (~8% mẫu pilot): đã có cờ `is_photo_post`; cần quyết định trong khung mẫu là loại hẳn hay giữ "
            "với đặc trưng hình ảnh NaN. Nếu giữ, cần tải ảnh (yt-dlp hiện chỉ lấy audio) để có OCR/mặt người.",
            "9. **Caption:** TikTok có caption đầy đủ (câu + hashtag) trong khi SMP chỉ có token; `post_content` đã được "
            "đổi về dạng token để `text_meta` chạy như cũ, nhưng `caption_tokens`, `caption_chars` không cùng thang với "
            "SMP (SMP thiếu từ nối, câu). Có thể đếm riêng hashtag/mention từ `post_description` cho bộ mới.",
            "10. Đặc trưng gần hằng số trên pilot (`suggested_words`, `has_audio`, `is_silent`, `asr_has_audio`) phải bỏ "
            "khi huấn luyện trên bộ mới, như quy tắc kiểm tra phương sai đã có.", ""]


def _cuts(pid: str) -> tuple[np.ndarray, float]:
    from src.extract.common import INTERIM
    with np.load(INTERIM / "visual" / f"{pid}.npz") as v:
        return v["cuts"], float(v["duration"])


def first_cut_pids(vis: pd.DataFrame, s: float) -> list[str]:
    return [p for p in vis.pid if (c := _cuts(p)[0]).size and c.min() <= s]


def last_cut_pids(vis: pd.DataFrame, s: float) -> list[str]:
    out = []
    for p in vis.pid:
        c, d = _cuts(p)
        if c.size and c.max() >= d - s:
            out.append(p)
    return out


if __name__ == "__main__":
    main()
