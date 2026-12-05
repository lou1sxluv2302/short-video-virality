"""P0 benchmark: ASR and OCR time per video on 20 random train videos.

Run from the project root:  python -m src.p0_benchmark

Requires src.p0_inventory to have downloaded the metadata. Stages run one after
another and free VRAM in between. Each result is saved immediately, so a rerun
only processes what is missing or failed.
  per-video results -> data/interim/p0_benchmark.json (gitignored)
  aggregates only   -> reports/p0_benchmark.md
"""
from __future__ import annotations

import gc
import json
import random
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from src.check_env import add_cuda_dlls
from src.extract.common import N_FRAMES, REPO, REVISION, ROOT, SEED, SMP_RAW as RAW, WHISPER_MODEL, read_jsonl

N_VIDEOS = 20
STATE = ROOT / "data" / "interim" / "p0_benchmark.json"
REPORT = ROOT / "reports" / "p0_benchmark.md"


def save(state: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(STATE)


def run_stage(stage: str, sample: list[str], state: dict, load) -> None:
    done = state.setdefault(stage, {})
    todo = [p for p in sample if "error" in done.get(p, {"error": ""})]
    if not todo:
        return
    process = load()
    for i, path in enumerate(todo, 1):
        start = time.perf_counter()
        try:
            result = process(path)
            result["seconds"] = time.perf_counter() - start
        except Exception as e:  # one bad video must not stop the run
            result = {"error": f"{type(e).__name__}: {e}"}
        done[path] = result
        save(state)
        print(f"{stage} {i}/{len(todo)}", "ERROR" if "error" in result else "ok", flush=True)
    del process
    gc.collect()
    torch.cuda.empty_cache()


def load_download():
    def process(path: str) -> dict:
        local = hf_hub_download(REPO, f"video_file/{path}", repo_type="dataset",
                                revision=REVISION, local_dir=RAW)
        return {"bytes": Path(local).stat().st_size}
    return process


def load_asr():
    from faster_whisper import WhisperModel
    model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")

    def process(path: str) -> dict:
        segments, info = model.transcribe(
            str(RAW / "video_file" / path), vad_filter=True, language=None)
        words = sum(len(s.text.split()) for s in segments)  # consuming runs the decoder
        return {"audio_s": info.duration, "speech_s": info.duration_after_vad, "words": words}
    return process


def sample_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        # Midpoints of 8 equal parts: avoids black first/last frames.
        for i in range(N_FRAMES):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / N_FRAMES))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("no readable frame")
    return frames


def load_ocr():
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    def process(path: str) -> dict:
        frames = sample_frames(RAW / "video_file" / path)
        boxes = sum(len(reader.readtext(f)) for f in frames)
        return {"frames": len(frames), "boxes": boxes}
    return process


def write_report(sample: list[str], state: dict, durations: pd.Series) -> None:
    ok = {s: pd.DataFrame([r for p in sample if "error" not in (r := state[s][p])])
          for s in ("download", "asr", "ocr")}
    n_train, total_s = len(durations), durations.sum()
    lines = [
        "# P0 - Đo thời gian ASR/OCR", "",
        f"Ngày tạo: {date.today():%Y-%m-%d} - {len(sample)} video train chọn ngẫu nhiên, seed {SEED} - "
        f"{torch.cuda.get_device_name(0)}", "",
        "Powered by SMP Challenge. Sinh tự động bởi `python -m src.p0_benchmark`, không sửa tay. "
        "Chỉ chứa số liệu tổng hợp.", "",
        f"ASR: faster-whisper `{WHISPER_MODEL}`, float16, VAD, tự nhận ngôn ngữ. "
        f"OCR: EasyOCR tiếng Anh, {N_FRAMES} frame/video (gồm thời gian đọc frame). "
        "Không tính thời gian nạp model.", "",
        "| Bước | Thành công | Lỗi | Trung vị (s/video) | Trung bình | Lớn nhất |",
        "|---|---|---|---|---|---|",
    ]
    for s in ("asr", "ocr"):
        d = ok[s]
        stats = (" | ".join(f"{v:.2f}" for v in (d.seconds.median(), d.seconds.mean(), d.seconds.max()))
                 if len(d) else "- | - | -")
        lines.append(f"| {s.upper()} | {len(d)} | {len(sample) - len(d)} | {stats} |")
    sample_dur = durations.loc[sample]
    lines += ["", f"Tải video: {len(ok['download'])}/{len(sample)} thành công, "
              f"{ok['download']['bytes'].sum() / 1e6 if len(ok['download']) else 0:,.1f} MB.", "",
              f"Thời lượng trung vị (metadata): mẫu {sample_dur.median():.0f} s, "
              f"toàn bộ train {durations.median():.0f} s.", "",
              f"## Ước tính cho {n_train:,} video train", ""]
    asr, ocr = ok["asr"], ok["ocr"]
    if len(asr):
        rate = asr.seconds.sum() / asr.audio_s.sum()
        lines += [f"- ASR: khoảng {rate * total_s / 3600:,.1f} giờ "
                  f"({rate:.3f} s xử lý cho mỗi giây audio × {total_s / 3600:,.1f} giờ video)."]
    if len(ocr):
        lines += [f"- OCR: khoảng {ocr.seconds.mean() * n_train / 3600:,.1f} giờ "
                  "(trung bình mỗi video × số video)."]
    lines += ["", f"Độ tin cậy: **Low** - mẫu chỉ có {len(sample)} video. Chưa tính thời gian tải video.", "",
              "## Tín hiệu ban đầu (chỉ trong mẫu)", ""]
    if len(asr):
        lines += [f"- VAD phát hiện giọng nói: {(asr.speech_s > 0).sum()}/{len(asr)} video; "
                  f"ASR trả về chữ: {(asr.words > 0).sum()}/{len(asr)}. "
                  "Giọng hát trong nhạc cũng có thể bị tính là giọng nói."]
    if len(ocr):
        lines += [f"- OCR thấy ít nhất 1 vùng chữ: {(ocr.boxes > 0).sum()}/{len(ocr)} video "
                  "(chưa lọc theo độ tin cậy, có thể gồm cả watermark hoặc nhận nhầm)."]
    errors = [state[s][p]["error"].split(":")[0]
              for s in ("download", "asr", "ocr") for p in sample if "error" in state[s][p]]
    if errors:
        lines += ["", "Loại lỗi: " + ", ".join(f"{k} ({v})" for k, v in
                                               pd.Series(errors).value_counts().items()) + "."]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    add_cuda_dlls()
    meta = pd.DataFrame(read_jsonl(RAW / "video_file" / "train" / "metadata.jsonl"))
    durations = meta.set_index("video_path")["video_duration"].astype(float)
    sample = random.Random(SEED).sample(sorted(durations.index), N_VIDEOS)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    for stage, load in [("download", load_download), ("asr", load_asr), ("ocr", load_ocr)]:
        run_stage(stage, sample, state, load)
    write_report(sample, state, durations)
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
