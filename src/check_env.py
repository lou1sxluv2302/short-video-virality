"""Check that PyTorch, faster-whisper (CTranslate2) and EasyOCR really run on CUDA.

Run from the project root:  python -m src.check_env

Each check does actual GPU work, because `is_available()` alone does not reveal
missing cuBLAS/cuDNN DLLs. Stages run one after another and free VRAM between
them (8 GB limit). Uses synthetic input only. First run downloads model weights.
Result: reports/p0_environment.md
"""
from __future__ import annotations

import gc
import os
import platform
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from src.extract.common import ROOT, WHISPER_MODEL

REPORT = ROOT / "reports" / "p0_environment.md"


def add_cuda_dlls() -> None:
    """Let CTranslate2 find the CUDA 12 DLLs that ship with the PyTorch wheel."""
    if platform.system() == "Windows":
        lib = str(Path(torch.__file__).parent / "lib")
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + os.pathsep + os.environ["PATH"]


def check_torch() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() = False")
    x = torch.randn(1, 3, 64, 64, device="cuda")
    torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().item()  # exercises cuDNN
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"{torch.cuda.get_device_name(0)}, {vram:.1f} GiB, CUDA build {torch.version.cuda}"


def check_whisper() -> str:
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    audio = np.random.default_rng(42).normal(0, 0.05, 16000 * 5).astype(np.float32)
    # VAD off: with it on, noise is dropped and the GPU encoder never runs.
    segments, _ = model.transcribe(audio, vad_filter=False, language="en", beam_size=1)
    list(segments)
    return f"{WHISPER_MODEL}, float16: encoder và decoder chạy được trên CUDA"


def check_easyocr() -> str:
    import cv2
    import easyocr

    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    if "cuda" not in str(reader.device):
        raise RuntimeError(f"EasyOCR đang chạy trên {reader.device}")
    img = np.full((200, 640, 3), 255, np.uint8)
    cv2.putText(img, "HELLO 2026", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 6)
    text = " ".join(reader.readtext(img, detail=0))
    if "HELLO" not in text.upper():
        raise RuntimeError(f"Đọc sai ảnh thử: {text!r}")
    return f"đọc ảnh thử ra {text!r}"


def main() -> int:
    add_cuda_dlls()
    rows, failed = [], False
    for name, fn in [("PyTorch", check_torch), ("faster-whisper", check_whisper),
                     ("EasyOCR", check_easyocr)]:
        start = time.perf_counter()
        try:
            status, detail = "OK", fn()
        except Exception as e:  # report every stage, even after a failure
            status, detail, failed = "LỖI", f"{type(e).__name__}: {e}", True
        seconds = time.perf_counter() - start
        detail = detail.replace("|", "\\|").replace("\n", " ")
        rows.append(f"| {name} | {status} | {seconds:.1f} | {detail} |")
        print(rows[-1], flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    packages = ["torch", "ctranslate2", "faster-whisper", "easyocr", "librosa", "lightgbm", "shap"]
    lines = [
        "# P0 - Kiểm tra môi trường GPU", "",
        f"Ngày tạo: {date.today():%Y-%m-%d} - Python {platform.python_version()} - {platform.platform()}", "",
        "Sinh tự động bởi `python -m src.check_env`, không sửa tay.", "",
        "| Thành phần | Kết quả | Giây | Chi tiết |", "|---|---|---|---|", *rows, "",
        "Số giây gồm cả thời gian tải/nạp model, dùng dữ liệu tổng hợp. "
        "**Không** phải thời gian xử lý mỗi video.", "",
        "Phiên bản: " + ", ".join(f"{p} {version(p)}" for p in packages) + ".", "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
