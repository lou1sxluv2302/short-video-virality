"""Shared paths, pilot sample and a resumable batch runner for all extractors.

Dataset switch: SVV_DATASET=tiktok_self points every stage at the self-collected
TikTok pilot (data/external/tiktok) and writes to data/interim_tiktok_self and
data/features_tiktok_self. Unset (default "smp") = SMP-Video, unchanged.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SMP_RAW = ROOT / "data" / "raw" / "SMP-Video"
LABELS = ROOT / "data" / "labels"          # derived labels (split, VLM output, cut validation)
RESULTS = ROOT / "data" / "results"        # model outputs behind the p3_* reports
ANNOTATION = ROOT / "annotation"
SHEET = ANNOTATION / "annotation_sheet.csv"     # Long's hand labels (150 videos)
REVIEW_STATE = ANNOTATION / "review_state.json"  # written by app/annotate (/review, /beat)
BEAT_QUEUE = ANNOTATION / "beat_queue.json"
DATASET = os.environ.get("SVV_DATASET", "smp")
if DATASET == "smp":
    RAW = SMP_RAW
    INTERIM = ROOT / "data" / "interim"
    FEATURES = ROOT / "data" / "features"
    ERROR_LOG = ROOT / "logs" / "extract_errors.jsonl"
elif DATASET == "tiktok_self":
    RAW = ROOT / "data" / "external" / "tiktok"
    INTERIM = ROOT / "data" / "interim_tiktok_self"
    FEATURES = ROOT / "data" / "features_tiktok_self"
    ERROR_LOG = ROOT / "logs" / "extract_errors_tiktok_self.jsonl"
else:
    raise ValueError(f"unknown SVV_DATASET={DATASET!r} (use 'smp' or 'tiktok_self')")
# Dataset-specific derived labels and model outputs (plan N-9). SMP keeps its original paths, so
# p2/p3 results stay reproducible. VLM output stays in LABELS/vlm with a per-dataset file suffix.
_DS = "" if DATASET == "smp" else f"_{DATASET}"
DS_LABELS = ROOT / "data" / f"labels{_DS}"   # split/fold files and labels of the active dataset
if DATASET != "smp":
    RESULTS = ROOT / "data" / f"results{_DS}"
VLM_SUFFIX = "" if DATASET == "smp" else f"__{DATASET}"   # data/labels/vlm/<backend>__<model>__<version><suffix>.jsonl
REPO = "smpchallenge/SMP-Video"
REVISION = "af2e3d28aa65ad8724717c7427ba56a2d354966e"
SEED = 42
N_FRAMES = 8
WHISPER_MODEL = "large-v3-turbo"   # faster-whisper, float16 on CUDA (asr, check_env, p0_benchmark)

# Self-collected TikTok sampling frame (Long 2026-12-03): videos up to 1 min 30 s, up to 3 min for accounts
# whose topic is slow-paced (account-level `long_topic` in accounts.csv, set at screening).
TIKTOK_WINDOW = ("2025-05-01", "2026-10-31")   # posting window, UTC dates, inclusive (Long 2026-12-03)
MAX_DURATION_S = 90
MAX_DURATION_LONG_S = 180
LONG_TOPICS = {"cooking", "travel", "process"}


def duration_cap(long_topic: pd.Series) -> np.ndarray:
    """Max duration (s) per post, from its account's `long_topic` (missing = normal cap)."""
    return np.where(long_topic.fillna("").isin(LONG_TOPICS), MAX_DURATION_LONG_S, MAX_DURATION_S)


def md_table(header: list[str], rows: list[list]) -> list[str]:
    """Markdown table lines (with a trailing blank line) for the auto-generated reports."""
    def cell(v) -> str:
        return str(v).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return out + [""]


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file. Splits on "\n" only: str.splitlines() also splits on U+2028/U+2029,
    which captions and model output can contain (broke the TikTok list on 2026-12-03)."""
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def video_file(video_path: str) -> Path:
    if DATASET == "tiktok_self":
        return RAW / "videos" / video_path
    return RAW / "video_file" / video_path


def load_posts() -> pd.DataFrame:
    """Train posts, without the popularity label (extractors must not see it)."""
    if DATASET == "tiktok_self":
        return load_tiktok_posts()
    with (RAW / "train" / "SMP-Video_anonymized_posts_train.jsonl").open(encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh if line.strip()])


_VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)
_MEDIA_EXT = (".mp4", ".webm", ".m4a", ".mp3")


def load_tiktok_posts() -> pd.DataFrame:
    """Self-collected TikTok sample: sample.csv + accounts.csv + yt-dlp info.json.

    Builds the fields the extractors read (pid, video_path, post_content,
    post_suggested_words, post_text_language) plus flags. Engagement counts
    (views, likes, ...) are deliberately NOT read here: extractors must not see them.
    post_content mimics SMP: comma-separated tokens, '#'/'@' removed.
    post_text_language comes from the market (vn -> vi, en -> en, else 'un'),
    or 'vi' when the caption has Vietnamese letters; no language detector is installed.
    """
    sample = pd.read_csv(RAW / "sample.csv", dtype=str)
    market = pd.read_csv(RAW / "accounts.csv", dtype=str).set_index("handle")["market"]
    rows = []
    for r in sample.itertuples(index=False):
        mk = market.get(r.handle, "unk")
        folder = RAW / "videos" / mk / r.handle
        media = sorted(p for p in folder.glob(f"{r.id}.*") if p.suffix in _MEDIA_EXT)
        info_path = folder / f"{r.id}.info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
        desc = info.get("description") or ""
        # '#' also splits glued tags ("food#recipe"); pure punctuation tokens ("-", "*") are dropped
        tokens = [t.strip("@.,!?:;\"'()[]") for t in re.split(r"[\s#]+", desc)]
        tokens = [t for t in tokens if re.search(r"\w", t) or (t and ord(max(t)) > 0x2000)]
        lang = "vi" if mk == "vn" or _VI_CHARS.search(desc) else ("en" if mk == "en" else "un")
        path = media[0] if media else None
        rows.append({
            "pid": f"TT{r.id}", "handle": r.handle, "market": mk, "phase": r.phase,
            "video_path": path.relative_to(RAW / "videos").as_posix() if path else None,
            "is_missing": path is None,
            # photo-mode posts are saved audio-only: usually .m4a/.mp3, but yt-dlp sometimes keeps
            # .mp4 with vcodec "none" (4 such files on 2026-12-04 crashed the visual stage)
            "is_photo_post": path is not None and (path.suffix in (".m4a", ".mp3") or info.get("vcodec") == "none"),
            "post_content": ",".join(tokens),
            "post_description": desc,
            "post_suggested_words": [],
            "post_text_language": lang,
            "post_time": info.get("timestamp"),
            "meta_duration_s": info.get("duration"),
            "vcodec": info.get("vcodec"), "acodec": info.get("acodec"),
            "width": info.get("width"), "height": info.get("height"),
        })
    return pd.DataFrame(rows)


def sample_posts(n: int | None) -> pd.DataFrame:
    """Seeded random sample of n train posts; None = all posts."""
    posts = load_posts().sort_values("pid").reset_index(drop=True)
    if n is None or n >= len(posts):
        return posts
    return posts.iloc[random.Random(SEED).sample(range(len(posts)), n)].reset_index(drop=True)


def load_stage(stage: str) -> pd.DataFrame:
    parts = sorted((FEATURES / stage).glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame(columns=["pid"])
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def _write_part(stage: str, rows: list[dict]) -> None:
    folder = FEATURES / stage
    folder.mkdir(parents=True, exist_ok=True)
    name = f"part-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    tmp = folder / f"{name}.tmp"
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(folder / f"{name}.parquet")  # atomic: never leaves a half-written part


def _call(fn: Callable[[dict], dict], item: dict) -> dict:
    start = time.perf_counter()
    try:
        row = {"pid": item["pid"], **fn(item)}
        row["seconds"] = time.perf_counter() - start
        return row
    except Exception as e:  # one bad video must not stop the run
        return {"pid": item["pid"], "error": f"{type(e).__name__}: {e}"}


def _results(fn, items: list[dict], workers: int) -> Iterator[dict]:
    if workers <= 1:
        yield from (_call(fn, item) for item in items)
        return
    # One thread per worker process; children inherit these variables.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_call, fn, item) for item in items]
        for f in as_completed(futures):
            yield f.result()


def pending(stage: str, items: Iterable[dict]) -> list[dict]:
    done = set(load_stage(stage)["pid"])
    return [i for i in items if i["pid"] not in done]


def run_stage(stage: str, items: Iterable[dict], fn: Callable[[dict], dict],
              workers: int = 1, batch: int = 25) -> None:
    """Run fn on every item not yet stored. Failed items are logged and retried next run."""
    todo = pending(stage, items)
    print(f"[{stage}] {len(todo)} to do", flush=True)
    t0 = time.perf_counter()
    rows: list[dict] = []
    errors = 0
    for i, row in enumerate(_results(fn, todo, workers), 1):
        if "error" in row:
            errors += 1
            ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
            with ERROR_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "stage": stage, **row}, ensure_ascii=False) + "\n")
        else:
            rows.append(row)
        if len(rows) >= batch:
            _write_part(stage, rows)
            rows = []
            print(f"[{stage}] {i}/{len(todo)}, errors: {errors}", flush=True)
    if rows:
        _write_part(stage, rows)
    print(f"[{stage}] done, errors: {errors}, wall {time.perf_counter() - t0:.1f} s", flush=True)


def sample_frames(path: Path, n: int = N_FRAMES) -> list[np.ndarray]:
    """Up to n BGR frames at the midpoints of n equal parts (avoids black first/last frames)."""
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for i in range(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError("no readable frame")
    return frames
