"""Beats from the Beat This! neural tracker (Foscarin, Schlüter & Widmer, ISMIR 2024, arXiv 2407.21658; MIT).

Trial on the 40 /beat videos first (PLAN.md A3 follow-up, 2026-12-03). Criterion fixed before the run:
adopt these beats only if bt_excess separates "on beat" from "off beat" with AUC >= 0.80; then
confirm on ~20 new hand labels, because the 40 were already used to compare measures.

bt_excess: same as ba_excess in src/extract/beat_align.py (fixed lag, +/-TOL_S, circular-shift null),
with the Beat This! beat grid instead of librosa's. bt_R: phase concentration on that grid (any lag).

    python -m src.extract.beat_this_beats --queue      # the 40 /beat videos -> data/interim/beat_this/*.npz
"""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np

from src.extract.beat_align import MIN_CUTS, MIN_SHIFT_S, SEED, score
from src.extract.common import BEAT_QUEUE as QUEUE, INTERIM, sample_posts, video_file

OUT = INTERIM / "beat_this"
SR = 22050


def load_audio(path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def bt_features(pid: str) -> dict:
    with np.load(OUT / f"{pid}.npz") as b:
        beats = b["beats"]
    with np.load(INTERIM / "visual" / f"{pid}.npz") as v:
        cuts, duration = v["cuts"].astype(float), float(v["duration"])
    row = {"bt_excess": np.nan, "bt_hit": np.nan, "bt_chance": np.nan, "bt_p": np.nan, "bt_R": np.nan,
           "bt_n_beats": len(beats)}
    cuts = np.sort(cuts[(cuts > 0) & (cuts < duration)])
    if len(cuts) < MIN_CUTS or len(beats) < 4 or duration < 2 * MIN_SHIFT_S + 1:
        return row
    s = score(cuts, beats, duration, np.random.default_rng(SEED))
    row |= {f"bt_{k}": v for k, v in s.items() if k in ("excess", "hit", "chance", "p")}
    pos = np.interp(cuts, beats, np.arange(len(beats)))
    inside = (cuts >= beats[0]) & (cuts <= beats[-1])
    if inside.sum() >= MIN_CUTS:
        row["bt_R"] = float(abs(np.exp(2j * np.pi * pos[inside]).mean()))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", action="store_true", help="only the /beat validation videos")
    a = ap.parse_args()
    import torch
    from beat_this.inference import Audio2Beats
    paths = sample_posts(None).set_index("pid")["video_path"]
    pids = [i["pid"] for i in json.loads(QUEUE.read_text(encoding="utf-8"))["items"]] if a.queue else list(paths.index)
    OUT.mkdir(parents=True, exist_ok=True)
    model = Audio2Beats(checkpoint_path="final0", device="cuda" if torch.cuda.is_available() else "cpu", dbn=False)
    for n, pid in enumerate(pids, 1):
        f = OUT / f"{pid}.npz"
        if f.exists():
            continue
        try:
            sig = load_audio(video_file(paths[pid]))
            beats, downbeats = model(sig, SR) if len(sig) > SR else (np.array([]), np.array([]))
            np.savez_compressed(f, beats=np.asarray(beats, float), downbeats=np.asarray(downbeats, float))
        except Exception as e:  # keep going; logged and retried next run
            print(f"{pid}: {type(e).__name__}: {e}", flush=True)
        if n % 10 == 0:
            print(f"{n}/{len(pids)}", flush=True)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
