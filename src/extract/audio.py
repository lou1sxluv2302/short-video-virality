"""Audio features: loudness, onsets, percussiveness and several tempo candidates.

librosa's single tempo estimate is not used: its prior around 120 BPM made the
old thesis feature degenerate. Candidates are peaks of the onset-envelope
autocorrelation, without any tempo prior.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import av
import librosa
import numpy as np

from src.extract.common import INTERIM, video_file

SR = 22050
HOP = 256  # 11.6 ms per frame
BPM_MIN, BPM_MAX, N_CANDIDATES = 60.0, 200.0, 4
MIN_TEMPO_SECONDS = 4.0
SILENCE_RMS = 1e-4


def has_audio_stream(path: Path) -> bool:
    with av.open(str(path)) as c:
        return len(c.streams.audio) > 0


def load_audio(path: Path) -> np.ndarray:
    """Mono float32 on the container timeline (t = 0 is the container start).

    `first_pts=0` pads a late audio start with silence, so audio and video
    times stay comparable.
    """
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1",
           "-af", f"aresample={SR}:async=1:first_pts=0", "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {out.returncode})")
    return np.frombuffer(out.stdout, dtype=np.float32)


def tempo_candidates(env: np.ndarray, sr: int = SR, hop: int = HOP) -> list[tuple[float, float]]:
    """[(bpm, strength)], strongest first. Strength = normalised autocorrelation (max 1)."""
    fps = sr / hop
    if len(env) < MIN_TEMPO_SECONDS * fps or np.std(env) < 1e-8:
        return []
    x = env - env.mean()
    lag_max = int(np.ceil(60 * fps / BPM_MIN)) + 2
    ac = librosa.autocorrelate(x, max_size=lag_max + 1)
    ac = ac / (len(x) - np.arange(len(ac)))  # unbiased: long lags have fewer terms
    ac = ac / ac[0]
    found = []
    for k in range(max(1, int(60 * fps / BPM_MAX)), len(ac) - 1):
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        if b > 0 and b >= a and b > c:
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
            bpm = 60 * fps / (k + shift)
            if BPM_MIN <= bpm <= BPM_MAX:
                found.append((float(bpm), float(b)))
    found.sort(key=lambda t: -t[1])
    kept: list[tuple[float, float]] = []
    for bpm, strength in found:
        if all(abs(bpm / other - 1) > 0.04 for other, _ in kept):
            kept.append((bpm, strength))
        if len(kept) == N_CANDIDATES:
            break
    return kept


def extract(item: dict) -> dict:
    path = video_file(item["video_path"])
    out_dir = INTERIM / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = np.zeros(0, np.float32)
    row: dict = {"has_audio": False, "is_silent": True, "rms_db_mean": np.nan,
                 "rms_db_std": np.nan, "onset_rate": np.nan, "percussive_ratio": np.nan,
                 "tempo_strength": np.nan, "tempo_peak_ratio": np.nan, "n_tempo_candidates": 0}
    row |= {f"tempo_{i}": np.nan for i in range(1, N_CANDIDATES + 1)}

    y = load_audio(path) if has_audio_stream(path) else np.zeros(0, np.float32)
    if len(y) >= 2048:
        row["has_audio"] = True
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
        row["is_silent"] = bool(np.sqrt(np.mean(y**2)) < SILENCE_RMS)
        if not row["is_silent"]:
            db = librosa.amplitude_to_db(rms, ref=1.0, amin=1e-5)
            row["rms_db_mean"], row["rms_db_std"] = float(db.mean()), float(db.std())
            env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
            onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP)
            row["onset_rate"] = len(onsets) / (len(y) / SR)
            harm, perc = librosa.decompose.hpss(np.abs(librosa.stft(y, hop_length=1024)))
            row["percussive_ratio"] = float((perc**2).sum() / ((perc**2).sum() + (harm**2).sum() + 1e-12))
            cands = tempo_candidates(env)
            row["n_tempo_candidates"] = len(cands)
            for i, (bpm, _) in enumerate(cands, 1):
                row[f"tempo_{i}"] = bpm
            if cands:
                row["tempo_strength"] = cands[0][1]
            if len(cands) > 1:  # near 1 = ambiguous tempo, near 0 = one clear tempo
                row["tempo_peak_ratio"] = cands[1][1] / cands[0][1]
    np.savez_compressed(out_dir / f"{item['pid']}.npz", onset_env=env)
    return row
