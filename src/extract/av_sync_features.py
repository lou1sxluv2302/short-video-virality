"""Audio-visual synchronisation features.

Phase locking: each cut gets a phase inside its beat interval and
R = |mean(exp(i * phase))|. R = 1 means all cuts fall at the same point of the
beat, including a constant offset, so early cuts still count as locked.

All tempo candidates are tried and the one with the highest R is kept. That
choice, and a small number of cuts, inflate R. Two outputs correct for it using
random cut sets (same count, same minimum spacing, same candidate selection):
  beat_cut_p        - Monte Carlo p-value of the selected R
  beat_cut_R_excess - R minus its average under random cuts
Use these rather than raw R to compare videos with different numbers of cuts.

Sign convention for every lag: negative = picture earlier than sound.
beat_cut_lag_ms is only known within +/- half a beat, and only meaningful when
the cuts are locked (low beat_cut_p).
"""
from __future__ import annotations

import librosa
import numpy as np

from src.extract.audio import HOP, SR, tempo_candidates
from src.extract.common import INTERIM, SEED
from src.extract.visual import MIN_SHOT_S

MIN_CUTS = 3
N_NULL = 999
ONSET_WINDOW_S = 0.2
XCORR_FPS, XCORR_MAX_LAG_S, XCORR_MIN_S = 25, 0.5, 3.0

CUT_KEYS = ("beat_cut_R", "beat_cut_R_excess", "beat_cut_p", "beat_cut_lag_ms",
            "beat_cut_bpm", "cuts_per_beat", "onset_strength_at_cut")
XCORR_KEYS = ("av_xcorr_max", "av_xcorr_lag_ms", "av_xcorr_zero")


def beat_position(t: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Position in beats (2.25 = a quarter of the way from beat 2 to beat 3)."""
    period = np.median(np.diff(beats))
    pos = np.interp(t, beats, np.arange(len(beats)))
    pos = np.where(t < beats[0], (t - beats[0]) / period, pos)
    return np.where(t > beats[-1], len(beats) - 1 + (t - beats[-1]) / period, pos)


def mean_vector(t: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """Mean resultant vector over the last axis; its length is R."""
    return np.exp(2j * np.pi * beat_position(t, beats)).mean(axis=-1)


def random_cuts(n: int, duration: float, rng: np.random.Generator, size: int) -> np.ndarray:
    """size x n sorted random cut times, at least MIN_SHOT_S apart and after the start."""
    free = max(duration - n * MIN_SHOT_S, 1e-3)
    return np.sort(rng.uniform(0, free, (size, n)), axis=1) + MIN_SHOT_S * np.arange(1, n + 1)


def beat_cut_features(cuts: np.ndarray, env: np.ndarray, duration: float) -> dict:
    grids = []
    for bpm, _ in tempo_candidates(env):
        _, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP,
                                           bpm=bpm, trim=False, units="time")
        beats = np.asarray(beats, float)
        if len(beats) >= 4:
            grids.append(beats)
    if not grids:
        return {}

    vectors = np.array([mean_vector(cuts, g) for g in grids])
    best = int(np.argmax(np.abs(vectors)))
    r = float(np.abs(vectors[best]))
    fake = random_cuts(len(cuts), duration, np.random.default_rng(SEED), N_NULL)
    null = np.max([np.abs(mean_vector(fake, g)) for g in grids], axis=0)

    period = float(np.median(np.diff(grids[best])))
    return {
        "beat_cut_R": r,
        "beat_cut_R_excess": r - float(null.mean()),
        "beat_cut_p": (1 + int((null >= r).sum())) / (N_NULL + 1),
        "beat_cut_lag_ms": float(np.angle(vectors[best]) / (2 * np.pi) * period * 1000),
        "beat_cut_bpm": 60 / period,
        "cuts_per_beat": len(cuts) * period / duration,
    }


def onset_strength_at_cut(cuts: np.ndarray, env: np.ndarray) -> float:
    """Peak onset strength (z-score) near cuts, minus the same measure over all times."""
    z = (env - env.mean()) / env.std()
    half = int(round(ONSET_WINDOW_S * SR / HOP))
    padded = np.pad(z, half, mode="edge")
    local_max = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1).max(axis=1)
    idx = np.clip(np.round(cuts * SR / HOP).astype(int), 0, len(z) - 1)
    return float(local_max[idx].mean() - local_max.mean())


def xcorr_features(times: np.ndarray, scores: np.ndarray, env: np.ndarray, duration: float) -> dict:
    """Normalised cross-correlation of visual change and onset strength, lags within +/-0.5 s."""
    env_t = np.arange(len(env)) * HOP / SR
    end = min(duration, env_t[-1])
    if end < XCORR_MIN_S:
        return {}
    n = int(end * XCORR_FPS)

    def to_grid(t: np.ndarray, v: np.ndarray) -> np.ndarray:
        idx = np.floor(t * XCORR_FPS + 1e-6).astype(int)
        ok = (idx >= 0) & (idx < n)
        grid = np.zeros(n)
        np.maximum.at(grid, idx[ok], v[ok])
        return grid

    audio, visual = to_grid(env_t, env), to_grid(times, scores)
    if audio.std() < 1e-8 or visual.std() < 1e-8:
        return {}
    a = (audio - audio.mean()) / audio.std()
    v = (visual - visual.mean()) / visual.std()
    max_lag = int(XCORR_MAX_LAG_S * XCORR_FPS)
    lags = np.arange(-max_lag, max_lag + 1)  # lag > 0: picture after sound
    cc = np.array([np.mean(a[: n - k] * v[k:]) if k >= 0 else np.mean(a[-k:] * v[: n + k])
                   for k in lags])
    best = int(np.argmax(cc))
    return {"av_xcorr_max": float(cc[best]), "av_xcorr_lag_ms": float(lags[best] * 1000 / XCORR_FPS),
            "av_xcorr_zero": float(cc[max_lag])}


def compute(times: np.ndarray, scores: np.ndarray, cuts: np.ndarray,
            env: np.ndarray, duration: float) -> dict:
    """All sync features. Missing evidence gives NaN, never 0."""
    row: dict = {k: np.nan for k in (*CUT_KEYS, *XCORR_KEYS)}
    row["has_cuts"] = bool(len(cuts) >= MIN_CUTS)
    if len(env) < 2 or env.std() < 1e-8:
        return row
    if row["has_cuts"]:
        row |= beat_cut_features(cuts, env, duration)
        row["onset_strength_at_cut"] = onset_strength_at_cut(cuts, env)
    row |= xcorr_features(times, scores, env, duration)
    return row


def extract(item: dict) -> dict:
    """Needs the interim files written by the visual and audio stages."""
    with np.load(INTERIM / "visual" / f"{item['pid']}.npz") as v:
        times, scores, cuts, duration = v["times"], v["scores"], v["cuts"], float(v["duration"])
    with np.load(INTERIM / "audio" / f"{item['pid']}.npz") as a:
        env = a["onset_env"]
    return compute(times, scores, cuts, env, duration)
