"""Beat alignment v2 (PLAN.md A2, 2026-12-03): do cuts land on *this* soundtrack's beats?

Lessons that shaped this measure (synthetic tests + pooled phases of 2,059 H2 videos):
* beat_cut_R allows any constant phase, so cuts half a beat *off* the beat score R = 1, p = 0.001.
  "On the beat" must mean phase near a single, fixed lag for every video.
* Choosing the tempo candidate that best fits the cuts inflates every score; the beat grid here
  comes from the audio alone (librosa beat tracking, default tempo estimate).
* When clips carry their own sound, a cut creates an audio onset that the beat tracker follows,
  so non-music videos look "locked" (pooled phase R 0.093 at M = 0 vs 0.036 at M = 1).
  The strong-onset target is most exposed to this; read oa_* with care.

Statistic: hit = share of cuts within +/-TOL_S of a beat after shifting cuts by the fixed LAG_S.
Null: circular shift of the whole cut train against the audio (keeps the editing rhythm), N_NULL
copies -> chance level (ba_chance), z, one-sided p. Limit: with a steady tempo, the shifted copies
hit "all or nothing", so one video's p cannot go below roughly the chance level; compare groups
or use the continuous excess (hit - chance) rather than per-video p.

Outputs (NaN when < 3 cuts or no usable audio): ba_hit, ba_chance, ba_excess, ba_z, ba_p,
ba_R (phase concentration vs the audio-only grid, any constant lag allowed), ba_phase (mean phase,
fraction of a beat, negative = cut before the beat), ba_bpm; oa_hit, oa_chance, oa_excess, oa_z, oa_p.

LAG_S is fixed at 0 until it is calibrated on the videos Long labels "on beat" (/beat page).

    python -m src.extract.beat_align [--workers 8]     # stage "beat_align", resumable
"""
from __future__ import annotations

import argparse

import librosa
import numpy as np

from src.extract.audio import HOP, SR, tempo_candidates
from src.extract.common import INTERIM, SEED, run_stage, sample_posts

MIN_CUTS = 3
TOL_S = 0.06
LAG_S = 0.0          # fixed for every video; calibrate on hand-labelled "on beat" videos
N_NULL = 299
MIN_SHIFT_S = 0.5
KEYS = ("ba_hit", "ba_chance", "ba_excess", "ba_z", "ba_p", "ba_R", "ba_phase", "ba_bpm",
        "oa_hit", "oa_chance", "oa_excess", "oa_z", "oa_p")


def beat_grid(env: np.ndarray) -> np.ndarray:
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, trim=False, units="time")
    return np.asarray(beats, float)


def strong_onsets(env: np.ndarray) -> np.ndarray:
    z = (env - env.mean()) / env.std()
    peaks = librosa.util.peak_pick(z, pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=0.5, wait=5)
    return peaks[z[peaks] >= 1.0] * HOP / SR


def hits(cuts: np.ndarray, targets: np.ndarray, lag: float = LAG_S) -> np.ndarray:
    """cuts: (S, n). Share of cuts per row within TOL_S of a target after adding lag."""
    c = cuts + lag
    idx = np.clip(np.searchsorted(targets, c), 1, len(targets) - 1)
    d = np.minimum(np.abs(c - targets[idx - 1]), np.abs(c - targets[idx]))
    return (d <= TOL_S).mean(axis=-1)


def score(cuts: np.ndarray, targets: np.ndarray, end: float, rng: np.random.Generator) -> dict:
    if len(targets) < 4:
        return {}
    shifts = rng.uniform(MIN_SHIFT_S, end - MIN_SHIFT_S, N_NULL)
    null = hits(np.sort((cuts[None, :] + shifts[:, None]) % end, axis=1), targets)
    real = float(hits(cuts[None, :], targets)[0])
    sd = null.std()
    return {"hit": real, "chance": float(null.mean()), "excess": real - float(null.mean()),
            "z": float((real - null.mean()) / sd) if sd > 0 else np.nan,
            "p": float((1 + (null >= real).sum()) / (N_NULL + 1))}


def phase_stats(cuts: np.ndarray, beats: np.ndarray) -> dict:
    period = float(np.median(np.diff(beats)))
    ph = (cuts - beats[0]) / period  # approximate; beat_position-like but steady-period
    pos = np.interp(cuts, beats, np.arange(len(beats)))
    ph = np.where((cuts >= beats[0]) & (cuts <= beats[-1]), pos, ph)
    v = np.exp(2j * np.pi * ph).mean()
    return {"ba_R": float(abs(v)), "ba_phase": float(np.angle(v) / (2 * np.pi)), "ba_bpm": 60 / period}


def compute(cuts: np.ndarray, env: np.ndarray, duration: float, seed: int = SEED) -> dict:
    row = {k: np.nan for k in KEYS}
    end = min(duration, len(env) * HOP / SR)
    cuts = np.sort(cuts[(cuts > 0) & (cuts < end)])
    if len(cuts) < MIN_CUTS or len(env) < 2 or env.std() < 1e-8 or end < 2 * MIN_SHIFT_S + 1:
        return row
    rng = np.random.default_rng(seed)
    beats = beat_grid(env)
    if len(beats) >= 4:
        row |= {f"ba_{k}": v for k, v in score(cuts, beats, end, rng).items()} | phase_stats(cuts, beats)
    row |= {f"oa_{k}": v for k, v in score(cuts, strong_onsets(env), end, rng).items()}
    return row


# ---- hybrid (defined 2026-12-03 after 25/40 /beat labels, before the last 15): keep the old measure's
# search over tempo candidates (the default tracker often picks the wrong grid), but fix the phase
# (LAG_S, +/-TOL_S) and apply the same candidate search to every circularly shifted cut train.
HYBRID_KEYS = ("bh_hit", "bh_chance", "bh_excess", "bh_z", "bh_p")


def compute_hybrid(cuts: np.ndarray, env: np.ndarray, duration: float, seed: int = SEED) -> dict:
    row = {k: np.nan for k in HYBRID_KEYS}
    end = min(duration, len(env) * HOP / SR)
    cuts = np.sort(cuts[(cuts > 0) & (cuts < end)])
    if len(cuts) < MIN_CUTS or len(env) < 2 or env.std() < 1e-8 or end < 2 * MIN_SHIFT_S + 1:
        return row
    grids = []
    for bpm, _ in tempo_candidates(env):
        _, b = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, bpm=bpm, trim=False, units="time")
        if len(b) >= 4:
            grids.append(np.asarray(b, float))
    if not grids:
        return row
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(MIN_SHIFT_S, end - MIN_SHIFT_S, N_NULL)
    sets = np.vstack([cuts[None, :], np.sort((cuts[None, :] + shifts[:, None]) % end, axis=1)])
    best = np.max([hits(sets, g) for g in grids], axis=0)
    real, null = float(best[0]), best[1:]
    sd = null.std()
    return {"bh_hit": real, "bh_chance": float(null.mean()), "bh_excess": real - float(null.mean()),
            "bh_z": float((real - null.mean()) / sd) if sd > 0 else np.nan,
            "bh_p": float((1 + (null >= real).sum()) / (N_NULL + 1))}


def extract_hybrid(item: dict) -> dict:
    with np.load(INTERIM / "visual" / f"{item['pid']}.npz") as v:
        cuts, duration = v["cuts"].astype(float), float(v["duration"])
    with np.load(INTERIM / "audio" / f"{item['pid']}.npz") as a:
        env = a["onset_env"]
    return compute_hybrid(cuts, env, duration)


def extract(item: dict) -> dict:
    with np.load(INTERIM / "visual" / f"{item['pid']}.npz") as v:
        cuts, duration = v["cuts"].astype(float), float(v["duration"])
    with np.load(INTERIM / "audio" / f"{item['pid']}.npz") as a:
        env = a["onset_env"]
    return compute(cuts, env, duration)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    items = [{"pid": p} for p in sample_posts(None)["pid"]
             if (INTERIM / "visual" / f"{p}.npz").exists() and (INTERIM / "audio" / f"{p}.npz").exists()]
    items = items[: a.limit] if a.limit else items
    run_stage("beat_align", items, extract, workers=a.workers)
    run_stage("beat_hybrid", items, extract_hybrid, workers=a.workers)


if __name__ == "__main__":
    main()
