"""Synthetic checks with a known answer. Run: python -m pytest tests -q"""
import librosa
import numpy as np
import pytest

from src.extract.audio import HOP, SR, tempo_candidates
from src.extract.av_sync_features import CUT_KEYS, compute, random_cuts
from src.extract.visual import detect_cuts

DURATION, FPS = 20.0, 30


def click_env(bpm: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    y = librosa.clicks(times=np.arange(0.5, DURATION, 60 / bpm), sr=SR, length=int(DURATION * SR))
    y = y + rng.normal(0, 1e-3, len(y))
    return librosa.onset.onset_strength(y=y.astype(np.float32), sr=SR, hop_length=HOP)


def run(cuts: np.ndarray, env: np.ndarray) -> dict:
    times = np.arange(0, DURATION, 1 / FPS)
    scores = np.random.default_rng(1).uniform(0, 2, len(times))
    scores[np.clip(np.round(cuts * FPS).astype(int), 0, len(times) - 1)] = 60
    return compute(times, scores, cuts, env, DURATION)


@pytest.mark.parametrize("bpm", [75, 89, 136, 170])
def test_true_tempo_is_among_candidates(bpm):
    cands = [b for b, _ in tempo_candidates(click_env(bpm))]
    assert any(abs(b / bpm - 1) < 0.02 for b in cands), cands


@pytest.mark.parametrize("offset_ms", [-150, 0, 100])
def test_locked_cuts_are_found_with_signed_lag(offset_ms):
    beats = np.arange(0.5, DURATION, 60 / 89)
    row = run(beats[2:-2:2] + offset_ms / 1000, click_env(89))
    assert row["beat_cut_R"] > 0.95
    assert row["beat_cut_p"] < 0.01
    assert row["av_xcorr_lag_ms"] == pytest.approx(offset_ms, abs=60)
    # The lag is measured on the selected grid: only defined modulo its period.
    period = 60_000 / row["beat_cut_bpm"]
    diff = (row["beat_cut_lag_ms"] - offset_ms + period / 2) % period - period / 2
    assert abs(diff) < 40


def test_random_cuts_rarely_look_locked():
    env, rng = click_env(120), np.random.default_rng(7)
    rows = [run(c, env) for c in random_cuts(6, DURATION, rng, 60)]
    assert np.mean([r["beat_cut_p"] < 0.05 for r in rows]) < 0.15
    assert abs(np.mean([r["beat_cut_R_excess"] for r in rows])) < 0.06
    assert np.mean([r["beat_cut_R"] for r in rows]) > 0.35  # raw R alone is inflated


def test_few_cuts_or_no_audio_gives_nan_not_zero():
    few = run(np.array([3.0, 9.0]), click_env(120))
    assert few["has_cuts"] is False
    assert all(np.isnan(few[k]) for k in CUT_KEYS)
    silent = run(np.array([3.0, 6.0, 9.0, 12.0]), np.zeros(0))
    assert silent["has_cuts"] is True
    assert all(np.isnan(v) for k, v in silent.items() if k != "has_cuts")


def test_detect_cuts_ignores_steady_motion():
    times = np.arange(0, 5, 1 / FPS)
    scores = np.full(len(times), 20.0)  # strong but steady motion
    assert len(detect_cuts(times, scores)) == 0
    scores[[45, 90]] = 90
    assert detect_cuts(times, scores) == pytest.approx([1.5, 3.0])
