"""'Edited to music' score M, the H2 moderator (PLAN.md 1.1, changed 2026-12-03 by decision D1).

M = (H + R) / 2, where
  H = Haiku prompt v6 answer mapped to [0, 1] (yes+3 = 1, yes+2 = .75, any+1 = .5, no+2 = .25, no+3 = 0);
  R = feature rule: >= 3 cuts, has non-silent audio, and NOT (speech_ratio >= .5 AND tempo_strength < .15).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.extract.common import LABELS, REVIEW_STATE as STATE, SHEET, VLM_SUFFIX, load_stage

HAIKU_FILE = LABELS / "vlm" / f"claude__claude-haiku-5-5__v6{VLM_SUFFIX}.jsonl"   # per dataset (N-9)


def haiku_score(results: pd.DataFrame) -> pd.Series:
    """results: load_results() frame with edited_to_music / edited_to_music_confidence, indexed by pid."""
    yes = results["edited_to_music"].astype(bool)
    conf = results["edited_to_music_confidence"].astype(int)
    h = np.where(conf <= 1, 0.5, np.where(yes, np.where(conf >= 3, 1.0, 0.75), np.where(conf >= 3, 0.0, 0.25)))
    return pd.Series(h, index=results.index, name="H")


def rule_score(pids=None) -> pd.Series:
    def stage(name, cols):
        d = load_stage(name)[["pid", *cols]]
        return d if pids is None else d[d["pid"].isin(set(pids))]
    f = (stage("visual", ["n_cuts"]).merge(stage("audio", ["has_audio", "is_silent", "tempo_strength"]), on="pid", how="outer")
         .merge(stage("asr", ["speech_ratio"]), on="pid", how="outer").set_index("pid"))
    cuts = f["n_cuts"].fillna(0) >= 3
    sound = f["has_audio"].fillna(False).astype(bool) & ~f["is_silent"].fillna(True).astype(bool)
    narrated = (f["speech_ratio"].fillna(0) >= 0.5) & (f["tempo_strength"].fillna(0) < 0.15)
    return (cuts & sound & ~narrated).astype(float).rename("R")


def m_score(haiku: pd.DataFrame) -> pd.DataFrame:
    h = haiku_score(haiku)
    out = pd.concat([h, rule_score(h.index)], axis=1, join="inner")
    out["M"] = (out["H"] + out["R"]) / 2
    return out


def hand_music() -> pd.Series:
    """Direct hand label from the /music page: 1 = yes, 0 = no; 'unsure' dropped."""
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    stt2pid = dict(zip(sheet["stt"], sheet["pid"]))
    lab = {stt2pid[k]: v.get("music") for k, v in state.get("music", {}).items() if k in stt2pid}
    return pd.Series({k: int(v == "co") for k, v in lab.items() if v in ("co", "khong")}, name="hand")
