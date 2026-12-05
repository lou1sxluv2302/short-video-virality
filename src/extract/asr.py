"""Speech features with faster-whisper. The transcript stays in data/ (gitignored)."""
from __future__ import annotations

import numpy as np

from src.extract.audio import has_audio_stream
from src.extract.common import WHISPER_MODEL, video_file


def load():
    from faster_whisper import WhisperModel
    model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")

    def extract(item: dict) -> dict:
        path = video_file(item["video_path"])
        row = {"asr_has_audio": False, "speech_ratio": 0.0, "asr_words": 0, "asr_chars": 0,
               "words_per_min": np.nan, "asr_language": None, "asr_language_prob": np.nan,
               "asr_avg_logprob": np.nan, "asr_text": ""}
        if not has_audio_stream(path):
            return row
        # No conditioning on previous text: limits repetition loops on music.
        segments, info = model.transcribe(str(path), vad_filter=True, language=None,
                                          condition_on_previous_text=False)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        words, speech_s = len(text.split()), info.duration_after_vad
        row |= {"asr_has_audio": True, "asr_text": text, "asr_words": words,
                "asr_chars": len(text.replace(" ", "")),
                "speech_ratio": speech_s / info.duration if info.duration else 0.0}
        if text:
            # words_per_min is unreliable for languages written without spaces (ja, zh, th).
            row |= {"words_per_min": words / (speech_s / 60) if speech_s else np.nan,
                    "asr_language": info.language, "asr_language_prob": info.language_probability,
                    "asr_avg_logprob": float(np.mean([s.avg_logprob for s in segments]))}
        return row

    return extract
