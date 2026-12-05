"""On-screen text features with EasyOCR on 8 frames per video.

The recogniser is chosen from the caption language: English for `en` and `un`
(undetermined), otherwise a model for that script. Text in another language
than the caption may be misread, and low-confidence lines are dropped.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.extract.common import sample_frames, video_file

MIN_CONF = 0.4
LATIN = ["en", "es", "fr", "de", "pt", "it", "id", "ms", "tl", "vi", "tr"]
GROUPS = {"english": ["en"], "latin": LATIN, "ja": ["ja", "en"], "ko": ["ko", "en"],
          "th": ["th", "en"], "zh": ["ch_sim", "en"], "zh-Hant": ["ch_tra", "en"],
          "arabic": ["ar", "fa", "en"], "cyrillic": ["ru", "uk", "en"]}
LANG_TO_GROUP = {"en": "english", "un": "english", "ar": "arabic", "fa": "arabic",
                 "ru": "cyrillic", "uk": "cyrillic", "sr": "cyrillic"}


def group_of(language: str) -> str:
    return LANG_TO_GROUP.get(language, language if language in GROUPS else "latin")


def load(group: str):
    import easyocr
    reader = easyocr.Reader(GROUPS[group], gpu=True, verbose=False)

    def extract(item: dict) -> dict:
        frames = sample_frames(video_file(item["video_path"]))
        ratios, confs, lines = [], [], {}
        for frame in frames:
            h, w = frame.shape[:2]
            area = 0.0
            for box, text, conf in reader.readtext(frame):
                if conf < MIN_CONF or sum(c.isalnum() for c in text) < 2:
                    continue
                area += cv2.contourArea(np.array(box, np.float32))
                confs.append(float(conf))
                lines.setdefault(text.strip().lower(), text.strip())  # same line on many frames: once
            ratios.append(min(area / (h * w), 1.0))
        text = " ".join(lines.values())
        return {"ocr_group": group, "ocr_frames": len(frames), "has_text": bool(lines),
                "text_frame_ratio": float(np.mean([r > 0 for r in ratios])),
                "text_area_ratio": float(np.mean(ratios)), "ocr_words": len(text.split()),
                "ocr_conf_mean": float(np.mean(confs)) if confs else np.nan, "ocr_text": text}

    return extract
