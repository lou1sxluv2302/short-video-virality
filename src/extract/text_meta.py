"""Caption/tag features.

SMP-Video stores `post_content` as comma-separated tokens: words and hashtags
are mixed, the hash and at signs are gone. So hashtags and mentions cannot be
counted separately, and caption sentiment is not computed (no sentences).
"""
from __future__ import annotations

import re

# Reach-seeking tags that say nothing about the content.
GENERIC = re.compile(r"^(fyp.*|fy|foryou.*|fory|viral.*|trending|trend|tiktok|xyzbca|parati|pourtoi)$", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def extract(item: dict) -> dict:
    text = item["post_content"] or ""
    tokens = [t.strip() for t in text.split(",") if t.strip()]
    n = len(tokens)
    return {
        "caption_tokens": n,
        "caption_chars": sum(map(len, tokens)),
        "caption_unique_ratio": len({t.lower() for t in tokens}) / n if n else float("nan"),
        "caption_generic_tags": sum(bool(GENERIC.match(t)) for t in tokens),
        "caption_emojis": len(EMOJI.findall(text)),
        "suggested_words": len(item["post_suggested_words"]),
        "caption_language": item["post_text_language"],
        "caption_text": " ".join(tokens),
    }
