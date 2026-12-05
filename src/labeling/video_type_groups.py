"""Video-type taxonomy: fine labels used for annotation -> analysis groups.

Annotation keeps the fine labels (annotation/labeling_guide.md); analysis uses
GROUP_OF. Decided 2026-12-02 after 150 hand labels (counts at that time in comments).
Rule: groups with < ~8/150 videos are merged into the closest group, except montage,
which stays separate because the main hypothesis is about it.
"""
from __future__ import annotations

FINE_LABELS = ["montage", "dance", "talking", "transform", "skit", "asmr", "moment",
               "lipsync", "showcase", "process", "other"]

GROUP_OF = {
    "showcase": "showcase",     # 38
    "talking": "talking",       # 32
    "process": "process",       # 25
    "asmr": "process",          # 2  - both centre on hands-on actions
    "moment": "moment",         # 17
    "transform": "transform",   # 11
    "dance": "performance",     # 4
    "skit": "performance",      # 4
    "lipsync": "performance",   # 2
    "montage": "montage",       # 8  - kept separate (main hypothesis)
    "other": "other",           # 7
}

GROUPS = ["showcase", "talking", "process", "moment", "transform", "performance", "montage", "other"]

assert set(GROUP_OF) == set(FINE_LABELS) and set(GROUP_OF.values()) == set(GROUPS)


def to_group(label: str) -> str | None:
    return GROUP_OF.get(label.strip()) if label else None


# ---------------------------------------------------------------- two axes (2026-12-02)
# Replaces the 8 groups above for analysis (PLAN.md, CONTEXT.md). Form = how the video is
# made (moderator for H2/H3); intent = what it is for (exploratory H3 only).
FORMS = ["talk", "hands_on", "performance", "music_edit", "capture"]
FORM_VI = {"talk": "nói", "hands_on": "thao tác", "performance": "trình diễn",
           "music_edit": "dựng nhạc", "capture": "ghi lại/khác"}
INTENTS = ["promote", "inform", "entertain", "personal"]
INTENT_VI = {"promote": "quảng bá", "inform": "thông tin", "entertain": "giải trí", "personal": "cá nhân"}

FORM_OF = {
    "talking": "talk",
    "process": "hands_on", "asmr": "hands_on",
    "dance": "performance", "skit": "performance", "lipsync": "performance",
    "montage": "music_edit", "transform": "music_edit",
    "moment": "capture", "other": "capture",
    "showcase": None,          # intent, not a form: use the secondary label if it is a form
}

# Intent derived from old hand labels (no new hand labelling, decided 2026-12-02).
# strong = the fine label implies the intent; weak = majority reading of the label
# (talking videos were mostly explanations); None = cannot be derived.
INTENT_OF = {
    "showcase": ("promote", "strong"),
    "dance": ("entertain", "strong"), "skit": ("entertain", "strong"), "lipsync": ("entertain", "strong"),
    "moment": ("personal", "strong"),
    "talking": ("inform", "weak"),
}

assert set(FORM_OF) == set(FINE_LABELS)


def hand_axes(main: str, secondary: str | None) -> dict:
    """Form and intent for one hand-labelled video, with where each value came from."""
    main = (main or "").strip()
    sec = (secondary or "").strip() if isinstance(secondary, str) else ""
    form, form_src = FORM_OF.get(main), "main"
    if form is None and FORM_OF.get(sec):
        form, form_src = FORM_OF[sec], "secondary"
    intent, strength = INTENT_OF.get(main, (None, None))
    return {"form": form, "form_src": form_src if form else None,
            "intent": intent, "intent_strength": strength}
