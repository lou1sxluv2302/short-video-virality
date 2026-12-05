"""Video-type classification with a vision-language model, scored against the hand labels.

Run from the project root:
    python -m src.labeling.vlm_classify run --backend qwen --model Qwen/Qwen3-VL-2B-Instruct
    python -m src.labeling.vlm_classify run --backend qwen --model Qwen/Qwen3-VL-4B-Instruct --bits 4
    python -m src.labeling.vlm_classify run --backend claude --model claude-haiku-5-5 --dry-run
    python -m src.labeling.vlm_classify run --backend claude --model claude-haiku-5-5
    python -m src.labeling.vlm_classify evaluate          # -> reports/p1_video_type_vlm.md

Both backends get the same input and prompt:
  * 8 frames (evenly spaced), the caption, the ASR transcript, on-screen text (OCR)
    and a few measured facts (duration, cuts in the first 15 s, share of speech);
  * the annotation guide's definitions and tie-break rules;
  * 11 yes/no attribute questions plus the direct label.
Two predictions are scored: the model's direct label and a label derived from the
attributes with the guide's rules (rule_label), which helps small models.
No SMP ids, popularity or follower counts are put in the prompt.

`run` defaults to the 150 hand-labelled videos (--all = every train post) and is
resumable: results are appended to data/labels/vlm/<backend>__<model>.jsonl.
--dry-run (claude) builds one request and prints its size without calling the API.
The claude backend needs Anthropic API credentials (ANTHROPIC_API_KEY or `ant auth login`)
and sends frames and text of SMP videos to the API - only run it once that is approved.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.extract.common import (DATASET, INTERIM, LABELS, RAW, REVIEW_STATE, ROOT, SHEET, VLM_SUFFIX, duration_cap, load_stage,
                                md_table, sample_frames, sample_posts, video_file)
from src.labeling.video_type_groups import (FINE_LABELS, FORM_VI, FORMS, GROUPS, INTENT_VI, INTENTS,
                                             hand_axes, to_group)

OUT_DIR = LABELS / "vlm"
REPORT = ROOT / "reports" / "p1_video_type_vlm.md"
MAX_ASR, MAX_OCR, MAX_CAPTION = 1500, 600, 500   # characters
WINDOW_S = 15.0
# v1: first run (talking also counted on-screen text as narration - not in the guide)
# v2: talking/narration = spoken words only, as in annotation/labeling_guide.md
# v3: two axes - form (5 groups) and intent (4 groups), PLAN.md step 1
# v4: + binary "edited_to_music" (H2 moderator, PLAN.md 1.1); one frame per detected shot;
#     measured facts over the whole video (cuts, cut rate, shot length, beat strength)
# v5: edited_to_music - a reused trending sound (even with speech) counts as music; only the
#     creator's own narration explaining the footage counts as narration (Long, 2026-12-02, video #101);
#     a short spoken intro before a music edit still counts (Long, 2026-12-02, video #87)
# v6: = v5 + "short spoken intro then music edit still counts" (the v5 150-video run predates this rule)
PROMPT_VERSION = "v6"
LABEL_ALIASES = {"lip_syncing": "lipsync", "lip-sync": "lipsync", "lip_sync": "lipsync", "dancing": "dance",
                 "talking_head": "talking", "transformation": "transform", "before_after": "transform"}

ATTRIBUTES = {
    "narration_main": "Spoken words (a person talking to camera or a voice-over) carry the main message. "
                      "On-screen text or song lyrics alone do not count.",
    "shows_steps": "The video shows the steps of making something or doing a job.",
    "presents_finished_item": "The main purpose is to show a finished product, service, shop, restaurant, vehicle or place.",
    "staged_acting": "People act out a scripted or staged scene (skit, POV, prank).",
    "dancing": "Dancing or choreography is the main content.",
    "lip_syncing": "Someone mouths along to existing audio (a song or a trending sound).",
    "before_after": "There is a clear before state and after state (makeover, reveal, transformation).",
    "multi_scene_music_edit": "At least 3 different scenes or clips are edited together to music, without main narration.",
    "candid_real_moment": "A real, unstaged moment caught on camera (pets, children, a surprise).",
    "sensory_satisfying_focus": "The focus is satisfying sounds or textures (ASMR, oddly satisfying).",
    "screen_game_or_text_only": "A screen recording, a video game clip, or text/slides without real footage.",
}

GUIDE = """You label short TikTok videos by FORMAT (how the video is made and told), not by topic.
Choose exactly one main label from:
- montage: the edit makes the video. 3+ different scenes edited to music, music is the backbone, no main narration; the content is a mood or a general theme. Test: reordering the scenes keeps a similar meaning. Not montage: narration (talking), a specific product or place (showcase), steps (process), before-after (transform), dancing (dance).
- dance: dancing or choreography is the main content.
- talking: SPOKEN words (a person on camera or a voice-over) carry the main content: opinions, reviews with narration, tutorials with spoken explanation, news, storytime. On-screen text, captions or song lyrics alone do not make a video "talking"; judge such videos by what the footage shows.
- transform: a clear before and after; the result is the highlight (makeover, cleaning, haircut, car build, reveal).
- skit: a scripted, acted scene with characters (POV, comedy sketch, staged prank).
- asmr: the focus is satisfying sounds or actions (soap cutting, slime, eating sounds, pressure washing).
- moment: ONE real, unstaged event caught on camera, few or no cuts (pets, children, real reactions, surprises). Test: it would have happened without a camera.
- lipsync: someone mouths along to existing audio or acts to a trending sound.
- showcase: shows a FINISHED product, service, shop, restaurant or place, usually with music or text and no main narration.
- process: shows the STEPS of making something or doing a job (cooking, making drinks, lash or dental work, planting, repairs) without explanatory narration.
- other: none of the above (screen recording, game clip, text slideshow).
Tie-break rules:
- montage vs transform: if the before/after result is the point -> transform.
- skit vs lipsync: mouthing existing dialogue -> lipsync.
- talking vs montage: if muting the narration would lose the main content -> talking.
- dance vs lipsync: if dancing is the main part -> dance.
- montage that is not on the beat is still montage.
- moment vs skit: staged or scripted -> skit.
- montage vs moment: one event with few cuts -> moment; 3+ moments edited to music -> montage.
- talking vs asmr (e.g. cooking): explanatory narration -> talking; only action sounds -> asmr.
- showcase vs talking: narration carries the content -> talking; only music or text -> showcase.
- showcase vs process: finished item -> showcase; the steps of making it -> process.
- process vs asmr: the method or skill is the focus -> process; the sound or sensation is the focus -> asmr.
- process vs transform: the before/after result is the highlight -> transform.
- showcase vs montage: a specific product or place -> showcase, even when edited to music.
Secondary label: only if the video clearly mixes two formats, otherwise "none".
Confidence: 3 = anyone would agree, 2 = leaning clearly but with elements of another format, 1 = a guess.

Then give two broader labels on separate axes.
FORM (how the video is made, what you see and hear; ignore what it is selling or why it was posted):
- talk: spoken words (on camera or voice-over) carry the main content.
- hands_on: hands doing a task, the steps of making or fixing something, or satisfying actions/sounds (process, ASMR).
- performance: people perform for the camera: dancing, lip-syncing, acting a skit or POV.
- music_edit: several shots or images edited together to music without main narration (montage, slideshow, before/after or transition edits). A product or place edited this way is still music_edit.
- capture: one real scene recorded with few cuts and no main narration, or a screen recording, game clip or text-only video.
INTENT (what the video is for, judged from the account, caption and content):
- promote: sells or advertises a product, service, business, shop, clinic or place.
- inform: teaches, explains, gives tips, news or reviews.
- entertain: humor, performance, trends, art, mood or spectacle, without selling.
- personal: everyday life or personal moments of a private person (daily vlog, family, pets, friends).
FORM and INTENT are independent: a dentist talking about teeth whitening offers is talk + promote; a product shown in quick cuts to music is music_edit + promote.

Finally answer EDITED_TO_MUSIC (true/false), independent of the labels above:
true = the video is made of 3 or more different shots or images joined by cuts or transitions, AND music is the backbone of the soundtrack (no main narration carries the content).
- Any topic counts: products, places, food, before/after, fast process clips, sports highlights, film clips.
- The cuts do NOT need to land on the beat; only ask whether the video is an edit laid over music.
- A reused trending sound counts as music even when it contains speech or a voice-over (e.g. a viral spoken line or story laid under many different videos): if the voice does not describe what is on screen and could sit under any video, it is the soundtrack.
- A short spoken intro or hook (a few seconds) followed by a music edit for most of the video still counts as true: judge the part that fills most of the video.
false = one continuous shot or very few cuts; or the creator's own narration/talking explains what is shown and carries the content; or the sound is mainly live sound (real-life audio, ASMR); or a single-shot dance or lip-sync.
Use the measured cut count and beat strength as evidence, but trust what the frames and transcript show when they disagree (the cut detector can miss soft transitions and count flashes).
edited_to_music_confidence: 3 = clear, 2 = leaning, 1 = a guess."""

JSON_HINT = ('Answer with JSON only, exactly these keys: {"attributes": {' +
             ", ".join(f'"{k}": true/false' for k in ATTRIBUTES) +
             '}, "main_label": one of ' + "/".join(FINE_LABELS) +
             ', "form": one of ' + "/".join(FORMS) + ', "intent": one of ' + "/".join(INTENTS) +
             ', "edited_to_music": true/false, "edited_to_music_confidence": 1/2/3' +
             ', "secondary_label": one of the labels or "none", "confidence": 1/2/3, '
             '"reason": "one short sentence"}')

SCHEMA = {
    "type": "object",
    "properties": {
        "attributes": {"type": "object", "properties": {k: {"type": "boolean"} for k in ATTRIBUTES},
                       "required": list(ATTRIBUTES), "additionalProperties": False},
        "main_label": {"type": "string", "enum": FINE_LABELS},
        "secondary_label": {"type": "string", "enum": [*FINE_LABELS, "none"]},
        "form": {"type": "string", "enum": FORMS},
        "intent": {"type": "string", "enum": INTENTS},
        "edited_to_music": {"type": "boolean"},
        "edited_to_music_confidence": {"type": "integer", "enum": [1, 2, 3]},
        "confidence": {"type": "integer", "enum": [1, 2, 3]},
        "reason": {"type": "string"},
    },
    "required": ["attributes", "main_label", "secondary_label", "form", "intent", "edited_to_music",
                 "edited_to_music_confidence", "confidence", "reason"],
    "additionalProperties": False,
}


def rule_label(a: dict) -> str:
    """Map yes/no attributes to a fine label, following the guide's tie-break order."""
    if a.get("dancing"):
        return "dance"
    if a.get("lip_syncing"):
        return "lipsync"
    if a.get("before_after"):
        return "transform"
    if a.get("staged_acting"):
        return "skit"
    if a.get("narration_main"):
        return "talking"
    if a.get("shows_steps"):
        return "asmr" if a.get("sensory_satisfying_focus") else "process"
    if a.get("sensory_satisfying_focus"):
        return "asmr"
    if a.get("presents_finished_item"):
        return "showcase"
    if a.get("multi_scene_music_edit"):
        return "montage"
    if a.get("candid_real_moment"):
        return "moment"
    return "other"


# ------------------------------------------------------------------------- inputs
def load_context(pids: set[str]) -> pd.DataFrame:
    def stage(name, cols):
        d = load_stage(name)
        return d[d["pid"].isin(pids)][["pid", *cols]]
    ctx = stage("text_meta", ["caption_text"])
    for name, cols in [("asr", ["asr_text", "speech_ratio"]), ("ocr", ["ocr_text"]),
                       ("visual", ["duration_s", "n_cuts", "cut_rate", "shot_len_median"]),
                       ("audio", ["tempo_strength", "is_silent"])]:
        ctx = ctx.merge(stage(name, cols), on="pid", how="left")
    return ctx


def cuts_in_window(pid: str) -> int | None:
    f = INTERIM / "visual" / f"{pid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return int((z["cuts"] < min(WINDOW_S, float(z["duration"]))).sum())


def user_text(row: dict) -> str:
    def clip(v, n):
        s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        return (s[:n] + " ...") if len(s) > n else (s or "(none)")
    cuts = cuts_in_window(row["pid"])
    def num(k):
        v = row.get(k)
        return None if v is None or pd.isna(v) else float(v)
    facts = [f"duration {num('duration_s'):.0f} s" if num("duration_s") is not None else None,
             f"{int(num('n_cuts'))} cuts in the whole video ({cuts} in the first 15 s; automatic detector)"
             if num("n_cuts") is not None and cuts is not None else None,
             f"median shot length {num('shot_len_median'):.1f} s" if num("shot_len_median") is not None else None,
             f"voice activity in {num('speech_ratio'):.0%} of the audio (speech or singing)"
             if num("speech_ratio") is not None else None,
             "the audio is silent" if str(row.get("is_silent")) == "True" else
             (f"regular beat strength {num('tempo_strength'):.2f} (0-1; music with a clear beat is usually "
              "above 0.3, speech or live sound below 0.15)" if num("tempo_strength") is not None else None)]
    return ("The images are 8 frames in time order, one from the middle of each detected shot "
            "(evenly spread when there are fewer shots than frames).\n"
            f"Measured facts: {'; '.join(f for f in facts if f)}.\n"
            f"Caption and hashtags: {clip(row.get('caption_text'), MAX_CAPTION)}\n"
            f"Speech transcript: {clip(row.get('asr_text'), MAX_ASR)}\n"
            f"On-screen text: {clip(row.get('ocr_text'), MAX_OCR)}")


def shot_times(pid: str, n: int = 8) -> list[float] | None:
    """Midpoints of detected shots (n spread evenly over the shots if there are more);
    topped up with evenly spaced times when there are fewer than n shots."""
    f = INTERIM / "visual" / f"{pid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    dur = float(z["duration"])
    if not dur > 0:
        return None
    edges = np.concatenate([[0.0], np.sort(z["cuts"][(z["cuts"] > 0) & (z["cuts"] < dur)]), [dur]])
    mids = (edges[:-1] + edges[1:]) / 2
    if len(mids) >= n:
        return [float(mids[i]) for i in np.linspace(0, len(mids) - 1, n).round().astype(int)]
    extra = [(i + 0.5) * dur / n for i in range(n)]
    extra = [t for t in extra if np.min(np.abs(mids - t)) > 0.3][: n - len(mids)]
    return sorted([*map(float, mids), *extra])


def frames_at(path: Path, times: list[float]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        out = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, fr = cap.read()
            if ok:
                out.append(fr)
    finally:
        cap.release()
    return out


def frames_rgb(video_path: str, longest: int, pid: str | None = None) -> list[np.ndarray]:
    out = []
    times = shot_times(pid) if pid else None
    raw = frames_at(video_file(video_path), times) if times else []
    if len(raw) < 4:
        raw = sample_frames(video_file(video_path))
    for f in raw:
        h, w = f.shape[:2]
        s = longest / max(h, w)
        if s < 1:
            f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in output")
    raw = m.group(0)
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:   # small models: trailing commas, missing commas between lines
        fixed = re.sub(r",\s*([}\]])", r"\1", raw)
        fixed = re.sub(r'(true|false|\d|")\s*\n(\s*")', r"\1,\n\2", fixed)
        d = json.loads(fixed)
    for k in ("main_label", "secondary_label"):
        v = str(d.get(k, "")).strip().lower()
        d[k] = LABEL_ALIASES.get(v, v)
    if d.get("main_label") not in FINE_LABELS:
        raise ValueError(f"bad main_label {d.get('main_label')!r}")
    for k, allowed in (("form", FORMS), ("intent", INTENTS)):
        v = str(d.get(k, "")).strip().lower().replace("-", "_").replace(" ", "_")
        if v not in allowed:
            raise ValueError(f"bad {k} {d.get(k)!r}")
        d[k] = v
    etm = d.get("edited_to_music")
    if isinstance(etm, str):
        etm = etm.strip().lower() in ("true", "yes", "1")
    if not isinstance(etm, bool):
        raise ValueError(f"bad edited_to_music {d.get('edited_to_music')!r}")
    d["edited_to_music"] = etm
    return d


# ----------------------------------------------------------------------- backends
def load_env_key() -> None:
    """If ANTHROPIC_API_KEY is not in the environment, read it from
    %USERPROFILE%/.secrets/anthropic.env (outside the repo, so it can never be committed).
    The key is never printed or logged."""
    import os
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    env = Path.home() / ".secrets" / "anthropic.env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8-sig").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() == "ANTHROPIC_API_KEY" and v.strip():
            os.environ["ANTHROPIC_API_KEY"] = v.strip().strip('"').strip("'")
            return


class ClaudeBackend:
    LONGEST = 512

    def __init__(self, model: str, dry_run: bool):
        self.model, self.dry_run = model, dry_run
        if not dry_run:
            import anthropic
            load_env_key()
            self.client = anthropic.Anthropic()

    def request(self, row: dict) -> dict:
        content = []
        for img in frames_rgb(row["video_path"], self.LONGEST, row["pid"]):
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.standard_b64encode(buf.tobytes()).decode()}})
        content.append({"type": "text", "text": user_text(row)})
        return {"model": self.model, "max_tokens": 4000,
                "system": [{"type": "text", "text": GUIDE, "cache_control": {"type": "ephemeral"}}],
                "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                "messages": [{"role": "user", "content": content}]}

    def predict(self, row: dict) -> dict:
        import anthropic
        req = self.request(row)
        try:
            r = self.client.messages.create(**req)
        except anthropic.BadRequestError as e:
            raise ValueError(f"bad request: {e.message}") from e
        if r.stop_reason == "refusal":
            cat = r.stop_details.category if r.stop_details else None
            raise ValueError(f"refusal ({cat})")
        if r.stop_reason == "max_tokens":
            raise ValueError("max_tokens reached")
        text = next(b.text for b in r.content if b.type == "text")
        d = parse_json(text)
        d["usage"] = {"input": r.usage.input_tokens, "output": r.usage.output_tokens,
                      "cache_read": r.usage.cache_read_input_tokens or 0,
                      "cache_write": r.usage.cache_creation_input_tokens or 0}
        return d


class QwenBackend:
    LONGEST = 448   # bounds image tokens so 8 frames fit in 8 GB VRAM

    def __init__(self, model: str, bits: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
        if bits == 4:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(model, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model)

    def predict(self, row: dict) -> dict:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames_rgb(row["video_path"], self.LONGEST, row["pid"])]
        msgs = [{"role": "system", "content": [{"type": "text", "text": GUIDE}]},
                {"role": "user", "content": [*({"type": "image", "image": im} for im in imgs),
                                             {"type": "text", "text": user_text(row) + "\n\n" + JSON_HINT}]}]
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=400, do_sample=False)
        text = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        d = parse_json(text)
        d["usage"] = {"input": int(inp["input_ids"].shape[1]), "output": int(out.shape[1] - inp["input_ids"].shape[1])}
        return d


# ----------------------------------------------------------------------------- run
def out_path(backend: str, model: str) -> Path:
    # SMP keeps its original file names; other datasets get their own file (never mixed with SMP results)
    return OUT_DIR / f"{backend}__{model.replace('/', '_')}__{PROMPT_VERSION}{VLM_SUFFIX}.jsonl"


def tiktok_frame_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """Self-collected TikTok: only posts in the sampling frame that have real video
    (drops missing files, photo-mode posts saved as audio, and early pilot draws over the duration cap)."""
    acc = pd.read_csv(RAW / "accounts.csv", dtype=str).fillna("").set_index("handle")
    cap = duration_cap(posts["handle"].map(acc["long_topic"]))
    dur = pd.to_numeric(posts["meta_duration_s"], errors="coerce")
    keep = ~posts["is_missing"] & ~posts["is_photo_post"] & dur.notna() & (dur <= cap)
    print(f"tiktok frame: {int(keep.sum())} of {len(posts)} posts (missing {int(posts['is_missing'].sum())}, "
          f"photo/audio-only {int(posts['is_photo_post'].sum())}, over duration cap {int((dur > cap).sum())})")
    return posts[keep]


def preflight(rows: pd.DataFrame) -> None:
    """Build every request locally (no API call) and report what would be sent."""
    b = ClaudeBackend("dry-run", dry_run=True)
    stats = []
    for r in rows.to_dict("records"):
        req = b.request(r)
        c = req["messages"][0]["content"]
        text = c[-1]["text"]
        stats.append({"pid": r["pid"], "images": sum(x["type"] == "image" for x in c),
                      "no_caption": "Caption and hashtags: (none)" in text,
                      "no_asr": "Speech transcript: (none)" in text, "no_ocr": "On-screen text: (none)" in text,
                      "no_facts": "Measured facts: ." in text,
                      "missing_ctx": pd.isna(r.get("duration_s")) or pd.isna(r.get("caption_text"))})
    d = pd.DataFrame(stats)
    print(f"preflight: {len(d)} requests; images per request {d['images'].value_counts().sort_index().to_dict()}")
    print("share without caption %.2f, transcript %.2f, on-screen text %.2f; without measured facts %d; "
          "missing extracted context %d" % (d["no_caption"].mean(), d["no_asr"].mean(), d["no_ocr"].mean(),
                                             int(d["no_facts"].sum()), int(d["missing_ctx"].sum())))
    bad = d[(d["images"] < 4) | d["no_facts"] | d["missing_ctx"]]
    if len(bad):
        print(f"!! {len(bad)} requests look incomplete (first: {bad['pid'].head(10).tolist()}) - fix before any API call")


def run(a) -> None:
    posts = sample_posts(None)
    if a.h2_sample and a.holdout_cuts:
        raise SystemExit("--h2-sample and --holdout-cuts are exclusive")
    if a.h2_sample or a.holdout_cuts:  # dev (H2 sample, PLAN.md 1.1) or holdout (p3_final_plan.md 4) posts with >= 3 cuts
        from src.labeling.expected_label import SPLIT_FILE
        part = "holdout" if a.holdout_cuts else "dev"
        sp = pd.read_parquet(SPLIT_FILE, columns=["pid", "split"]).merge(   # split + cuts only, no outcome columns
            load_stage("av_sync")[["pid", "has_cuts"]], on="pid")
        posts = posts[posts["pid"].isin(sp.loc[(sp["split"] == part) & (sp["has_cuts"] == True), "pid"])]
    elif DATASET == "tiktok_self":
        posts = tiktok_frame_posts(posts)   # every in-frame post (the 150-video SMP sheet does not apply)
    elif not a.all:
        sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        posts = posts[posts["pid"].isin(sheet["pid"])]
    posts = posts[[video_file(p).exists() for p in posts["video_path"]]]
    rows = posts[["pid", "video_path"]].merge(load_context(set(posts["pid"])), on="pid", how="left")
    if a.limit:
        rows = rows.head(a.limit)
    path = out_path(a.backend, a.model)
    done = set()
    if path.exists():
        done = {json.loads(x)["pid"] for x in path.read_text(encoding="utf-8").split("\n")
                if x and "error" not in json.loads(x)}
    todo = [r for r in rows.to_dict("records") if r["pid"] not in done]
    print(f"[{a.backend} {a.model}] {len(todo)} to do ({len(done)} done)", flush=True)

    if a.preflight:
        preflight(pd.DataFrame(todo)); return

    if a.backend == "claude" and a.dry_run:
        b = ClaudeBackend(a.model, dry_run=True)
        req = b.request(todo[0])
        imgs = [c for c in req["messages"][0]["content"] if c["type"] == "image"]
        text = req["messages"][0]["content"][-1]["text"]
        print(f"dry-run: {len(imgs)} images, {sum(len(c['source']['data']) for c in imgs) / 1e3:.0f} KB base64, "
              f"system {len(GUIDE)} chars, user text {len(text)} chars. No API call made.")
        print("--- user text ---\n" + text)
        return

    lock = ROOT / "logs" / f"vlm_classify_{path.stem}.lock"   # never two runs writing the same file
    try:
        lock.parent.mkdir(exist_ok=True)
        lock.open("x").close()
    except FileExistsError:
        raise SystemExit(f"lock {lock} exists - another run is writing {path.name} (delete the lock if it is stale)")
    try:
        _run_todo(a, todo, path)
    finally:
        lock.unlink(missing_ok=True)


def _run_todo(a, todo: list[dict], path: Path) -> None:
    backend = ClaudeBackend(a.model, False) if a.backend == "claude" else QwenBackend(a.model, a.bits)
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(r):
        t0 = time.time()
        try:
            d = backend.predict(r)
            d["rule_label"] = rule_label(d.get("attributes", {}))
            return {"pid": r["pid"], **d, "model": a.model, "prompt_version": PROMPT_VERSION,
                    "seconds": round(time.time() - t0, 2)}
        except Exception as e:  # keep going; failed videos are retried on the next run
            return {"pid": r["pid"], "error": f"{type(e).__name__}: {e}"[:300], "seconds": round(time.time() - t0, 2)}

    n_ok = n_err = 0
    with path.open("a", encoding="utf-8") as fh:
        if a.backend == "claude":
            with ThreadPoolExecutor(a.workers) as ex:
                for res in (f.result() for f in as_completed([ex.submit(one, r) for r in todo])):
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
                    n_ok, n_err = n_ok + ("error" not in res), n_err + ("error" in res)
                    if (n_ok + n_err) % 10 == 0:
                        print(f"  {n_ok + n_err}/{len(todo)} (errors {n_err})", flush=True)
        else:
            for r in todo:
                res = one(r)
                fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
                n_ok, n_err = n_ok + ("error" not in res), n_err + ("error" in res)
                if (n_ok + n_err) % 10 == 0:
                    print(f"  {n_ok + n_err}/{len(todo)} (errors {n_err}, last {res['seconds']} s)", flush=True)
    print(f"done: {n_ok} ok, {n_err} errors -> {path}")


# ------------------------------------------------------------------------ evaluate
def evaluate() -> None:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sheet = sheet[sheet["dang_chinh"] != ""][["pid", "dang_chinh", "do_chac_chan"]]
    files = sorted(OUT_DIR.glob("*.jsonl")) if OUT_DIR.exists() else []
    old_files = [f for f in files if not f.stem.endswith(("__v3", "__v4", "__v5", "__v6"))]
    L = ["# P1 - Phân loại dạng video bằng VLM", "",
         f"Ngày tạo: {date.today():%Y-%m-%d}. Sinh tự động bởi `python -m src.labeling.vlm_classify evaluate`, "
         "không sửa tay. Powered by SMP Challenge.", "",
         f"So với {len(sheet)} nhãn tay, ở mức 8 nhóm phân tích (`video_type_groups.py`) và 11 dạng chi tiết. "
         "\"Trực tiếp\" = nhãn model chọn; \"theo quy tắc\" = suy ra từ 11 câu hỏi có/không bằng quy tắc của hướng dẫn. "
         "Mốc so sánh: CLIP/có học ở `reports/p1_video_type_auto.md` (κ nhóm cao nhất 0,33).", ""]
    rows, best = [], None
    for f in old_files:
        recs = {}
        for line in f.read_text(encoding="utf-8").split("\n"):
            if line:
                r = json.loads(line)
                if "error" not in r or r["pid"] not in recs:
                    recs[r["pid"]] = r          # a later success replaces an earlier error
        p = pd.DataFrame(recs.values())
        d = sheet.merge(p, on="pid", how="inner")
        ok = d[d.get("error").isna()] if "error" in d else d
        n_err = len(d) - len(ok)
        if ok.empty:
            rows.append([f.stem, len(d), n_err, *["n/a"] * 6]); continue
        yg = ok["dang_chinh"].map(to_group).to_numpy()
        for kind, col in [("trực tiếp", "main_label"), ("theo quy tắc", "rule_label")]:
            pg = ok[col].map(to_group).to_numpy()
            kg = cohen_kappa_score(yg, pg)
            kf = cohen_kappa_score(ok["dang_chinh"], ok[col])
            rows.append([f.stem, len(ok), n_err, kind, f"{kg:.2f}", f"{accuracy_score(yg, pg):.2f}",
                         f"{f1_score(yg, pg, average='macro', labels=GROUPS, zero_division=0):.2f}", f"{kf:.2f}",
                         f"{ok['seconds'].median():.1f}"])
            if best is None or kg > best[0]:
                best = (kg, f"{f.stem} ({kind})", yg, pg, ok)
    L += ["## 1. Kết quả", ""]
    L += md_table(["Model", "n hợp lệ", "Lỗi", "Nhãn", "κ nhóm", "Accuracy nhóm", "Macro-F1 nhóm", "κ chi tiết",
                   "Giây/video (trung vị)"], rows) if rows else ["Chưa có kết quả.", ""]
    if best:
        kg, name, yg, pg, ok = best
        L += [f"## 2. Chi tiết tốt nhất: {name}", ""]
        rec = recall_score(yg, pg, labels=GROUPS, average=None, zero_division=0)
        L += md_table(["Nhóm", "n", "Recall"], [[g, int((yg == g).sum()), f"{r:.2f}"] for g, r in zip(GROUPS, rec)])
        L += ["Ma trận nhầm lẫn (hàng = nhãn tay, cột = model):", ""]
        L += md_table(["", *GROUPS], [[g, *map(int, row)] for g, row in zip(GROUPS, confusion_matrix(yg, pg, labels=GROUPS))])
        sure = ok["do_chac_chan"].isin(["2", "3"]).to_numpy()
        L += [f"κ nhóm trên video tay chắc chắn 2-3 (n = {int(sure.sum())}): "
              f"{cohen_kappa_score(yg[sure], pg[sure]):.2f}.", ""]
    L += two_axis_section([f for f in files if f.stem.endswith(("__v3", "__v4", "__v5", "__v6"))])
    L += music_section([f for f in files if f.stem.endswith(("__v4", "__v5", "__v6"))])
    L += ["## Hạn chế", "",
          "- Nhãn tay do một người gán; κ model-người bị chặn trên bởi độ nhất quán của người gán (chưa đo).",
          "- Model chỉ thấy 8 frame tĩnh, không thấy chuyển động và nhịp dựng; số cắt được đưa vào dạng chữ.",
          "- Kết quả API có thể đổi khi model được cập nhật; file kết quả ghi lại tên model đã dùng.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def load_results(f: Path) -> pd.DataFrame:
    recs = {}
    for line in f.read_text(encoding="utf-8").split("\n"):
        if line:
            r = json.loads(line)
            if "error" not in r or r["pid"] not in recs:
                recs[r["pid"]] = r
    p = pd.DataFrame(recs.values())
    return p[p["error"].isna()] if "error" in p else p


def two_axis_section(files: list[Path]) -> list[str]:
    """v3: form (5) and intent (4) vs hand labels mapped by video_type_groups.hand_axes."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    if not files:
        return []
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sheet = sheet[sheet["dang_chinh"] != ""]
    hand = pd.concat([sheet[["pid", "do_chac_chan"]].reset_index(drop=True),
                      pd.DataFrame([hand_axes(m, s) for m, s in zip(sheet["dang_chinh"], sheet["dang_phu"])])],
                     axis=1).rename(columns={"form": "form_hand", "intent": "intent_hand"})
    L = ["## Hai trục (prompt v3): hình thức và ý định", "",
         "Nhãn tay của hai trục **suy từ nhãn chi tiết cũ** (`video_type_groups.hand_axes`), không gán lại. "
         "Hình thức: showcase lấy theo dạng phụ nếu dạng phụ là một hình thức, nếu không thì loại khỏi phép so. "
         "Ý định: \"chắc\" = suy thẳng từ nhãn (showcase → quảng bá; dance/skit/lipsync → giải trí; moment → cá nhân); "
         "\"yếu\" = talking → thông tin (cách đọc đa số); process, montage, transform, asmr, other không suy được. "
         "Vì vậy κ ý định chỉ đo trên phần suy được và thiên về các nhóm dễ.", ""]
    rows, preds = [], {}
    for f in files:
        p = load_results(f)
        preds[f.stem] = p.set_index("pid")
        d = hand.merge(p[["pid", "form", "intent"]], on="pid", how="inner")
        fm = d[d["form_hand"].notna()]
        ist = d[d["intent_strength"] == "strong"]
        iall = d[d["intent_hand"].notna()]
        rows.append([f.stem, len(d),
                     f"{cohen_kappa_score(fm['form_hand'], fm['form']):.2f} (n={len(fm)})",
                     f"{(fm['form_hand'] == fm['form']).mean():.2f}",
                     f"{cohen_kappa_score(ist['intent_hand'], ist['intent']):.2f} (n={len(ist)})",
                     f"{cohen_kappa_score(iall['intent_hand'], iall['intent']):.2f} (n={len(iall)})"])
    L += md_table(["Model", "n", "κ hình thức", "Accuracy hình thức", "κ ý định (chắc)", "κ ý định (chắc + yếu)"], rows)
    names = list(preds)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = preds[names[i]], preds[names[j]]
            ids = a.index.intersection(b.index).intersection(hand["pid"])
            L += [f"Hai model {names[i]} và {names[j]} trên video gán tay (n = {len(ids)}): κ hình thức "
                  f"{cohen_kappa_score(a.loc[ids, 'form'], b.loc[ids, 'form']):.2f}, κ ý định "
                  f"{cohen_kappa_score(a.loc[ids, 'intent'], b.loc[ids, 'intent']):.2f}.", ""]
    for name, p in preds.items():
        d = hand.merge(p[["form", "intent"]].reset_index(), on="pid")
        fm = d[d["form_hand"].notna()]
        L += [f"Ma trận hình thức - {name} (hàng = tay, cột = model):", ""]
        L += md_table(["", *[FORM_VI[x] for x in FORMS]],
                      [[FORM_VI[g], *map(int, r)] for g, r in
                       zip(FORMS, confusion_matrix(fm["form_hand"], fm["form"], labels=FORMS))])
        L += [f"Phân bố của model trên {len(p)} video - hình thức: " +
              ", ".join(f"{FORM_VI[k]} {v}" for k, v in p["form"].value_counts().items()) +
              "; ý định: " + ", ".join(f"{INTENT_VI[k]} {v}" for k, v in p["intent"].value_counts().items()) + ".", ""]
    return L


def music_section(files: list[Path]) -> list[str]:
    """v4 binary edited_to_music vs the direct hand label (review_state.json -> "music")."""
    from sklearn.metrics import cohen_kappa_score
    if not files:
        return []
    state = json.loads(REVIEW_STATE.read_text(encoding="utf-8")) if REVIEW_STATE.exists() else {}
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    stt2pid = dict(zip(sheet["stt"], sheet["pid"]))
    hand = {stt2pid[k]: v.get("music") for k, v in state.get("music", {}).items() if k in stt2pid}
    L = ["## Dựng theo nhạc (có/không, prompt v4) - biến điều tiết của H2", "",
         f"Nhãn tay gán trực tiếp ở trang `/music` (có / không / không chắc); hiện có {len(hand)} video, "
         f"trong đó {sum(v == 'khong_chac' for v in hand.values())} \"không chắc\" (loại khỏi κ).", ""]
    rows, preds = [], {}
    for f in files:
        p = load_results(f).set_index("pid")
        preds[f.stem] = p
        ids = [k for k, v in hand.items() if v in ("co", "khong") and k in p.index]
        if len(ids) < 10:
            rows.append([f.stem, len(ids), "chưa đủ nhãn tay", "", ""]); continue
        y = np.array([hand[k] == "co" for k in ids]); m = p.loc[ids, "edited_to_music"].astype(bool).to_numpy()
        c3 = (p.loc[ids, "edited_to_music_confidence"] == 3).to_numpy()
        rows.append([f.stem, len(ids), f"{cohen_kappa_score(y, m):.2f}", f"{(y == m).mean():.2f}",
                     f"{cohen_kappa_score(y[c3], m[c3]):.2f} (n={int(c3.sum())})" if c3.sum() >= 10 else "n/a"])
    L += md_table(["Model", "n", "κ", "Accuracy", "κ khi model chắc (3)"], rows)
    names = list(preds)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = preds[names[i]], preds[names[j]]
            ids = a.index.intersection(b.index).intersection(sheet["pid"])
            L += [f"Hai model {names[i]} và {names[j]} (n = {len(ids)}): κ "
                  f"{cohen_kappa_score(a.loc[ids, 'edited_to_music'].astype(bool), b.loc[ids, 'edited_to_music'].astype(bool)):.2f}.", ""]
    for name, p in preds.items():
        L += [f"{name}: dựng theo nhạc = có ở {int(p['edited_to_music'].astype(bool).sum())}/{len(p)} video; "
              "độ tin cậy " + ", ".join(f"{k}: {v}" for k, v in p["edited_to_music_confidence"].value_counts().sort_index().items()) + ".", ""]
    v6 = next((n for n in preds if n == "claude__claude-haiku-5-5__v6"), None)
    if v6:
        from sklearn.metrics import roc_auc_score
        from src.labeling.music_score import hand_music, m_score
        s = m_score(preds[v6]).join(hand_music(), how="inner")
        L += ["### Điểm M của H2 (PLAN.md 1.1): M = (H + R) / 2", "",
              "H = điểm Haiku v6 trong [0, 1]; R = quy tắc đặc trưng (≥ 3 cắt, có âm thanh, không phải "
              "lời nói ≥ 50% kèm độ mạnh nhịp < 0,15). κ và accuracy tính với nhị phân = điểm > 0,5.", ""]
        rows = []
        for c in ("H", "R", "M"):
            b = (s[c] > 0.5).astype(int)
            rows.append([c, len(s), f"{roc_auc_score(s['hand'], s[c]):.3f}",
                         f"{cohen_kappa_score(s['hand'], b):.2f}", f"{(s['hand'] == b).mean():.2f}"])
        L += md_table(["Điểm", "n", "AUC", "κ", "Accuracy"], rows)
        L += ["Điều kiện dùng M (mục 1.1): κ câu hỏi có/không của Haiku v6 với nhãn tay ≥ 0,6 (bảng đầu mục này).", ""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["qwen", "claude"], required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--bits", type=int, choices=[4, 16], default=16, help="qwen only")
    r.add_argument("--all", action="store_true")
    r.add_argument("--h2-sample", action="store_true", help="only dev posts with >= 3 cuts (H2 sample)")
    r.add_argument("--holdout-cuts", action="store_true",
                   help="only holdout posts with >= 3 cuts (reports/p3_final_plan.md section 4)")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--workers", type=int, default=4, help="claude only: parallel requests")
    r.add_argument("--dry-run", action="store_true", help="claude only: build one request, no API call")
    r.add_argument("--preflight", action="store_true", help="build every request locally and report gaps; no API call")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else evaluate()


if __name__ == "__main__":
    main()
