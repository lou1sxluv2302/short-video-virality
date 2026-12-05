"""Text embeddings (caption, ASR, OCR) and ASR sentiment.

Stores the full 384-d embeddings. PCA must be fitted inside each training fold
(P3), never here, to avoid leakage. Empty text gives a null embedding.
"""
from __future__ import annotations

import gc

import numpy as np
import torch

from src.extract.common import FEATURES, load_stage

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
MIN_SENTIMENT_WORDS = 3
OUT = FEATURES / "text_embed.parquet"


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def sentiment(texts: list[str]) -> np.ndarray:
    """P(positive) - P(negative), NaN for very short text."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    out = np.full(len(texts), np.nan)
    idx = [i for i, t in enumerate(texts) if len(t.split()) >= MIN_SENTIMENT_WORDS]
    tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL).cuda().eval()
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    for start in range(0, len(idx), 16):
        part = idx[start:start + 16]
        enc = tok([texts[i] for i in part], truncation=True, max_length=512,
                  padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            prob = model(**enc).logits.softmax(-1).cpu().numpy()
        out[part] = prob[:, labels["positive"]] - prob[:, labels["negative"]]
    return out


def run() -> None:
    df = (load_stage("text_meta")[["pid", "caption_text"]]
          .merge(load_stage("asr")[["pid", "asr_text"]], on="pid", how="left")
          .merge(load_stage("ocr")[["pid", "ocr_text"]], on="pid", how="left"))
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device="cuda")
    out = df[["pid"]].copy()
    for name in ("caption", "asr", "ocr"):
        texts = df[f"{name}_text"].fillna("")
        mask = texts.str.strip() != ""
        vectors = iter(model.encode(texts[mask].tolist(), batch_size=64, normalize_embeddings=True))
        out[f"{name}_embedding"] = [next(vectors) if m else None for m in mask]
    del model
    free()
    out["asr_sentiment"] = sentiment(df["asr_text"].fillna("").tolist())
    free()
    tmp = OUT.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT)
    print(f"[text_embed] {len(out)} rows", flush=True)
