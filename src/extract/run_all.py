"""Run every extractor in order. Safe to stop and rerun: finished videos are skipped.

  python -m src.extract.run_all --n 300    # P1 pilot (seed 42)
  python -m src.extract.run_all --all      # P2, every train video

Self-collected TikTok pilot (no download, separate output folders; see common.py):
  set SVV_DATASET=tiktok_self & python -m src.extract.run_all --all
Photo-mode posts (audio only) get text_meta, audio and ASR; video stages skip them.
Also runs beat_align / beat_hybrid for that dataset.
"""
from __future__ import annotations

import argparse
import gc

import torch
from huggingface_hub import hf_hub_download

from src.check_env import add_cuda_dlls
from src.extract import asr, audio, av_sync_features, beat_align, ocr, text_embed, text_meta, visual
from src.extract.common import (DATASET, FEATURES, RAW, REPO, REVISION, load_stage, pending,
                                run_stage, sample_posts, video_file)


def download(item: dict) -> dict:
    target = video_file(item["video_path"])
    if not target.exists():
        hf_hub_download(REPO, f"video_file/{item['video_path']}", repo_type="dataset",
                        revision=REVISION, local_dir=RAW)
    return {"bytes": target.stat().st_size}


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    size = ap.add_mutually_exclusive_group(required=True)
    size.add_argument("--n", type=int)
    size.add_argument("--all", action="store_true")
    size.add_argument("--pids", nargs="+", help="only these post ids (smoke tests)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    posts = sample_posts(args.n)  # --all / --pids: every post
    if args.pids:
        posts = posts[posts["pid"].isin(args.pids)].reset_index(drop=True)
    if DATASET == "smp":
        items = posts.to_dict("records")
        run_stage("download", items, download, workers=4)
    else:  # already downloaded by src.collect.tiktok_collect; never touch the network here
        FEATURES.mkdir(parents=True, exist_ok=True)
        posts.drop(columns="post_suggested_words").to_parquet(FEATURES / "posts.parquet", index=False)
        items = posts[~posts["is_missing"]].to_dict("records")
    items = [i for i in items if video_file(i["video_path"]).exists()]
    videos = [i for i in items if not i.get("is_photo_post", False)]  # SMP: every item

    run_stage("text_meta", items, text_meta.extract)
    visual._face_detector()  # fetch the model once, before the workers start
    run_stage("visual", videos, visual.extract, workers=args.workers)
    run_stage("audio", items, audio.extract, workers=args.workers)
    ready = set(load_stage("visual")["pid"]) & set(load_stage("audio")["pid"])
    synced = [i for i in videos if i["pid"] in ready]
    run_stage("av_sync", synced, av_sync_features.extract, workers=args.workers)
    if DATASET != "smp":  # SMP ran these separately (python -m src.extract.beat_align)
        run_stage("beat_align", synced, beat_align.extract, workers=args.workers)
        run_stage("beat_hybrid", synced, beat_align.extract_hybrid, workers=args.workers)

    # GPU stages: one model in VRAM at a time.
    add_cuda_dlls()
    if pending("asr", items):
        run_stage("asr", items, asr.load())
        free()
    by_group: dict[str, list[dict]] = {}
    for i in videos:
        by_group.setdefault(ocr.group_of(i["post_text_language"]), []).append(i)
    for group, part in by_group.items():
        if pending("ocr", part):
            print(f"OCR group: {group}", flush=True)
            run_stage("ocr", part, ocr.load(group))
            free()
    text_embed.run()


if __name__ == "__main__":
    main()
