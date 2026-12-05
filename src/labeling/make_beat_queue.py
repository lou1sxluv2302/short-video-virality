"""Queue for the /beat page: does the editing land on the beat? (validity check of beat_cut_R, 2026-12-03)

40 videos with M = 1 (certainly edited to music) from the H2 sample, none of them among the 150
hand-labelled videos: 20 from the top tercile of beat_cut_R and 20 from the bottom tercile, seed 42.
The page is blind (no R, M or stratum); the stratum is kept only in this file for scoring.

    python -m src.labeling.make_beat_queue      # writes annotation/beat_queue.json (refuses to overwrite)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.extract.common import BEAT_QUEUE as QUEUE, INTERIM, RESULTS, SEED, SHEET, sample_posts, video_file

N_PER_STRATUM = 20


def main() -> None:
    if QUEUE.exists():
        raise SystemExit(f"{QUEUE} đã có - không ghi đè (xoá tay nếu thật sự muốn tạo lại).")
    h = pd.read_parquet(RESULTS / "h2_sample.parquet")
    done = set(pd.read_csv(SHEET, dtype=str, encoding="utf-8-sig")["pid"])
    pool = h[(h["M"] == 1) & ~h["pid"].isin(done)].copy()
    lo, hi = pool["beat_cut_R"].quantile([1 / 3, 2 / 3])
    rng = np.random.default_rng(SEED)
    picks = []
    for name, part in [("high", pool[pool["beat_cut_R"] >= hi]), ("low", pool[pool["beat_cut_R"] <= lo])]:
        part = part.drop_duplicates("uid")  # one video per user
        idx = rng.choice(len(part), N_PER_STRATUM, replace=False)
        picks += [(name, r) for r in part.iloc[idx].itertuples()]
    order = rng.permutation(len(picks))
    paths = sample_posts(None).set_index("pid")["video_path"]
    items = []
    for n, k in enumerate(order, start=1):
        stratum, r = picks[k]
        z = np.load(INTERIM / "visual" / f"{r.pid}.npz")
        items.append({"id": n, "pid": r.pid, "file": str(video_file(paths[r.pid])), "stratum": stratum,
                      "beat_cut_R": round(float(r.beat_cut_R), 4), "duration": float(z["duration"]),
                      "cuts": [round(float(c), 3) for c in z["cuts"]]})
    QUEUE.write_text(json.dumps({"created": pd.Timestamp.now().isoformat(timespec="seconds"), "seed": SEED,
                                 "r_terciles": [round(float(lo), 4), round(float(hi), 4)], "items": items},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} videos -> {QUEUE}; R terciles {lo:.3f} / {hi:.3f}; pool {len(pool):,}")


if __name__ == "__main__":
    main()
