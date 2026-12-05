"""Create the manual annotation sheet -> annotation/annotation_sheet.csv (gitignored).

Run from the project root:  python -m src.labeling.make_annotation_sheet

The sheet is blind: it has no popularity, followers or automatic features.
An existing sheet is never overwritten, so finished labels cannot be lost.
"""
from __future__ import annotations

import pandas as pd

from src.extract.common import SEED, SHEET, sample_posts, video_file

PILOT_N, N_LABEL, N_CUT_CHECK = 300, 150, 40


def main() -> None:
    if SHEET.exists():
        print(f"{SHEET} already exists - not overwritten.")
        return
    posts = sample_posts(PILOT_N)
    posts = posts[[video_file(p).exists() for p in posts["video_path"]]]
    posts = posts.sample(min(N_LABEL, len(posts)), random_state=SEED).reset_index(drop=True)
    sheet = pd.DataFrame({
        "stt": range(1, len(posts) + 1),
        "pid": posts["pid"],
        "file": [str(video_file(p)) for p in posts["video_path"]],
        "dang_chinh": "", "dang_phu": "", "do_chac_chan": "",
        # Rows are in random order, so the first N_CUT_CHECK are a random subset.
        "kiem_tra_cat": ["x" if i < N_CUT_CHECK else "" for i in range(len(posts))],
        "so_cat_15s_dau": "", "cat_theo_beat": "", "ghi_chu": "",
    })
    sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")  # BOM: Excel shows Vietnamese correctly
    print(f"Wrote {SHEET}: {len(sheet)} videos, {(sheet.kiem_tra_cat == 'x').sum()} with cut check")


if __name__ == "__main__":
    main()
