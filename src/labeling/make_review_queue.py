"""Build the review queue for the annotation app -> annotation/review_queue.json (gitignored).

Run from the project root after validate_cuts:
    python -m src.labeling.make_review_queue [--max-stt 40]

Three task lists, each with a snapshot of the first-pass labels for the audit trail:
  type - rows labelled `other` or `moment` before showcase/process existed (2026-12-02)
  beat - rows with < 3 hand-counted cuts whose beat label still needs a decision
         (videos <= 15 s with `khong` are fixed automatically to `na` beforehand)
  cut  - rows where hand and automatic cut counts disagree strongly; the reviewer
         marks each automatic cut as real/false and adds missed cuts.
An existing queue is never overwritten (pass --force to rebuild).
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from src.extract.common import INTERIM, ROOT
from src.labeling.validate_cuts import DETAIL, MIN_CUTS, SHEET, WINDOW_S

QUEUE = ROOT / "annotation" / "review_queue.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-stt", type=int, default=40, help="only rows labelled under the old taxonomy")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if QUEUE.exists() and not args.force:
        raise SystemExit(f"{QUEUE} đã có - không ghi đè (dùng --force).")

    d = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d["stt_i"] = d["stt"].astype(int)
    d = d[d["stt_i"] <= args.max_stt]
    det = pd.read_csv(DETAIL)  # from validate_cuts, has duration and auto counts
    det["stt"] = det["stt"].astype(int)
    dur = dict(zip(det["stt"], det["duration_s"]))

    type_q = [{"stt": int(r.stt), "old_dang_chinh": r.dang_chinh, "old_dang_phu": r.dang_phu,
               "old_do_chac_chan": r.do_chac_chan, "ghi_chu": r.ghi_chu}
              for r in d.itertuples() if r.dang_chinh in ("other", "moment")]

    beat_q = []
    for r in d[d["kiem_tra_cat"].str.strip() == "x"].itertuples():
        manual = int(r.so_cat_15s_dau) if r.so_cat_15s_dau.strip().isdigit() else None
        if manual is None or manual >= MIN_CUTS or r.cat_theo_beat == "na":
            continue
        beat_q.append({"stt": int(r.stt), "manual": manual, "duration_s": round(float(dur.get(r.stt_i, np.nan)), 1),
                       "old_beat": r.cat_theo_beat, "ghi_chu": r.ghi_chu})

    big = det[np.abs(det["diff"]) > np.maximum(2, np.round(0.3 * det["manual"]))]
    cut_q = []
    for r in big.sort_values("stt").itertuples():
        z = np.load(INTERIM / "visual" / f"{r.pid}.npz")
        window = min(WINDOW_S, float(z["duration"]))
        cut_q.append({"stt": int(r.stt), "manual": int(r.manual), "auto": int(r.auto),
                      "duration_s": round(float(z["duration"]), 1), "window_s": round(window, 2),
                      "cuts": [round(float(t), 2) for t in z["cuts"] if t < window]})

    queue = {"created": f"{date.today():%Y-%m-%d}", "max_stt": args.max_stt,
             "type": type_q, "beat": beat_q, "cut": cut_q}
    QUEUE.write_text(json.dumps(queue, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{QUEUE}: type {len(type_q)}, beat {len(beat_q)}, cut {len(cut_q)}")


if __name__ == "__main__":
    main()
