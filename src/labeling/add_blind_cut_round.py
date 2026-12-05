"""Mark a second, blind cut-count round in the annotation sheet (kiem_tra_cat = "x2").

Run from the project root, with the annotation server STOPPED:
    python -m src.labeling.add_blind_cut_round

Why: the first round (#1-#40, "x") was partly counted past 15 s, and the review
of disagreements was done while seeing the machine's cuts (anchoring). Round 2
is counted blind with the +1 button locked after 15 s, and every tap time is
recorded, so precision/recall can be measured without anchoring.

Selection: rows not yet labelled, stratified by the machine count in the first
15 s (N_EACH with >= 3 cuts, N_EACH with < 3), seed 42. The annotator never sees
which stratum a video is in. Metrics in the report are unweighted.
Refuses to run if any "x2" row already exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.extract.common import INTERIM, SEED
from src.labeling.validate_cuts import MIN_CUTS, SHEET, WINDOW_S

N_EACH = 10
FIRST_STT = 41


def main() -> None:
    d = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if (d["kiem_tra_cat"] == "x2").any():
        raise SystemExit("Đã có vòng 2 (x2) - không chọn lại.")
    cand = d[(d["stt"].astype(int) >= FIRST_STT) & (d["kiem_tra_cat"] == "") & (d["dang_chinh"] == "")].copy()
    auto = []
    for pid in cand["pid"]:
        z = np.load(INTERIM / "visual" / f"{pid}.npz")
        auto.append(int((z["cuts"] < min(WINDOW_S, float(z["duration"]))).sum()))
    cand["auto"] = auto
    hi = cand[cand["auto"] >= MIN_CUTS].sample(N_EACH, random_state=SEED)
    lo = cand[cand["auto"] < MIN_CUTS].sample(N_EACH, random_state=SEED)
    pick = pd.concat([hi, lo]).index
    d.loc[pick, "kiem_tra_cat"] = "x2"
    d.to_csv(SHEET, index=False, encoding="utf-8-sig")
    print(f"Vòng 2: {len(pick)} video (>= {MIN_CUTS} cắt máy: {len(hi)}, < {MIN_CUTS}: {len(lo)}). "
          f"stt: {sorted(d.loc[pick, 'stt'].astype(int).tolist())}")


if __name__ == "__main__":
    main()
