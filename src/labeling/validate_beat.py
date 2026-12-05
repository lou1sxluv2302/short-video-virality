"""A3 (PLAN.md): which beat measure agrees with Long's ears? Uses the /beat labels (review_state.json -> beatsync).

Positive control: if videos labelled "on beat" show cut phases piled up near one lag and a high
ba_excess, the pipeline can see beat editing when it exists, and its rarity elsewhere is real.
If not, the cut or beat detection is too coarse and H2 stays inconclusive on measurement grounds.

    python -m src.labeling.validate_beat        # -> reports/p3_beat_validation.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.extract.common import BEAT_QUEUE as QUEUE, REVIEW_STATE as STATE, ROOT, load_stage, md_table

REPORT = ROOT / "reports" / "p3_beat_validation.md"
LABEL_VI = {"co": "khớp beat", "mot_phan": "một phần", "khong": "không khớp", "khong_danh_gia": "không đánh giá được"}
MEASURES = [("beat_cut_R", "R cũ"), ("beat_cut_R_excess", "R_excess cũ"), ("beat_cut_p", "p cũ (thấp = khớp)"),
            ("ba_excess", "excess mới (beat)"), ("ba_R", "R mới (lưới chỉ từ âm thanh)"), ("oa_excess", "excess mới (onset mạnh)"),
            ("bh_excess", "excess kết hợp"), ("bh_p", "p kết hợp (thấp = khớp)"),
            ("bt_excess", "**Beat This! excess (chính, tiêu chí ≥ 0,80)**"), ("bt_R", "Beat This! R (phụ)")]


def main() -> None:
    q = pd.DataFrame(json.loads(QUEUE.read_text(encoding="utf-8"))["items"])
    state = json.loads(STATE.read_text(encoding="utf-8")).get("beatsync", {}) if STATE.exists() else {}
    q["label"] = q["id"].astype(str).map(lambda k: state.get(k, {}).get("beatsync"))
    d = (q.drop(columns=["beat_cut_R"]).merge(load_stage("av_sync")[["pid", "beat_cut_R", "beat_cut_R_excess", "beat_cut_p"]], on="pid", how="left")
          .merge(load_stage("beat_align"), on="pid", how="left")
          .merge(load_stage("beat_hybrid"), on="pid", how="left"))
    bt_dir = ROOT / "data" / "interim" / "beat_this"
    if bt_dir.exists():
        from src.extract.beat_this_beats import bt_features
        bt = pd.DataFrame([{"pid": p, **bt_features(p)} for p in d["pid"] if (bt_dir / f"{p}.npz").exists()])
        if len(bt):
            d = d.merge(bt, on="pid", how="left")
    d = d.reindex(columns=list(dict.fromkeys([*d.columns, *[c for c, _ in MEASURES]])))
    lab = d[d["label"].notna()]
    L = ["# A3 - Kiểm chứng thước đo khớp beat bằng nhãn tay (`/beat`)", "",
         f"Sinh tự động bởi `python -m src.labeling.validate_beat`. Đã gán {len(lab)}/{len(d)} video "
         "(40 video M = 1, ngoài 150 video cũ; 20 R cũ cao / 20 R cũ thấp; người gán không thấy R).", ""]
    if lab.empty:
        REPORT.write_text("\n".join(L + ["Chưa có nhãn.", ""]), encoding="utf-8"); print("no labels yet"); return
    L += ["## 1. Phân bố nhãn theo tầng R cũ", ""]
    ct = pd.crosstab(lab["label"].map(LABEL_VI), lab["stratum"])
    L += md_table(["Nhãn", *ct.columns], [[i, *[int(v) for v in r]] for i, r in ct.iterrows()])
    L += ["## 2. Trung vị từng thước đo theo nhãn", ""]
    order = [k for k in LABEL_VI if k in set(lab["label"])]
    L += md_table(["Thước đo", *[f"{LABEL_VI[k]} (n={int((lab.label == k).sum())})" for k in order]],
                  [[name, *[f"{lab.loc[lab.label == k, c].median():.3f}" for k in order]] for c, name in MEASURES])
    ev = lab[lab["label"].isin(["co", "mot_phan", "khong"])]
    y = ev["label"].isin(["co", "mot_phan"]).astype(int)
    L += ["## 3. AUC: (khớp + một phần) so với không khớp", "",
          f"n = {len(ev)} ({int(y.sum())} dương). Bỏ \"không đánh giá được\". AUC 0,5 = không phân biệt được.", ""]
    rows = []
    for c, name in MEASURES:
        m = ev[c].notna()
        if m.sum() >= 6 and y[m].nunique() == 2:
            a = roc_auc_score(y[m], -ev.loc[m, c] if c in ("beat_cut_p", "bh_p", "bt_p") else ev.loc[m, c])
            rows.append([name, int(m.sum()), f"{a:.2f}"])
        else:
            rows.append([name, int(m.sum()), "chưa đủ"])
    L += md_table(["Thước đo", "n", "AUC"], rows)
    sub = lab[lab["label"].isin(["co", "khong"])]
    ys = (sub["label"] == "co").astype(int).to_numpy()
    L += ["## 3b. Phân tích phụ: khớp beat so với không khớp (bỏ \"một phần\")", "",
          f"Thêm sau khi xem bảng mục 2 (nhóm \"một phần\" có trung vị giống \"không khớp\" ở mọi thước đo). "
          f"n = {len(sub)} ({int(ys.sum())} khớp). CI95% bootstrap 2.000 lần, seed 42; mẫu rất nhỏ.", ""]
    rng = np.random.default_rng(42)
    rows = []
    for c, name in MEASURES:
        x = (-sub[c] if c in ("beat_cut_p", "bh_p") else sub[c]).to_numpy(float)
        ok = ~np.isnan(x)
        a = roc_auc_score(ys[ok], x[ok])
        bs = []
        for _ in range(2000):
            i = rng.integers(0, ok.sum(), ok.sum())
            yy, xx = ys[ok][i], x[ok][i]
            if yy.min() != yy.max():
                bs.append(roc_auc_score(yy, xx))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rows.append([name, int(ok.sum()), f"{a:.2f}", f"[{lo:.2f}; {hi:.2f}]"])
    L += md_table(["Thước đo", "n", "AUC", "CI95%"], rows)
    on = lab[lab["label"] == "co"]
    if len(on):
        L += ["## 4. Đối chứng dương: video \"khớp beat\"", "",
              f"Pha trung bình của cắt so với beat (`ba_phase`, phần beat, âm = cắt trước beat): "
              f"trung vị {on['ba_phase'].median():+.3f}; R mới trung vị {on['ba_R'].median():.2f}; "
              f"excess mới trung vị {on['ba_excess'].median():+.2f}. Nếu R mới cao nhưng excess thấp, LAG_S cần hiệu chỉnh "
              "về pha này (một giá trị cho mọi video).", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
