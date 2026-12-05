"""Why is caption/tag the strongest content group in H1? (PLAN.md section 7, next step 2)

Questions:
  1. Scalar caption features (length, tags, language) or the semantic embedding?
  2. Does caption still add signal after the video's form/intent (Haiku v3) - i.e. is it a proxy for video type?
  3. ... after the market (post_location) - is it a proxy for country/language?
  4. ... on top of every other content group?
Same CV as H1 (5 user-grouped dev folds, labels fit per fold, PCA per fold, fixed LightGBM).
Token-level lifts are written to data/results/caption_tokens.csv only (dataset text, not committed).

    python -m src.explain.caption_check
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.extract.common import RAW, RESULTS, ROOT, md_table
from src.labeling.expected_label import load_base
from src.model.features import TABLE, feature_groups
from src.model.bootstrap import N_BOOT
from src.model.h1_ablation import boot_delta, run_variant

REPORT = ROOT / "reports" / "p3_caption_check.md"
TOP_LOCATIONS = 8


def load_dev() -> tuple[pd.DataFrame, dict]:
    t = pd.read_parquet(TABLE)
    pop = load_base(with_label=True)[["pid", "popularity"]]
    posts = pd.read_json(RAW / "train" / "SMP-Video_anonymized_posts_train.jsonl", lines=True)[["pid", "post_location"]]
    dev = t[t["split"] == "dev"].merge(pop, on="pid").merge(posts, on="pid").reset_index(drop=True)
    g = feature_groups(t)
    axes = []
    for col in ("form", "intent"):
        for v in sorted(dev[col].dropna().unique()):
            dev[f"{col}_{v}"] = (dev[col] == v).astype(float); axes.append(f"{col}_{v}")
    locs = []
    for v in dev["post_location"].value_counts().index[:TOP_LOCATIONS]:
        dev[f"loc_{v}"] = (dev["post_location"] == v).astype(float); locs.append(f"loc_{v}")
    groups = {"cap_scalar": g["text_meta"], "text_meta": [], "axes": axes, "loc": locs,
              **{k: g[k] for k in ("visual", "audio", "av_sync", "asr", "ocr")}}
    return dev, groups


REST = ["visual", "audio", "av_sync", "asr", "ocr"]
CAP = ["cap_scalar", "text_meta"]
CFG = {
    "baseline": (True, []),
    "+cap_scalar": (True, ["cap_scalar"]),
    "+cap_emb": (True, ["text_meta"]),
    "+caption": (True, CAP),
    "+axes": (True, ["axes"]),
    "+axes+caption": (True, ["axes", *CAP]),
    "+loc": (True, ["loc"]),
    "+loc+caption": (True, ["loc", *CAP]),
    "+axes+loc": (True, ["axes", "loc"]),
    "+axes+loc+caption": (True, ["axes", "loc", *CAP]),
    "+rest": (True, REST),
    "+rest+caption": (True, [*REST, *CAP]),
    "+rest+axes+loc": (True, [*REST, "axes", "loc"]),
    "+rest+axes+loc+caption": (True, [*REST, "axes", "loc", *CAP]),
}
CONTRASTS = [  # (with caption, without caption, meaning)
    ("+caption", "baseline", "caption so với chỉ biến kiểm soát"),
    ("+axes+caption", "+axes", "caption khi đã biết hình thức + ý định (Haiku v3)"),
    ("+loc+caption", "+loc", "caption khi đã biết quốc gia"),
    ("+axes+loc+caption", "+axes+loc", "caption khi đã biết hình thức, ý định, quốc gia"),
    ("+rest+caption", "+rest", "caption khi đã có mọi nhóm nội dung khác"),
    ("+rest+axes+loc+caption", "+rest+axes+loc", "caption khi đã có tất cả ở trên"),
]


def token_lifts(dev: pd.DataFrame, pred: pd.Series, min_n: int = 40) -> pd.DataFrame:
    text = pd.read_json(RAW / "train" / "SMP-Video_anonymized_posts_train.jsonl", lines=True).set_index("pid")["post_content"]
    toks = dev["pid"].map(text).fillna("").map(lambda s: {t.strip().lower() for t in re.split(r"[,\s]+", s) if t.strip()})
    y, base = dev["label"].to_numpy(float), dev["label"].mean()
    rows = []
    vocab = pd.Series([t for s in toks for t in s]).value_counts()
    for tok, n in vocab[vocab >= min_n].items():
        m = toks.map(lambda s: tok in s).to_numpy()
        rows.append({"token": tok, "n": int(n), "pos_rate": y[m].mean(), "lift": y[m].mean() / base,
                     "mean_pred": pred[m].mean()})
    return pd.DataFrame(rows).sort_values("lift")


def main() -> None:
    t0 = time.time()
    dev, groups = load_dev()
    print("training ...", flush=True)
    pred = run_variant(dev, "with_duration", groups, CFG)
    dev["label"] = pred["label"].to_numpy(int)
    y, users = dev["label"].to_numpy(int), dev["uid"].to_numpy()
    auc = {c: roc_auc_score(y, pred[c]) for c in CFG}
    L = ["# Kiểm tra nhóm caption/tag", "",
         "Sinh tự động bởi `python -m src.explain.caption_check`. Cùng thiết lập CV như H1 (bản có thời lượng, "
         f"không có `suggested_words`). ΔAUC: bootstrap cặp theo user, {N_BOOT:,} lần.", "",
         "Thành phần caption: số đo đơn giản (" + ", ".join(f"`{c}`" for c in groups["cap_scalar"]) +
         ") và 16 PC của embedding caption. Biến thêm vào: hình thức + ý định Haiku v3 (one-hot), "
         f"quốc gia `post_location` ({TOP_LOCATIONS} nước nhiều nhất, one-hot).", "",
         "## 1. AUC từng cấu hình", ""]
    L += md_table(["Cấu hình", "AUC (OOF)"], [[c, f"{a:.4f}"] for c, a in auc.items()])
    L += ["## 2. Số đo đơn giản hay embedding?", ""]
    rows = []
    for c in ["+cap_scalar", "+cap_emb", "+caption"]:
        d, lo, hi = boot_delta(y, pred[c].to_numpy(float), pred["baseline"].to_numpy(float), users)
        rows.append([c, f"{d:+.4f}", f"[{lo:+.4f}; {hi:+.4f}]"])
    L += md_table(["Cấu hình", "ΔAUC vs baseline", "CI95%"], rows)
    L += ["## 3. Caption còn thêm bao nhiêu khi đã biết các yếu tố khác?", ""]
    rows = []
    for a, b, meaning in CONTRASTS:
        d, lo, hi = boot_delta(y, pred[a].to_numpy(float), pred[b].to_numpy(float), users)
        rows.append([meaning, f"{auc[b]:.4f}", f"{auc[a]:.4f}", f"{d:+.4f}", f"[{lo:+.4f}; {hi:+.4f}]"])
    L += md_table(["So sánh", "AUC không caption", "AUC có caption", "ΔAUC", "CI95%"], rows)

    tl = token_lifts(dev, pred["+caption"].to_numpy(float))
    tl.to_csv(RESULTS / "caption_tokens.csv", index=False)
    r = np.corrcoef(tl["lift"], tl["mean_pred"])[0, 1]
    L += ["## 4. Từ/tag", "",
          f"Bảng chi tiết (từ xuất hiện ≥ 40 bài) ở `data/results/caption_tokens.csv` (không commit vì chứa văn bản dataset). "
          f"{len(tl):,} từ; tỷ lệ dương dao động {tl['pos_rate'].min():.1%}-{tl['pos_rate'].max():.1%} "
          f"(trung bình chung {dev['label'].mean():.1%}); tương quan giữa lift của từ và dự đoán trung bình của mô hình "
          f"+caption: {r:.2f}.", "",
          f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
