"""Automatic video-type classification, validated against the 150 hand labels.

Run from the project root:
    python -m src.labeling.classify_video_type embed --model b32      # CLIP image embeddings (GPU)
    python -m src.labeling.classify_video_type embed --model l14
    python -m src.labeling.classify_video_type evaluate                # -> reports/p1_video_type_auto.md

embed: 8 frames/video -> mean CLIP image embedding, cached per model in
data/features/clip_<model>.parquet (resumable; --all = every train post).
evaluate: compares, at the level of analysis groups (video_type_groups.py):
  A. CLIP zero-shot over text prompts per fine label (no hand labels used)
  B. supervised logistic regression on CLIP embeddings (PCA) + tabular features
     (speech, on-screen text, cuts, faces, audio), repeated stratified 5-fold CV.
The hand labels are the reference. All numbers in the report are computed here;
the report contains aggregates only (no SMP ids).
"""
from __future__ import annotations

import argparse
from datetime import date

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.extract.common import FEATURES, LABELS, ROOT, SEED, SHEET, load_stage, md_table, sample_frames, sample_posts, video_file
from src.labeling.video_type_groups import FINE_LABELS, GROUPS, to_group

REPORT = ROOT / "reports" / "p1_video_type_auto.md"
PRED = LABELS / "video_type_auto_150.csv"
MODELS = {"b32": "openai/clip-vit-base-patch32", "l14": "openai/clip-vit-large-patch14"}
N_REPEATS, N_FOLDS, PCA_DIM = 5, 5, 32

PROMPTS = {
    "montage": ["a montage of many different scenes edited together to music",
                "a cinematic travel edit with quick scene changes", "a fan edit of movie clips"],
    "dance": ["a person dancing", "people performing a dance choreography", "a TikTok dance video"],
    "talking": ["a person talking to the camera", "a person explaining something while facing the camera",
                "a talking head video with subtitles"],
    "transform": ["a before and after comparison", "a makeover transformation",
                  "a reveal of a transformation result"],
    "skit": ["a comedy skit with actors", "a person acting out a funny scene", "a POV comedy sketch"],
    "asmr": ["an ASMR video with satisfying sounds", "an oddly satisfying video",
             "close-up of slime or soap being cut"],
    "moment": ["a candid moment of a pet or a child", "an unexpected real-life moment caught on camera",
               "a cute animal doing something funny"],
    "lipsync": ["a person lip syncing to a song", "a selfie video of someone miming to audio",
                "a person mouthing the words of a song"],
    "showcase": ["a product showcase video", "a promotional video showing a product, a store or a place",
                 "close-up shots of a product for sale"],
    "process": ["hands making something step by step", "a cooking process video",
                "a person doing a craft or a treatment step by step"],
    "other": ["a screen recording of a phone or computer", "a slideshow of text on a plain background",
              "a video game clip"],
}
assert list(PROMPTS) == FINE_LABELS

TAB = {  # stage -> columns used by the supervised model
    "asr": ["speech_ratio", "words_per_min"],
    "ocr": ["text_frame_ratio", "text_area_ratio", "ocr_words"],
    "visual": ["duration_s", "cut_rate", "shot_len_median", "motion_within_shot", "face_frame_ratio",
               "face_area_ratio", "brightness_mean", "saturation_mean"],
    "audio": ["rms_db_mean", "onset_rate", "percussive_ratio", "tempo_strength"],
}


def emb_path(tag: str):
    return FEATURES / f"clip_{tag}.parquet"


def features_of(out) -> torch.Tensor:
    """transformers 4.x returns a tensor, 5.x may return a model output."""
    if torch.is_tensor(out):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    raise TypeError(type(out))


# ----------------------------------------------------------------------------- embed
def embed(tag: str, all_posts: bool, batch_videos: int = 8) -> None:
    from transformers import CLIPModel, CLIPProcessor

    if all_posts:
        posts = sample_posts(None)
    else:
        sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        posts = sample_posts(None)
        posts = posts[posts["pid"].isin(sheet["pid"])]
    path = emb_path(tag)
    done = set(pd.read_parquet(path)["pid"]) if path.exists() else set()
    todo = [r for r in posts.to_dict("records") if r["pid"] not in done and video_file(r["video_path"]).exists()]
    print(f"[clip_{tag}] {len(todo)} to do", flush=True)
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODELS[tag], torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODELS[tag])
    rows = []
    for k in range(0, len(todo), batch_videos):
        chunk = todo[k:k + batch_videos]
        frames, owner = [], []
        for r in chunk:
            fr = sample_frames(video_file(r["video_path"]))
            frames += [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr]
            owner += [r["pid"]] * len(fr)
        if not frames:
            continue
        with torch.no_grad():
            inp = proc(images=frames, return_tensors="pt").to(dev)
            e = features_of(model.get_image_features(pixel_values=inp["pixel_values"].to(model.dtype)))
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        owner = np.array(owner)
        for pid in dict.fromkeys(owner):
            v = e[owner == pid].mean(0)
            rows.append({"pid": pid, **{f"e{i}": float(x) for i, x in enumerate(v / np.linalg.norm(v))}})
        if len(rows) >= 200 or k + batch_videos >= len(todo):
            new = pd.DataFrame(rows)
            old = pd.read_parquet(path) if path.exists() else None
            (pd.concat([old, new]) if old is not None else new).to_parquet(path, index=False)
            rows = []
            print(f"[clip_{tag}] {min(k + batch_videos, len(todo))}/{len(todo)}", flush=True)


def text_matrix(tag: str) -> np.ndarray:
    """Mean of normalised prompt embeddings per fine label, in FINE_LABELS order."""
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(MODELS[tag]).eval()
    tok = CLIPTokenizer.from_pretrained(MODELS[tag])
    out = []
    with torch.no_grad():
        for lab in FINE_LABELS:
            t = tok(PROMPTS[lab], padding=True, return_tensors="pt")
            e = torch.nn.functional.normalize(features_of(model.get_text_features(**t)), dim=-1).mean(0)
            out.append(torch.nn.functional.normalize(e, dim=0).numpy())
    return np.stack(out)


# -------------------------------------------------------------------------- evaluate
def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"acc": accuracy_score(y, p), "kappa": cohen_kappa_score(y, p),
            "f1": f1_score(y, p, average="macro", labels=GROUPS, zero_division=0)}


def f2(v: float) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:.2f}"


TEXT_SOURCES = ["caption", "asr", "ocr"]
TEXT_PCA = 16


def text_embeddings() -> pd.DataFrame:
    """Expand the 384-d caption/ASR/OCR embeddings (src/extract/text_embed.py) into columns."""
    t = pd.read_parquet(FEATURES / "text_embed.parquet")
    out = t[["pid"]].copy()
    for s in TEXT_SOURCES:
        col = t[f"{s}_embedding"]
        dim = len(next(v for v in col if v is not None))
        m = np.array([np.asarray(v, float) if v is not None else np.full(dim, np.nan) for v in col])
        out = pd.concat([out, pd.DataFrame(m, columns=[f"{s}_t{i}" for i in range(dim)], index=out.index)], axis=1)
    return out


def supervised(X: pd.DataFrame, y: np.ndarray, emb_cols: list[str], tab_cols: list[str],
               text_cols: dict[str, list[str]] | None = None):
    parts = []
    for s, cols in (text_cols or {}).items():
        parts.append((f"txt_{s}", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
                                            ("pca", PCA(TEXT_PCA, random_state=SEED))]), cols))
    if emb_cols:
        parts.append(("emb", Pipeline([("sc", StandardScaler()), ("pca", PCA(PCA_DIM, random_state=SEED))]), emb_cols))
    if tab_cols:
        parts.append(("tab", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), tab_cols))
    pipe = Pipeline([("ct", ColumnTransformer(parts)),
                     ("lr", LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))])
    runs, last = [], None
    for rep in range(N_REPEATS):
        cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + rep)
        pred = cross_val_predict(pipe, X, y, cv=cv)
        runs.append(metrics(y, pred))
        last = pred if rep == 0 else last
    return pd.DataFrame(runs), last


def evaluate() -> None:
    sheet = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sheet = sheet[sheet["dang_chinh"] != ""].copy()
    sheet["group"] = sheet["dang_chinh"].map(to_group)
    data = sheet[["pid", "stt", "dang_chinh", "do_chac_chan", "group"]]
    for stage, cols in TAB.items():
        data = data.merge(load_stage(stage)[["pid", *cols]], on="pid", how="left")
    tab_cols = [c for cols in TAB.values() for c in cols]
    txt = text_embeddings()
    data = data.merge(txt, on="pid", how="left")
    text_cols = {s: [c for c in txt.columns if c.startswith(f"{s}_t")] for s in TEXT_SOURCES}
    y = data["group"].to_numpy()

    L = ["# P1 - Phân loại dạng video tự động", "",
         f"Ngày tạo: {date.today():%Y-%m-%d}. Sinh tự động bởi `python -m src.labeling.classify_video_type evaluate`, "
         "không sửa tay. Powered by SMP Challenge.", "",
         f"Chuẩn so sánh: **{len(data)} nhãn tay** (dạng chính), gộp theo nhóm phân tích trong "
         "`src/labeling/video_type_groups.py`. Chỉ số: accuracy, Cohen's κ, macro-F1 trên 8 nhóm. "
         "Mốc tham chiếu: luôn đoán nhóm đông nhất cho κ = 0.", ""]
    L += ["## 1. Phân bố nhãn tay", ""]
    vc = data["group"].value_counts()
    L += md_table(["Nhóm", "n", "Tỷ lệ"], [[g, int(vc.get(g, 0)), f"{vc.get(g, 0) / len(data):.1%}"] for g in GROUPS])

    results, best = [], None
    L += ["## 2. Kết quả", "",
          f"A = CLIP zero-shot (không dùng nhãn tay; mỗi dạng chi tiết có 3 câu mô tả, chọn dạng điểm cao nhất rồi gộp nhóm). "
          f"B = hồi quy logistic có học, kiểm định chéo phân tầng {N_FOLDS}-fold lặp {N_REPEATS} lần (seed {SEED}); "
          f"embedding CLIP giảm còn {PCA_DIM} chiều bằng PCA, chuẩn hoá và PCA nằm trong Pipeline (fit trên phần train "
          "của từng fold). Với B, cột \"khoảng\" là min-max qua các lần lặp.", ""]
    for tag in MODELS:
        path = emb_path(tag)
        if not path.exists():
            continue
        emb = pd.read_parquet(path)
        d = data.merge(emb, on="pid", how="inner")
        if len(d) < len(data):
            L += [f"Lưu ý: clip_{tag} thiếu {len(data) - len(d)} video.", ""]
        ecols = [c for c in emb.columns if c.startswith("e")]
        yy = d["group"].to_numpy()
        T = text_matrix(tag)
        zs_fine = np.array(FINE_LABELS)[np.argmax(d[ecols].to_numpy() @ T.T, axis=1)]
        zs = np.array([to_group(x) for x in zs_fine])
        m = metrics(yy, zs)
        results.append([f"A. Zero-shot CLIP {tag.upper()}", f2(m["acc"]), f2(m["kappa"]), "", f2(m["f1"])])
        for name, ec, tc, xc in [("CLIP", ecols, [], None), ("CLIP + bảng", ecols, tab_cols, None),
                                 ("CLIP + bảng + text", ecols, tab_cols, text_cols)]:
            runs, pred = supervised(d, yy, ec, tc, xc)
            k = runs["kappa"]
            results.append([f"B. Có học: {name} {tag.upper()}", f2(runs['acc'].mean()), f2(k.mean()),
                            f"[{f2(k.min())}; {f2(k.max())}]", f2(runs['f1'].mean())])
            if best is None or k.mean() > best[0]:
                best = (k.mean(), f"{name} {tag.upper()}", d.assign(pred=pred, zs=zs, zs_fine=zs_fine))
    runs, _ = supervised(data, y, [], tab_cols)
    results.append(["B. Có học: chỉ bảng (không CLIP)", f2(runs['acc'].mean()), f2(runs['kappa'].mean()),
                    f"[{f2(runs['kappa'].min())}; {f2(runs['kappa'].max())}]", f2(runs['f1'].mean())])
    runs, _ = supervised(data, y, [], tab_cols, text_cols)
    results.append(["B. Có học: bảng + text (không CLIP)", f2(runs['acc'].mean()), f2(runs['kappa'].mean()),
                    f"[{f2(runs['kappa'].min())}; {f2(runs['kappa'].max())}]", f2(runs['f1'].mean())])
    L += md_table(["Cách", "Accuracy", "κ", "Khoảng κ", "Macro-F1"], results)

    if best is not None:
        _, name, d = best
        yy, pred = d["group"].to_numpy(), d["pred"].to_numpy()
        L += [f"## 3. Chi tiết mô hình tốt nhất: {name}", "",
              "Lần lặp đầu tiên của kiểm định chéo. Recall = tỷ lệ video của nhóm được đoán đúng.", ""]
        rec = recall_score(yy, pred, labels=GROUPS, average=None, zero_division=0)
        L += md_table(["Nhóm", "n", "Recall"], [[g, int((yy == g).sum()), f2(r)] for g, r in zip(GROUPS, rec)])
        cm = confusion_matrix(yy, pred, labels=GROUPS)
        L += ["Ma trận nhầm lẫn (hàng = nhãn tay, cột = máy):", ""]
        L += md_table(["", *GROUPS], [[g, *map(int, row)] for g, row in zip(GROUPS, cm)])
        sure = d["do_chac_chan"].isin(["2", "3"]).to_numpy()
        L += ["## 4. Theo độ chắc chắn của nhãn tay", ""]
        L += md_table(["Nhóm video", "n", "κ", "Accuracy"], [
            ["Độ chắc chắn 2-3", int(sure.sum()), f2(cohen_kappa_score(yy[sure], pred[sure])), f2(accuracy_score(yy[sure], pred[sure]))],
            ["Độ chắc chắn 1", int((~sure).sum()), f2(cohen_kappa_score(yy[~sure], pred[~sure])) if (~sure).sum() > 1 else "n/a",
             f2(accuracy_score(yy[~sure], pred[~sure])) if (~sure).sum() else "n/a"],
        ])
        PRED.parent.mkdir(parents=True, exist_ok=True)
        d[["stt", "pid", "dang_chinh", "group", "pred", "zs_fine", "zs", "do_chac_chan"]].to_csv(PRED, index=False, encoding="utf-8-sig")

    L += ["## 5. Diễn giải và hạn chế", "",
          "- κ tham khảo (Landis & Koch): 0,41-0,60 trung bình, 0,61-0,80 khá, > 0,80 rất tốt.",
          "- Nhãn tay do một người gán, chưa đo độ nhất quán (sẽ gán lại 30 video); κ máy-người bị chặn trên bởi độ nhất quán đó.",
          "- B học và kiểm định trên cùng 150 video (bằng kiểm định chéo); kết quả trên 4.000 video có thể kém hơn nếu phân bố khác.",
          "- Nhóm nhỏ (performance, montage, other) có ít mẫu nên recall dao động mạnh.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--model", choices=list(MODELS), default="b32")
    e.add_argument("--all", action="store_true", help="every train post instead of the 150 hand-labelled")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    if a.cmd == "embed":
        embed(a.model, a.all)
    else:
        evaluate()


if __name__ == "__main__":
    main()
