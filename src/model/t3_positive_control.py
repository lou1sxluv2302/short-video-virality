"""EXPLORATORY positive control for H1-acc (outside the frozen plan; decided 2026-12-05 after the H1 results).

Question: can the exact H1-acc pipeline (R-acc labels fit inside each fold = acc_label.fold_labels, controls
log_followers + log_duration + log_age, same feature groups incl. PCA(16) embeddings fit in fold, fixed LightGBM
parameters, fold_s42, account bootstrap 2,000 seed 42) detect a WITHIN-account content signal of known size?

Design (fixed before any output was seen; Long approved 2026-12-05):
  * signal score s, combo seed c in {42, 43, 44}: w ~ N(0, 1) (np.random.default_rng(c)) over the non-embedding
    content features of the six groups after the near-constant drop (NaN -> median, each feature standardized over
    all videos); raw = X @ w; demeaned within account; standardized to SD 1 over videos;
  * injected target d' = d + beta * SD(d) * s, beta in {0, 0.1, 0.2, 0.3, 0.5}; labels via the fold labeler on d'
    exactly as the main analysis (top 20 % in fold); nothing else changes;
  * per (c, beta): pooled and per-account-mean ΔAUC (all - baseline) with CI, criteria (3) and (4) of plan 4.3,
    and the "oracle" AUC of s against the OOF label (injected signal in AUC units).
beta = 0 does not depend on c: fitted once, must reproduce data/results_tiktok_self/t3_h1_metrics.csv (sanity check).

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.t3_positive_control --plan-locked
    ... --report-only

Output: data/results_tiktok_self/t3_positive_control.csv; report reports/t3_positive_control.md.
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.extract.common import ROOT, SEED, md_table
from src.model import t3_core as C

REPORT = ROOT / "reports" / "t3_positive_control.md"
F_OUT = C.OUT / "t3_positive_control.csv"
F_META = C.OUT / "t3_positive_control_meta.json"
COMBOS = (42, 43, 44)
BETAS = (0.0, 0.1, 0.2, 0.3, 0.5)
KEEP = ("n_videos", "n_accounts", "n_pos", "n_accounts_both", "pooled_all", "pooled_baseline", "d_pooled",
        "d_pooled_lo", "d_pooled_hi", "per_account_all", "per_account_baseline", "d_per_account",
        "d_per_account_lo", "d_per_account_hi")


def signal(dev: pd.DataFrame, groups: dict, c: int) -> np.ndarray:
    cols = [x for g in groups.values() for x in g]
    X = dev[cols].astype(float)
    X = X.fillna(X.median())
    X = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
    w = np.random.default_rng(c).standard_normal(len(cols))
    raw = pd.Series(X @ w, index=dev.index)
    raw = raw - raw.groupby(dev["handle"]).transform("mean")
    return (raw / raw.std(ddof=0)).to_numpy()


def one(dev: pd.DataFrame, groups: dict) -> dict:
    pred = C.fold_fit(dev, "r_acc", "with_duration", C.main_cfg(groups), groups)
    m, _ = C.h1_metrics(pred, light=True)
    out = {k: m[k] for k in KEEP} | C.h1_verdict(m)
    out["pred_label"] = pred["label"].to_numpy(float)
    return out


def run() -> None:
    t0 = time.time()
    D = C.Data()
    dev = D.main_frame()
    groups = D.groups
    n_feat = sum(len(g) for g in groups.values())
    sd_d = float(dev["d"].std())
    rows = []
    print("[beta 0] ...", flush=True)
    r0 = one(dev, groups)
    lab0 = r0.pop("pred_label")
    ref = pd.read_parquet(ROOT / "data" / "labels_tiktok_self" / "labels.parquet").set_index("pid").loc[dev["pid"], "label_acc"]
    if not (lab0 == ref.to_numpy(float)).all():
        raise SystemExit("beta = 0: OOF labels differ from the section 5 labels file")
    for c in COMBOS:
        s = signal(dev, groups, c)
        for beta in BETAS:
            if beta == 0:
                r, lab = dict(r0), lab0
            else:
                print(f"[combo {c} beta {beta}] ...", flush=True)
                r = one(dev.assign(d=dev["d"] + beta * sd_d * s), groups)
                lab = r.pop("pred_label")
            rows.append({"combo": c, "beta": beta, "oracle_auc": roc_auc_score(lab.astype(int), s), **r})
    pd.DataFrame(rows).to_csv(F_OUT, index=False)
    F_META.write_text(json.dumps({"seconds": time.time() - t0, "n_features": n_feat, "sd_d": sd_d}, indent=2),
                      encoding="utf-8")


def report() -> None:
    t = pd.read_csv(F_OUT)
    meta = json.loads(F_META.read_text(encoding="utf-8"))
    main = pd.read_csv(C.OUT / "t3_h1_metrics.csv").set_index(["label", "variant"]).loc[("r_acc", "with_duration")]
    b0 = t[t["beta"] == 0].iloc[0]
    sane = all(np.isclose(b0[k], main[k]) for k in ("d_pooled", "d_pooled_lo", "d_pooled_hi", "d_per_account",
                                                     "d_per_account_lo", "d_per_account_hi"))
    t["c3"], t["c4"] = t["c3"].astype(bool), t["c4"].astype(bool)
    det = t.groupby("beta").agg(all3=("c3", "all"), all4=("c4", "all"), n3=("c3", "sum"), n4=("c4", "sum"),
                                oracle=("oracle_auc", "mean"), dp=("d_pooled", "mean"), dpa=("d_per_account", "mean"))
    ok = det[det["all3"] & det["all4"]]
    hi = float(main["d_pooled_hi"])

    def yes(x):
        return "đạt" if x else "không"

    L = ["# Đối chứng dương cho H1-acc (KHÁM PHÁ, ngoài kế hoạch khoá)", "",
         "**Phân tích này khám phá, nằm ngoài kế hoạch khoá `reports/analysis_plan_tiktok_self.md`, và được quyết định "
         "sau khi đã xem kết quả H1** (Long duyệt 2026-12-05; thiết kế cố định trước khi chạy, không chỉnh theo kết quả). "
         "Không thay kết luận H1-acc ở `reports/t3_h1.md`. Tương quan, không nhân quả.", "",
         f"Sinh tự động bởi `{C.CMD.format(mod='t3_positive_control')}` từ `data/results_tiktok_self/t3_positive_control.csv`.", "",
         "## 1. Câu hỏi và thiết kế", "",
         "Đường ống H1-acc như bản chính (nhãn R-acc fit trong fold, biến kiểm soát log(followers), log(thời lượng), "
         f"log(tuổi bài), cùng nhóm đặc trưng và PCA(16) embedding fit trong fold, LightGBM tham số cố định, `{C.FOLD}`, "
         f"bootstrap theo tài khoản {C.vint(C.N_BOOT)} lần seed {SEED}) có phát hiện được một tín hiệu nội dung **trong "
         "tài khoản** có độ lớn biết trước không?", "",
         f"- Điểm tín hiệu s (seed tổ hợp c ∈ {{{', '.join(map(str, COMBOS))}}}): trọng số w ~ N(0, 1) trên "
         f"{C.vint(meta['n_features'])} đặc trưng nội dung không phải embedding của 6 nhóm (sau khi bỏ đặc trưng gần hằng; "
         "NaN thay bằng trung vị; chuẩn hoá từng đặc trưng trên mọi video); s = X·w, trừ trung bình tài khoản, chuẩn hoá SD 1.",
         f"- Nhãn tiêm: d' = d + β × SD(d) × s (SD(d) = {C.vi(meta['sd_d'], 3)}), β ∈ {{"
         + "; ".join(C.vi(b, 1) for b in BETAS) + "}; nhãn top 20% trong fold như bản chính; không đổi gì khác.",
         "- AUC \"oracle\" = AUC của chính s so với nhãn OOF: lượng tín hiệu đã tiêm, theo đơn vị AUC.", "",
         f"**Kiểm tra β = 0:** nhãn OOF trùng `labels.parquet`; ΔAUC và CI {'trùng' if sane else '**KHÔNG trùng**'} bản "
         f"chính (ΔAUC gộp {C.vi(b0['d_pooled'], 4, True)} {C.fmt_ci(b0['d_pooled_lo'], b0['d_pooled_hi'], 4)}).", "",
         "## 2. Kết quả", ""]
    L += md_table(["Seed c", "β", "AUC oracle", "ΔAUC gộp [CI95%]", "ΔAUC TB theo TK [CI95%]", "(3)", "(4)"],
                  [[str(r.combo), C.vi(r.beta, 1), C.vi(r.oracle_auc, 3),
                    f"{C.vi(r.d_pooled, 4, True)} {C.fmt_ci(r.d_pooled_lo, r.d_pooled_hi, 4)}",
                    f"{C.vi(r.d_per_account, 4, True)} {C.fmt_ci(r.d_per_account_lo, r.d_per_account_hi, 4)}",
                    yes(r.c3), yes(r.c4)] for r in t.sort_values(["beta", "combo"]).itertuples()])
    L += ["Tóm tắt theo β (trung bình 3 seed):", ""]
    L += md_table(["β", "AUC oracle TB", "ΔAUC gộp TB", "ΔAUC TB theo TK (TB)", "(3) đạt", "(4) đạt"],
                  [[C.vi(b, 1), C.vi(r.oracle, 3), C.vi(r.dp, 4, True), C.vi(r.dpa, 4, True), f"{int(r.n3)}/3", f"{int(r.n4)}/3"]
                   for b, r in det.iterrows()])
    if ok.empty:
        L += [f"**Không có β nào** (đến {C.vi(max(BETAS), 1)}) mà (3) và (4) cùng đạt ở cả 3 seed.", ""]
    else:
        b = ok.index.min()
        r = det.loc[b]
        L += [f"**β nhỏ nhất mà (3) và (4) cùng đạt ở cả 3 seed: {C.vi(b, 1)}** (AUC oracle TB {C.vi(r.oracle, 3)}; ΔAUC gộp "
              f"đạt được TB {C.vi(r.dp, 4, True)}; ΔAUC TB theo tài khoản TB {C.vi(r.dpa, 4, True)}).", ""]
    big = t[(t["beta"] > 0) & (t["d_pooled"] >= hi)]
    small = t[(t["beta"] > 0) & (t["d_pooled"] < hi)]
    L += ["## 3. Diễn giải", ""]
    s1 = (f"Ở {C.vint(len(big))} ô (β > 0) có ΔAUC gộp đạt được ≥ cận trên CI của bản chính ({C.vi(hi, 4, True)}), "
          f"(3) và (4) cùng đạt ở {C.vint(int((big['c3'] & big['c4']).sum()))}/{C.vint(len(big))} ô"
          if len(big) else f"Không ô nào (β > 0) đạt ΔAUC gộp ≥ cận trên CI của bản chính ({C.vi(hi, 4, True)})")
    s2 = (f"; ở {C.vint(len(small))} ô có ΔAUC gộp nhỏ hơn mức đó, cùng đạt ở "
          f"{C.vint(int((small['c3'] & small['c4']).sum()))}/{C.vint(len(small))} ô." if len(small) else ".")
    L += [s1 + s2 + " Câu hỏi \"một tín hiệu trong tài khoản cỡ cận trên CI của bản chính có bị phát hiện không\" được trả "
          "lời bằng các con số này cho **đúng kiểu tín hiệu đã tiêm** (tổ hợp tuyến tính ngẫu nhiên của đặc trưng vô hướng, "
          "thuần trong tài khoản); tín hiệu thật có thể phi tuyến, nằm trong embedding, hoặc có phần giữa tài khoản, nên "
          "đây là kiểm tra độ nhạy của đường ống, không phải ước lượng lực cho mọi kiểu tín hiệu.", "",
          "Mức tin cậy: **Medium** cho nhận định về khả năng phát hiện của đường ống với kiểu tín hiệu này (3 seed tổ hợp, "
          "một cách chia fold).", "",
          f"Thời gian chạy: {C.vi(meta['seconds'] / 60, 1)} phút.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    a = C.locked_args(__doc__.split("\n")[0], lambda ap: ap.add_argument("--report-only", action="store_true"))
    if not a.report_only:
        run()
    report()


if __name__ == "__main__":
    main()
