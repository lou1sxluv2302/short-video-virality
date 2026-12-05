"""Step 3.3 (PLAN.md): H1 - do content features add signal beyond the controls?

For each of the 5 dev folds (split.parquet, grouped by user):
  * label = ExpectedLabeler fit on the training folds only (spline + scale, top 20%);
  * embeddings -> PCA(16) fit on the training folds only;
  * LightGBM with fixed parameters (no tuning), seed 42.
Configurations: baseline (controls only), baseline + each group, all groups, all minus each group,
content only (no controls). Out-of-fold predictions are pooled; ΔAUC vs baseline gets a paired
bootstrap CI by user (2,000 resamples, seed 42). Everything is run twice: with and without duration.

H1 criterion (PLAN.md 1): ΔAUC(all vs baseline) CI95% excludes 0 and ΔAUC >= 0.01.
Label, controls, folds and groups come from a LabelSource (src/model/label_source.py; default SMP).

    python -m src.model.h1_ablation          # SMP only; the TikTok run is added once its plan is locked
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src.extract.common import DATASET, RESULTS, ROOT, SEED, md_table
from src.labeling.expected_label import N_FOLDS
from src.model.bootstrap import N_BOOT, ci95, user_bootstrap
from src.model.features import EMBEDDINGS, TABLE, feature_groups
from src.model.label_source import SMP, LabelSource, smp_dev

REPORT = ROOT / "reports" / "p3_h1.md"
N_PCA = 16
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=8, verbose=-1)
GROUP_VI = {"visual": "hình ảnh", "audio": "âm thanh", "av_sync": "đồng bộ A-V", "text_meta": "caption/tag",
            "asr": "lời nói (ASR)", "ocr": "chữ trên màn hình (OCR)"}


def configs(groups: list[str]) -> dict[str, tuple[bool, list[str]]]:
    """name -> (use controls, groups)."""
    c = {"baseline": (True, [])}
    c.update({f"+{g}": (True, [g]) for g in groups})
    c["all"] = (True, groups)
    c.update({f"all-{g}": (True, [x for x in groups if x != g]) for g in groups})
    c["content_only"] = (False, groups)
    return c


def emb_matrix(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ok = s.notna().to_numpy()
    m = np.full((len(s), 384), np.nan)
    if ok.any():
        m[ok] = np.stack(s[ok].to_numpy())
    return m, ok


def fold_design(dev, tr, te, controls, groups_on, groups, pcas):
    cols = (controls if groups_on[0] else []) + [c for g in groups_on[1] for c in groups[g]]
    xtr, xte = dev.loc[tr, cols].copy(), dev.loc[te, cols].copy()
    for g in groups_on[1]:
        if g in EMBEDDINGS:
            comp_tr, comp_te = pcas[g]
            names = [f"{g}_pc{i}" for i in range(N_PCA)]
            xtr[names], xte[names] = comp_tr, comp_te
    return xtr, xte


def fold_pcas(dev, tr, te) -> dict:
    out = {}
    for g, col in EMBEDDINGS.items():
        mtr, oktr = emb_matrix(dev.loc[tr, col])
        mte, okte = emb_matrix(dev.loc[te, col])
        p = PCA(N_PCA, random_state=SEED).fit(mtr[oktr])
        ctr, cte = np.full((len(mtr), N_PCA), np.nan), np.full((len(mte), N_PCA), np.nan)
        ctr[oktr], cte[okte] = p.transform(mtr[oktr]), p.transform(mte[okte])
        out[g] = (ctr, cte)
    return out


def run_variant(dev: pd.DataFrame, variant: str, groups: dict, cfg: dict | None = None,
                src: LabelSource = SMP) -> pd.DataFrame:
    """Out-of-fold label and predicted probability of every configuration (columns: label, *cfg)."""
    controls = src.controls[variant]
    cfg = cfg or configs(list(groups))
    y_all = dev[src.target].to_numpy(float)
    pred = pd.DataFrame(index=dev.index, columns=["label", *cfg], dtype=float)
    for tr, te in src.folds(dev):
        lab = src.labeler(variant).fit(dev[tr], y_all[tr])
        ytr, yte = lab.label(dev[tr], y_all[tr]), lab.label(dev[te], y_all[te])
        pred.loc[te, "label"] = yte
        pcas = fold_pcas(dev, tr, te)
        for name, on in cfg.items():
            xtr, xte = fold_design(dev, tr, te, controls, on, groups, pcas)
            m = lgb.LGBMClassifier(**LGB_PARAMS).fit(xtr, ytr)
            pred.loc[te, name] = m.predict_proba(xte)[:, 1]
    return pred


def boot_delta(y, a, b, users, n=N_BOOT) -> tuple[float, float, float]:
    """Paired bootstrap by user of AUC(a) - AUC(b); draws with a single class are skipped."""
    def stat(idx):
        if y[idx].min() == y[idx].max():
            return None
        return roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    return roc_auc_score(y, a) - roc_auc_score(y, b), *ci95(user_bootstrap(users, stat, n))


def summarize(pred: pd.DataFrame, dev: pd.DataFrame, variant: str, src: LabelSource = SMP) -> pd.DataFrame:
    y = pred["label"].to_numpy(int)
    users = dev[src.group].to_numpy()
    base = pred["baseline"].to_numpy(float)
    rows = []
    for name in pred.columns[1:]:
        p = pred[name].to_numpy(float)
        per_fold = [roc_auc_score(y[te], p[te]) for _, te in src.folds(dev)]
        row = {"variant": variant, "config": name, "auc": roc_auc_score(y, p), "auc_fold_sd": np.std(per_fold)}
        if name != "baseline":
            row["delta_vs_baseline"], row["ci_lo"], row["ci_hi"] = boot_delta(y, p, base, users)
        if name.startswith("all-"):
            row["delta_vs_all"], row["all_ci_lo"], row["all_ci_hi"] = boot_delta(y, pred["all"].to_numpy(float), p, users)
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(r) -> str:
    if r.ci_lo > 0 and r.delta_vs_baseline >= 0.01:
        return "có ý nghĩa thực tế (CI không chứa 0, ΔAUC ≥ 0,01)"
    if r.ci_lo > 0:
        return "tín hiệu yếu (CI không chứa 0, ΔAUC < 0,01)"
    return "chưa phát hiện (CI chứa 0)"


def report(summary: pd.DataFrame, dev: pd.DataFrame, groups: dict, seconds: float) -> list[str]:
    def f(x, nd=3):
        return "" if pd.isna(x) else f"{x:+.{nd}f}" if nd and x < 0.5 else f"{x:.{nd}f}"
    L = ["# Bước 3.3 - H1: nội dung có thêm tín hiệu ngoài biến kiểm soát không?", "",
         "Sinh tự động bởi `python -m src.model.h1_ablation` từ `data/results/h1_summary.csv`. "
         f"Tập phát triển {len(dev):,} bài, {N_FOLDS} fold theo user; nhãn vượt kỳ vọng fit trong từng fold; "
         f"PCA({N_PCA}) embedding fit trong từng fold; LightGBM tham số cố định, không tinh chỉnh. "
         f"ΔAUC: bootstrap cặp theo user, {N_BOOT:,} lần, seed {SEED}. Tập giữ lại chưa mở.", "",
         "Đặc trưng theo nhóm (sau khi bỏ gần hằng): " + "; ".join(
             f"{g} {len(c)}" + (f" + {N_PCA} PC" if g in EMBEDDINGS else "") for g, c in groups.items()) + ".", ""]
    for v, title in [("with_duration", "Có thời lượng (bản chính)"), ("no_duration", "Không thời lượng")]:
        s = summary[summary.variant == v].set_index("config")
        a = s.loc["all"]
        L += [f"## {title}", "",
              f"**Kết luận H1:** ΔAUC(all - baseline) = {a.delta_vs_baseline:+.4f} "
              f"(CI95% [{a.ci_lo:+.4f}; {a.ci_hi:+.4f}]) → {verdict(a)}.", "",
              "### Thêm từng nhóm vào baseline", ""]
        rows = [["baseline (chỉ biến kiểm soát)", f"{s.loc['baseline', 'auc']:.4f}", f"{s.loc['baseline', 'auc_fold_sd']:.4f}", "", ""]]
        for name in ["all", *[f"+{g}" for g in groups], "content_only"]:
            r = s.loc[name]
            label = {"all": "all (mọi nhóm)", "content_only": "chỉ nội dung (không biến kiểm soát)"}.get(
                name, f"+ {GROUP_VI.get(name[1:], name[1:])}")
            rows.append([label, f"{r.auc:.4f}", f"{r.auc_fold_sd:.4f}", f"{r.delta_vs_baseline:+.4f}",
                         f"[{r.ci_lo:+.4f}; {r.ci_hi:+.4f}]"])
        L += md_table(["Cấu hình", "AUC (OOF)", "SD giữa fold", "ΔAUC vs baseline", "CI95%"], rows)
        L += ["### Bỏ từng nhóm khỏi mô hình đầy đủ (đóng góp riêng)", "",
              "ΔAUC = AUC(all) - AUC(all trừ nhóm). Dương = nhóm có thông tin không trùng với các nhóm khác.", ""]
        L += md_table(["Nhóm bị bỏ", "AUC", "ΔAUC (all - bỏ nhóm)", "CI95%"],
                      [[GROUP_VI.get(g, g), f"{s.loc[f'all-{g}', 'auc']:.4f}", f"{s.loc[f'all-{g}', 'delta_vs_all']:+.4f}",
                        f"[{s.loc[f'all-{g}', 'all_ci_lo']:+.4f}; {s.loc[f'all-{g}', 'all_ci_hi']:+.4f}]"] for g in groups])
    L += ["## Ghi chú", "",
          "- AUC tính trên dự đoán out-of-fold gộp 5 fold; mỗi fold có ngưỡng nhãn riêng (fit trên fold train).",
          "- Baseline vẫn dùng biến kiểm soát vì nhãn chỉ khử phần tuyến tính/spline của chúng; LightGBM bắt phần phi tuyến còn lại.",
          "- Diễn giải theo hướng tương quan, không nhân quả. `popularity` chưa rõ đo gì.",
          f"- Thời gian chạy: {seconds / 60:.1f} phút.", ""]
    return L


def run(dev: pd.DataFrame, groups: dict, src: LabelSource = SMP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every variant of src: (summary rows, out-of-fold predictions)."""
    sums, preds = [], []
    for v in src.controls:
        print(f"[{v}] training ...", flush=True)
        p = run_variant(dev, v, groups, src=src)
        preds.append(p.assign(pid=dev["pid"], variant=v))
        print(f"[{v}] bootstrap ...", flush=True)
        sums.append(summarize(p, dev, v, src))
    return pd.concat(sums, ignore_index=True), pd.concat(preds, ignore_index=True)


def main() -> None:
    if DATASET != "smp":
        raise SystemExit("h1_ablation runs SMP only; the TikTok run is added after its analysis plan is locked")
    t0 = time.time()
    table = pd.read_parquet(TABLE)
    groups = feature_groups(table)
    dev = smp_dev(table)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary, preds = run(dev, groups)
    summary.to_csv(RESULTS / "h1_summary.csv", index=False)
    preds.to_parquet(RESULTS / "h1_oof.parquet", index=False)
    REPORT.write_text("\n".join(report(summary, dev, groups, time.time() - t0)), encoding="utf-8")
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
