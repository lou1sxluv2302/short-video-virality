"""Frozen TikTok plan (reports/analysis_plan_tiktok_self.md) sections 4.3-4.5: H1-acc (main) and H1-smp (secondary).

* Labels fit inside each fold (R-acc: AccLabeler on d; R-smp: ExpectedLabeler on log10 views), fold_s42.
* Controls (plan 4.1): H1-acc log_followers + log_duration + log_age; H1-smp log_followers + post_day + log_duration;
  no-duration variants drop log_duration (label and baseline).
* Full ablation table (secondary) with h1_ablation.summarize; main metrics of plan 4.3 on all vs baseline:
  pooled / between / within / per-account-mean ΔAUC, Δρ (LightGBM regression on z_acc), MDE; repeat splits
  fold_s43..s46 on the main (with-duration) version.

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.t3_h1 --plan-locked
    ... --report-only     # rewrite reports/t3_h1.md from data/results_tiktok_self/ without refitting

Outputs in data/results_tiktok_self/: t3_h1_ablation.csv, t3_h1_metrics.csv, t3_h1_seeds.csv, t3_h1_oof.parquet,
t3_h1_boot.parquet. Report: reports/t3_h1.md.
"""
from __future__ import annotations

import os

os.environ.setdefault("SVV_DATASET", "tiktok_self")

import json
import time

import numpy as np
import pandas as pd

from src.extract.common import ROOT, SEED, md_table
from src.model import t3_core as C
from src.model.h1_ablation import GROUP_VI, N_PCA, run_variant, summarize
from src.model.features import EMBEDDINGS

REPORT = ROOT / "reports" / "t3_h1.md"
F_ABL, F_MET, F_SEED = C.OUT / "t3_h1_ablation.csv", C.OUT / "t3_h1_metrics.csv", C.OUT / "t3_h1_seeds.csv"
F_OOF, F_BOOT, F_META = C.OUT / "t3_h1_oof.parquet", C.OUT / "t3_h1_boot.parquet", C.OUT / "t3_h1_meta.json"
SMP_H1 = ROOT / "data" / "results" / "h1_summary.csv"
APPENDIX = "reports/analysis_plan_tiktok_self_appendix.md"
LABEL_COLS = {("r_acc", "with_duration"): ("label_acc", "z_acc"), ("r_acc", "no_duration"): ("label_acc_nodur", "z_acc_nodur"),
              ("r_smp", "with_duration"): ("label_smp", "z_smp"), ("r_smp", "no_duration"): ("label_smp_nodur", "z_smp_nodur")}


def run() -> None:
    t0 = time.time()
    D = C.Data()
    dev = D.main_frame()
    groups = D.groups
    cfg = C.configs(list(groups))
    lab_file = pd.read_parquet(C.ROOT / "data" / "labels_tiktok_self" / "labels.parquet").set_index("pid").loc[dev["pid"]]
    abl, mets, oofs, boots = [], [], [], []
    for label in ("r_acc", "r_smp"):
        for variant in ("with_duration", "no_duration"):
            print(f"[{label} {variant}] fitting {len(cfg)} configurations ...", flush=True)
            reg = ("baseline", "all") if label == "r_acc" else ()
            pred = C.fold_fit(dev, label, variant, cfg, groups, reg=reg)
            lc, zc = LABEL_COLS[(label, variant)]
            if not ((pred["label"].to_numpy() == lab_file[lc].to_numpy()).all()
                    and np.allclose(pred["z"].to_numpy(float), lab_file[zc].to_numpy(float))):
                raise SystemExit(f"{label} {variant}: OOF labels differ from the section 5 labels file")
            if label == "r_acc" and variant == "with_duration":   # same predictions as the SMP code path
                ref = run_variant(dev, variant, groups, C.main_cfg(groups), src=C.SRC[label])
                for c in ("label", "baseline", "all"):
                    if not np.allclose(ref[c].to_numpy(float), pred[c].to_numpy(float)):
                        raise SystemExit(f"fold_fit differs from h1_ablation.run_variant ({c})")
            print(f"[{label} {variant}] bootstrap ...", flush=True)
            s = summarize(pred[["label", *cfg]], dev, variant, C.SRC[label])
            abl.append(s.assign(label=label))
            m, dr = C.h1_metrics(pred, rho=(label == "r_acc"))
            mets.append({"label": label, "variant": variant, "fold": C.FOLD, **m, **C.h1_verdict(m)})
            names = ["pooled", "per_account", "between", "within"] + (["rho"] if label == "r_acc" else [])
            boots.append(pd.DataFrame(dr, columns=[f"d_{n}" for n in names]).assign(label=label, variant=variant))
            oofs.append(pred.assign(label_kind=label, variant=variant))
    seeds = []
    for label in ("r_acc", "r_smp"):
        for fold in C.FOLD_SEEDS:
            if fold == C.FOLD:
                m = next(x for x in mets if x["label"] == label and x["variant"] == "with_duration")
            else:
                print(f"[{label}] repeat split {fold} ...", flush=True)
                pred = C.fold_fit(dev, label, "with_duration", C.main_cfg(groups), groups, fold=fold)
                m, _ = C.h1_metrics(pred, light=True)
                m = {**m, **C.h1_verdict(m)}
            seeds.append({"label": label, "fold": fold, **{k: m[k] for k in
                          ("d_pooled", "d_pooled_lo", "d_pooled_hi", "d_per_account", "d_per_account_lo",
                           "d_per_account_hi", "c3", "weak", "c4")}})
    pd.concat(abl, ignore_index=True).to_csv(F_ABL, index=False)
    pd.DataFrame(mets).to_csv(F_MET, index=False)
    pd.DataFrame(seeds).to_csv(F_SEED, index=False)
    pd.concat(oofs, ignore_index=True).to_parquet(F_OOF, index=False)
    pd.concat(boots, ignore_index=True).to_parquet(F_BOOT, index=False)
    F_META.write_text(json.dumps({"seconds": time.time() - t0, "dropped": D.dropped,
                                  "groups": {g: len(c) for g, c in groups.items()},
                                  "n_videos": len(dev), "n_accounts": int(dev["handle"].nunique())}, indent=2),
                      encoding="utf-8")


# ------------------------------------------------------------------ report
def _main_table(m: pd.Series, rho: bool) -> list[str]:
    rows = []
    for nm, title in [("pooled", "Gộp (mọi video)"), ("between", "Giữa tài khoản (p̄_a)"),
                      ("within", "Trong tài khoản (p - p̄_a, gộp)"),
                      ("per_account", f"Trung bình theo tài khoản (trọng số n_dương × n_âm; {C.vint(m['n_accounts_both'])} tài khoản có cả hai lớp)")]:
        rows.append([title, C.vi(m[f"{nm}_baseline"], 4), C.vi(m[f"{nm}_all"], 4), C.vi(m[f"d_{nm}"], 4, True),
                     C.fmt_ci(m[f"d_{nm}_lo"], m[f"d_{nm}_hi"], 4)])
    if rho:
        rows.append(["Spearman ρ (LightGBM hồi quy trên z_acc)", C.vi(m["rho_baseline"], 4), C.vi(m["rho_all"], 4),
                     C.vi(m["d_rho"], 4, True), C.fmt_ci(m["d_rho_lo"], m["d_rho_hi"], 4)])
    return md_table(["Thước đo", "baseline", "all", "Δ (all - baseline)", "CI95% bootstrap theo tài khoản"], rows)


def _ablation(s: pd.DataFrame, groups: list[str]) -> list[str]:
    s = s.set_index("config")
    rows = [["baseline (chỉ biến kiểm soát)", C.vi(s.loc["baseline", "auc"], 4), C.vi(s.loc["baseline", "auc_fold_sd"], 4), "", ""]]
    for name in ["all", *[f"+{g}" for g in groups], "content_only"]:
        r = s.loc[name]
        lbl = {"all": "all (mọi nhóm)", "content_only": "chỉ nội dung (không biến kiểm soát)"}.get(
            name, f"+ {GROUP_VI.get(name[1:], name[1:])}")
        rows.append([lbl, C.vi(r.auc, 4), C.vi(r.auc_fold_sd, 4), C.vi(r.delta_vs_baseline, 4, True),
                     C.fmt_ci(r.ci_lo, r.ci_hi, 4)])
    L = md_table(["Cấu hình", "AUC (OOF)", "SD giữa fold", "ΔAUC vs baseline", "CI95%"], rows)
    L += ["Bỏ từng nhóm khỏi mô hình đầy đủ: ΔAUC = AUC(all) - AUC(all trừ nhóm).", ""]
    L += md_table(["Nhóm bị bỏ", "AUC", "ΔAUC (all - bỏ nhóm)", "CI95%"],
                  [[GROUP_VI.get(g, g), C.vi(s.loc[f"all-{g}", "auc"], 4), C.vi(s.loc[f"all-{g}", "delta_vs_all"], 4, True),
                    C.fmt_ci(s.loc[f"all-{g}", "all_ci_lo"], s.loc[f"all-{g}", "all_ci_hi"], 4)] for g in groups])
    return L


def _rho_text(a: pd.Series, b: pd.Series, v: dict) -> str:
    """A3 wording of Δρ (plan 4.3 item 5: the conclusion follows ΔAUC)."""
    s = f"Δρ (thước đo liên tục) = {C.vi(a['d_rho'], 4, True)} (CI95% {C.fmt_ci(a['d_rho_lo'], a['d_rho_hi'], 4)})"
    if not v.get("rho_conflict"):
        return s + ": cùng chiều kết luận với ΔAUC."
    pos = a["d_rho_lo"] > 0
    s += (f": Δρ {'dương' if pos else 'âm'}, CI không chứa 0, nhưng"
          + (f" một phần do ρ của baseline âm ({C.vi(a['rho_baseline'], 3, True)});" if a["rho_baseline"] < 0 else "")
          + f" ρ mô hình đầy đủ chỉ {C.vi(a['rho_all'], 3)}")
    nd_zero = b["d_rho_lo"] <= 0 <= b["d_rho_hi"]
    s += (f" và không lặp lại ở bản không thời lượng (Δρ {C.vi(b['d_rho'], 3, True)} {C.fmt_ci(b['d_rho_lo'], b['d_rho_hi'])})"
          if nd_zero else
          f"; bản không thời lượng Δρ {C.vi(b['d_rho'], 3, True)} {C.fmt_ci(b['d_rho_lo'], b['d_rho_hi'])}")
    return s + "; theo kế hoạch mục 4.3 khoản 5, kết luận theo ΔAUC."


def _conf_text() -> str:
    """A2: final confidence after the robustness rule of reports/t3_sensitivity.md (read from its result file)."""
    from src.model.t3_sensitivity import F_ALL as F_SENS, conf_h1_text, robustness
    if not F_SENS.exists():
        return "Mức tin cậy: chờ kết quả độ nhạy (`reports/t3_sensitivity.md`)."
    return (conf_h1_text(robustness()) + " Lý do khác: một bộ dữ liệu, 117 tài khoản chọn tay; điểm mạnh: đặc tả ghi trước "
            "và không chọn mô hình trên bộ này. Chi tiết quy tắc bền: `reports/t3_sensitivity.md`.")


def _structure_text(r: pd.Series) -> str:
    """B4: SMP ΔAUC is essentially between-user; the pooled R-smp ΔAUC here mixes between and within parts."""
    smp = pd.read_parquet(ROOT / "data" / "features" / "model_table.parquet", columns=["uid", "split"]).query("split == 'dev'")
    ppu = len(smp) / smp["uid"].nunique()
    return (f"Lưu ý cấu trúc: SMP có ~{C.vi(ppu, 2)} bài/user nên ΔAUC của SMP về cơ bản là khác biệt **giữa** user; ΔAUC gộp "
            f"R-smp của bộ mới trộn phần giữa tài khoản ({C.vi(r['d_between'], 3, True)}) và phần trong tài khoản "
            f"({C.vi(r['d_within'], 3, True)}) (bảng bên dưới), nên một phần khoảng cách với SMP có thể do khác cấu trúc dữ "
            "liệu, không chỉ do khác độ lớn tín hiệu.")


def report() -> None:
    met = pd.read_csv(F_MET)
    abl = pd.read_csv(F_ABL)
    seeds = pd.read_csv(F_SEED)
    meta = json.loads(F_META.read_text(encoding="utf-8"))
    smp = pd.read_csv(SMP_H1).query("config == 'all'").set_index("variant")
    groups = list(meta["groups"])
    M = {(r.label, r.variant): r for r in met.itertuples(index=False)}
    M = {k: pd.Series(v._asdict()) for k, v in M.items()}
    a = M[("r_acc", "with_duration")]
    L = ["# Bộ TikTok tự thu - H1-acc (chính) và H1-smp (phụ)", "",
         f"Sinh tự động bởi `{C.CMD.format(mod='t3_h1')}` từ `data/results_tiktok_self/t3_h1_*.csv` "
         "(kế hoạch khoá `reports/analysis_plan_tiktok_self.md`, mục 4.1-4.5; sha256 kiểm theo `PLAN.md` mục 7 trước khi chạy). "
         f"{C.vint(meta['n_videos'])} video / {C.vint(meta['n_accounts'])} tài khoản; GroupKFold 5 fold theo tài khoản "
         f"(`{C.FOLD}`, file fold đã băm). Nhãn, ngưỡng 20% và PCA({N_PCA}) embedding fit trong fold train; hàng train của "
         "fold k nhận nhãn từ labeler fit trên phần train của chính fold k. LightGBM tham số cố định như SMP, không tinh chỉnh. "
         f"CI: bootstrap cặp theo tài khoản, {C.vint(C.N_BOOT)} lần, seed {SEED}, mọi thước đo dùng cùng các lần rút. "
         "Không có tập giữ lại (D-T2). Diễn giải theo hướng **tương quan, không nhân quả**. Không gọi tên tài khoản. "
         f"Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở `{APPENDIX}`.", "",
         "Đặc trưng (bỏ gần hằng trên 2.812 video: " + ", ".join(f"`{c}`" for c in meta["dropped"]) + "): "
         + "; ".join(f"{g} {n}" + (f" + {N_PCA} PC" if g in EMBEDDINGS else "") for g, n in meta["groups"].items()) + ". "
         "Biến kiểm soát: H1-acc log(followers), log(thời lượng), log(tuổi bài); H1-smp log(followers), ngày đăng, "
         "log(thời lượng). Bản không thời lượng bỏ log(thời lượng) khỏi nhãn và baseline.", "",
         "## 1. H1-acc - tuyên bố chính (nhãn R-acc, có thời lượng)", ""]
    v = C.h1_verdict(a)
    sd = seeds.query("label == 'r_acc'")
    L += [f"**Kết luận:** ΔAUC gộp (all - baseline) = **{C.vi(a['d_pooled'], 4, True)}** "
          f"(CI95% {C.fmt_ci(a['d_pooled_lo'], a['d_pooled_hi'], 4)}); ΔAUC trung bình theo tài khoản = "
          f"**{C.vi(a['d_per_account'], 4, True)}** (CI95% {C.fmt_ci(a['d_per_account_lo'], a['d_per_account_hi'], 4)}) "
          f"→ {C.h1_verdict_text(a)}."
          + (f" CI bootstrap theo tài khoản không tính biến thiên do cách chia fold: qua 5 seed chia fold (mục 1.3) cận trên "
             f"lên tới {C.vi(sd['d_pooled_hi'].max(), 4, True)}, nên mức loại trừ thực tế là khoảng "
             f"{C.vi(round(a['d_pooled_hi'], 2), 2)}-{C.vi(round(sd['d_pooled_hi'].max(), 2), 2)}."
             if not (v["c3"] or v["weak"]) else ""), "",
          f"- Tiêu chí (3) \"có tín hiệu\" (CI ΔAUC gộp không chứa 0 và ≥ 0,01): **{'đạt' if v['c3'] else 'không đạt'}**"
          + (" (tín hiệu yếu)" if v["weak"] else "") + ".",
          f"- Tiêu chí (4) \"nội dung giúp đoán video vượt chính tài khoản\" (thêm: CI ΔAUC trung bình theo tài khoản không chứa 0): "
          f"**{'đạt' if v['c4'] else 'không đạt'}**.",
          f"- MDE (lực 80%, α = 5%) = 2,8 × SD bootstrap của ΔAUC gộp = 2,8 × {C.vi(a['boot_sd_pooled'], 4)} = "
          f"**{C.vi(a['mde'], 3)}** (ước trước trong kế hoạch: 0,06-0,08, Low).",
          f"- Lặp chia fold (5 seed, `fold_s42..s46`, bản chính): ΔAUC gộp từ {C.vi(sd['d_pooled'].min(), 4, True)} đến "
          f"{C.vi(sd['d_pooled'].max(), 4, True)}; tiêu chí (3) đạt ở {C.vint(sd['c3'].sum())}/5 seed, (4) ở "
          f"{C.vint(sd['c4'].sum())}/5 seed. Kết luận theo seed 42"
          + ("." if sd["c3"].nunique() == 1 and sd["c4"].nunique() == 1 else
             "; **có seed khác đổi kết luận** (xem bảng mục 1.3)."),
          f"- {_rho_text(a, M[('r_acc', 'no_duration')], v)}",
          f"- {_conf_text()}", "",
          "### 1.1. Thước đo theo mục 4.3", ""]
    L += _main_table(a, rho=True)
    L += ["Ghi chú: AUC giữa tài khoản dùng trung bình dự đoán của tài khoản gán cho mọi video của nó; AUC trong tài khoản dùng "
          "độ lệch của dự đoán so với trung bình tài khoản, gộp mọi video. AUC của R-acc thấp hơn SMP là điều dự kiến "
          "(chủ đề tài khoản đã bị trừ), không đặt cạnh SMP (mục 1, N-11).", "",
          "### 1.2. Bản không thời lượng (phụ)", ""]
    b = M[("r_acc", "no_duration")]
    vb = C.h1_verdict(b)
    L += [f"ΔAUC gộp = {C.vi(b['d_pooled'], 4, True)} (CI95% {C.fmt_ci(b['d_pooled_lo'], b['d_pooled_hi'], 4)}); "
          f"trung bình theo tài khoản = {C.vi(b['d_per_account'], 4, True)} "
          f"(CI95% {C.fmt_ci(b['d_per_account_lo'], b['d_per_account_hi'], 4)}); MDE {C.vi(b['mde'], 3)} → "
          f"{C.h1_verdict_text(b)}. Tiêu chí (3) {'đạt' if vb['c3'] else 'không đạt'}, (4) {'đạt' if vb['c4'] else 'không đạt'}."
          + (" CI bootstrap không tính biến thiên do cách chia fold (bản này không lặp chia fold; ở bản chính, cận trên qua "
             f"5 seed cao hơn seed 42 tới {C.vi(sd['d_pooled_hi'].max() - a['d_pooled_hi'], 4)}, mục 1.3)." if not (vb["c3"] or vb["weak"]) else ""), ""]
    L += _main_table(b, rho=True)
    L += ["### 1.3. Lặp chia fold (bản chính, chỉ `all` và `baseline`)", ""]
    L += md_table(["Cột fold", "ΔAUC gộp", "CI95%", "ΔAUC TB theo tài khoản", "CI95%", "(3)", "(4)"],
                  [[f"`{r.fold}`" + (" (chính)" if r.fold == C.FOLD else ""), C.vi(r.d_pooled, 4, True),
                    C.fmt_ci(r.d_pooled_lo, r.d_pooled_hi, 4), C.vi(r.d_per_account, 4, True),
                    C.fmt_ci(r.d_per_account_lo, r.d_per_account_hi, 4), "đạt" if r.c3 else "không",
                    "đạt" if r.c4 else "không"] for r in sd.itertuples()])
    L += ["### 1.4. Bảng cấu hình đầy đủ (phụ, khám phá, không hiệu chỉnh đa kiểm định)", ""]
    for var in ("with_duration", "no_duration"):
        L += [f"**R-acc, {C.VARIANT_VI[var]}**", ""]
        L += _ablation(abl.query("label == 'r_acc' and variant == @var"), groups)

    L += ["## 2. H1-smp - kiểm tra tính nhất quán với SMP (phụ)", "",
          "Nhãn R-smp (log10 lượt xem ~ spline log(followers) + ngày đăng + log(thời lượng), chia độ phân tán theo followers), "
          "cùng thước đo 1-3 của mục 4.3. (a) cùng dấu với SMP và CI không chứa 0; (b) ước lượng điểm của SMP nằm trong CI "
          "của bộ mới. \"Nhất quán\" = (a) đạt; \"nhất quán cả về độ lớn\" = (a) và (b) đạt. Lưu ý: followers ở đây ghi lúc "
          "sàng lọc (hiện tại); ~117 tài khoản so với ~3.400 user ở SMP. SMP dùng `popularity`, bộ này dùng log lượt xem.", ""]
    rows = []
    for var in ("with_duration", "no_duration"):
        r = M[("r_smp", var)]
        ref = float(smp.loc[var, "delta_vs_baseline"])
        ca = (np.sign(r["d_pooled"]) == np.sign(ref)) and (r["d_pooled_lo"] > 0 or r["d_pooled_hi"] < 0)
        cb = r["d_pooled_lo"] <= ref <= r["d_pooled_hi"]
        rows.append([C.VARIANT_VI[var], C.vi(r["d_pooled"], 4, True), C.fmt_ci(r["d_pooled_lo"], r["d_pooled_hi"], 4),
                     C.vi(ref, 4, True), "đạt" if ca else "không", "đạt" if cb else "không",
                     "nhất quán cả về độ lớn" if ca and cb else "nhất quán" if ca else "chưa nhất quán"])
    L += md_table(["Bản", "ΔAUC gộp (bộ mới)", "CI95%", "SMP (điểm)", "(a)", "(b)", "Kết luận"], rows)
    L += [_structure_text(M[("r_smp", "with_duration")]), ""]
    L += ["Thước đo giữa / trong tài khoản (phụ):", ""]
    for var in ("with_duration", "no_duration"):
        r = M[("r_smp", var)]
        L += [f"**R-smp, {C.VARIANT_VI[var]}** (MDE {C.vi(r['mde'], 3)})", ""]
        L += _main_table(r, rho=False)
    ss = seeds.query("label == 'r_smp'")
    L += [f"Lặp chia fold (bản có thời lượng): ΔAUC gộp từ {C.vi(ss['d_pooled'].min(), 4, True)} đến "
          f"{C.vi(ss['d_pooled'].max(), 4, True)}; tiêu chí (3) đạt ở {C.vint(ss['c3'].sum())}/5 seed"
          + (f" (seed 42 {'đạt' if bool(ss.loc[ss['fold'] == C.FOLD, 'c3'].iloc[0]) else 'không đạt'}), tức **có seed khác đổi "
             "kết luận**; kết luận vẫn theo seed 42." if ss["c3"].nunique() > 1 else ". Kết luận theo seed 42."), "",
          *md_table(["Cột fold", "ΔAUC gộp", "CI95%", "(3)"],
                   [[f"`{r.fold}`", C.vi(r.d_pooled, 4, True), C.fmt_ci(r.d_pooled_lo, r.d_pooled_hi, 4),
                     "đạt" if r.c3 else "không"] for r in ss.itertuples()]),
          "Mức tin cậy của H1-smp: **Low-Medium** (followers hiện tại, số đơn vị độc lập nhỏ, khác đại lượng nhãn).", "",
          "### 2.1. Bảng cấu hình đầy đủ R-smp (phụ, khám phá, không hiệu chỉnh đa kiểm định)", ""]
    for var in ("with_duration", "no_duration"):
        L += [f"**R-smp, {C.VARIANT_VI[var]}**", ""]
        L += _ablation(abl.query("label == 'r_smp' and variant == @var"), groups)
    L += ["## 3. Ghi chú thực thi", "",
          "- Nhãn OOF và z trong lần chạy này được đối chiếu với `data/labels_tiktok_self/labels.parquet` (mục 5) và dự đoán "
          "`all`/`baseline` của R-acc được đối chiếu với `h1_ablation.run_variant` (đường code SMP): khớp.",
          "- Lặp chia fold: hiểu \"bản chính\" là bản có thời lượng; chỉ chạy `all` và `baseline` (đủ cho ΔAUC); CI và tiêu chí "
          "(3)/(4) tính kèm để biết seed khác có đổi kết luận không.",
          "- Bảng cấu hình đầy đủ của R-smp không nằm trong danh sách mục 4.3 (chỉ ghi cho R-acc) → gắn nhãn khám phá.",
          "- Tiêu chí (4): \"CI không chứa 0\" hiểu là cận dưới > 0 (nội dung *giúp* đoán).",
          "- Δρ: \"mâu thuẫn\" = ΔAUC gộp và Δρ khác nhau về việc CI nằm hẳn trên 0 (hoặc hẳn dưới 0).",
          f"- Thời gian chạy: {C.vi(meta['seconds'] / 60, 1)} phút.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    a = C.locked_args(__doc__.split("\n")[0], lambda ap: ap.add_argument("--report-only", action="store_true"))
    if not a.report_only:
        run()
    report()


if __name__ == "__main__":
    main()
