"""Frozen TikTok plan (reports/analysis_plan_tiktok_self.md) section 7: descriptive comparison with SMP.

R-smp only (same specification as SMP); direction and standardized magnitude only:
  * H1: ΔAUC(all - baseline), with and without duration;
  * H2: slope of beat_cut_R at M = 1 in SD units (slope x SD(R) / SD(z)), with and without duration.
Full sets and a harmonised subset: both sets limited to duration <= 90 s and to the common followers range =
intersection of [P5; P95] of log10(followers + 1) over accounts (TikTok) / users (SMP dev); labels refit inside the
folds of the subset (fold_s42 / SMP `fold`). No absolute AUC is reported; SMP holdout never read.
Difference CI: TikTok draw i - SMP draw i (independent account / user bootstraps, 2,000 each, seed 42).
"Không nhất quán với SMP" only if: difference CI excludes 0, on the full set AND the harmonised subset, AND with
and without duration.

    $env:PYTHONUTF8=1; $env:SVV_DATASET='tiktok_self'; .venv\\Scripts\\python.exe -m src.model.t3_compare --plan-locked

The SMP part runs in a child process (`smp-side`, SVV_DATASET=smp) because the model modules bind the dataset at
import. Outputs: data/results_tiktok_self/t3_compare_{smp,tiktok}.parquet / .json; report reports/t3_compare.md.
"""
from __future__ import annotations

import os
import sys

SMP_SIDE = len(sys.argv) > 1 and sys.argv[1] == "smp-side"
if not SMP_SIDE:
    os.environ.setdefault("SVV_DATASET", "tiktok_self")

import argparse
import json
import subprocess
import time

import numpy as np
import pandas as pd

from src.extract.common import DATASET, ROOT, SEED, md_table
from src.labeling.plan_lock import require_plan_lock

OUT = ROOT / "data" / "results_tiktok_self"
REPORT = ROOT / "reports" / "t3_compare.md"
SMP_TABLE = ROOT / "data" / "features" / "model_table.parquet"
TT_TABLE = ROOT / "data" / "features_tiktok_self" / "model_table.parquet"
MAX_DUR = 90
VARIANTS = ("with_duration", "no_duration")


def follower_range() -> dict:
    """Intersection of [P5; P95] of log10(followers + 1), one value per user (SMP dev) / account (TikTok)."""
    smp = pd.read_parquet(SMP_TABLE, columns=["uid", "split", "log_followers"]).query("split == 'dev'")
    tt = pd.read_parquet(TT_TABLE, columns=["uid", "log_followers"])
    out = {}
    for name, d in (("smp", smp), ("tiktok", tt)):
        u = d.groupby("uid")["log_followers"].first()
        out[name] = {"p5": float(u.quantile(0.05)), "p95": float(u.quantile(0.95)), "n_units": int(len(u))}
    out["lo"], out["hi"] = max(out["smp"]["p5"], out["tiktok"]["p5"]), min(out["smp"]["p95"], out["tiktok"]["p95"])
    return out


def harmonise(dev: pd.DataFrame, rng: dict) -> pd.DataFrame:
    keep = dev["log_followers"].between(rng["lo"], rng["hi"]) & (dev["video_duration"] <= MAX_DUR)
    return dev[keep].reset_index(drop=True)


def _record(rows, points, dataset, part, measure, variant, draws, point, **kw):
    rows.append(pd.DataFrame({"dataset": dataset, "set": part, "measure": measure, "variant": variant, "draw": np.arange(len(draws)),
                              "value": draws}))
    points.append({"dataset": dataset, "set": part, "measure": measure, "variant": variant, "point": point, **kw})


# ------------------------------------------------------------------ SMP side (child process, SVV_DATASET=smp)
def smp_side(rng: dict) -> None:
    from sklearn.metrics import roc_auc_score
    import statsmodels.formula.api as smf
    from src.model.bootstrap import ci95, user_bootstrap
    from src.model.features import TABLE, feature_groups
    from src.model.h1_ablation import run_variant
    from src.model.h2_beat import fit, load_sample, slope_at_m1
    from src.model.label_source import SMP, smp_dev
    assert DATASET == "smp"
    table = pd.read_parquet(TABLE)
    groups = feature_groups(table)
    dev = smp_dev(table)
    dev_h = harmonise(dev, rng)
    cfg = {"baseline": (True, []), "all": (True, list(groups))}
    rows, points = [], []

    def h1(pred, d, part, variant):
        y, a, b, u = pred["label"].to_numpy(int), pred["all"].to_numpy(float), pred["baseline"].to_numpy(float), d["uid"].to_numpy()
        def stat(idx):
            if y[idx].min() == y[idx].max():
                return None
            return roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
        dr = user_bootstrap(u, stat)
        _record(rows, points, "smp", part, "h1", variant, dr, roc_auc_score(y, a) - roc_auc_score(y, b),
                n=len(d), n_units=int(d["uid"].nunique()), lo=ci95(dr)[0], hi=ci95(dr)[1])

    oof = pd.read_parquet(ROOT / "data" / "results" / "h1_oof.parquet")
    ref = pd.read_csv(ROOT / "data" / "results" / "h1_summary.csv").query("config == 'all'").set_index("variant")
    for v in VARIANTS:
        p = oof[oof["variant"] == v].set_index("pid").loc[dev["pid"]].reset_index()
        h1(p, dev, "full", v)
        if not np.isclose(points[-1]["lo"], ref.loc[v, "ci_lo"]) or not np.isclose(points[-1]["point"], ref.loc[v, "delta_vs_baseline"]):
            raise SystemExit(f"SMP H1 {v}: recomputed CI differs from data/results/h1_summary.csv")
        print(f"[smp] harmonised H1 {v} ...", flush=True)
        h1(run_variant(dev_h, v, groups, cfg, src=SMP), dev_h, "harmonised", v)

    def h2(s, part):
        s = s.dropna(subset=["beat_cut_R", "M", "z", "cut_rate", "log_duration"]).reset_index(drop=True)
        for v, y, f in (("with_duration", "z", "z ~ beat_cut_R * M + log_duration * M + cut_rate * M"),
                        ("no_duration", "z_nodur", "z_nodur ~ beat_cut_R * M + cut_rate * M")):
            k = s["beat_cut_R"].std() / s[y].std()
            slope = slope_at_m1(fit(s, f))
            dr = user_bootstrap(s["uid"], lambda idx: slope_at_m1(smf.ols(f, s.iloc[idx]).fit())) * k
            _record(rows, points, "smp", part, "h2", v, dr, slope * k, raw_slope=slope, n=len(s),
                    n_units=int(s["uid"].nunique()), lo=ci95(dr)[0], hi=ci95(dr)[1])
    print("[smp] H2 full ...", flush=True)
    h2(load_sample(), "full")
    ref2 = pd.read_csv(ROOT / "data" / "results" / "h2_main.csv").iloc[0]
    full2 = next(p for p in points if p["measure"] == "h2" and p["set"] == "full" and p["variant"] == "with_duration")
    if not np.isclose(full2["raw_slope"], ref2["slope_m1"]):
        raise SystemExit("SMP H2: recomputed slope differs from data/results/h2_main.csv")
    print("[smp] H2 harmonised ...", flush=True)
    h2(load_sample(dev_h), "harmonised")
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "t3_compare_smp.parquet", index=False)
    (OUT / "t3_compare_smp.json").write_text(json.dumps(points, indent=2, default=float), encoding="utf-8")


# ------------------------------------------------------------------ TikTok side
def tiktok_side(rng: dict) -> None:
    from src.model import t3_core as C
    D = C.Data()
    dev = C.Data.main_frame(D)
    dev_h = harmonise(dev, rng)
    rows, points = [], []
    for part, d in (("full", dev), ("harmonised", dev_h)):
        for v in VARIANTS:
            print(f"[tiktok] H1-smp {part} {v} ...", flush=True)
            pred = C.fold_fit(d, "r_smp", v, C.main_cfg(D.groups), D.groups)
            m, dr = C.h1_metrics(pred, light=True)
            _record(rows, points, "tiktok", part, "h1", v, dr[:, 0], m["d_pooled"], n=m["n_videos"],
                    n_units=m["n_accounts"], lo=m["d_pooled_lo"], hi=m["d_pooled_hi"])
        print(f"[tiktok] H2-smp {part} ...", flush=True)
        s = C.h2_sample(d, "r_smp")
        for v in VARIANTS:
            r = C.h2_slope(s, nodur=(v == "no_duration"))
            k = r["sd_x"] / r["sd_z"]
            _record(rows, points, "tiktok", part, "h2", v, r["draws"] * k, r["slope"] * k, raw_slope=r["slope"], n=r["n"],
                    n_units=r["n_accounts"], lo=r["lo"] * k, hi=r["hi"] * k)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "t3_compare_tiktok.parquet", index=False)
    (OUT / "t3_compare_tiktok.json").write_text(json.dumps(points, indent=2, default=float), encoding="utf-8")


# ------------------------------------------------------------------ report
def _h1_notes(P: pd.DataFrame) -> list[str]:
    """A4 (harmonised H1-smp is descriptive, unstable) and B4 (SMP ΔAUC is between-user; pooled R-smp mixes parts)."""
    from src.model import t3_core as C
    met = pd.read_csv(OUT / "t3_h1_metrics.csv").set_index(["label", "variant"]).loc[("r_smp", "with_duration")]
    f, h = P.loc[("tiktok", "full", "h1", "with_duration")], P.loc[("tiktok", "harmonised", "h1", "with_duration")]
    s = P.loc[("smp", "full", "h1", "with_duration")]
    return [f"- Kết quả H1-smp của bộ mới trên tập hài hoà là **mô tả, không thay kết luận H1-smp** (`reports/t3_h1.md` "
            f"mục 2). Bỏ {C.vint(f['n_units'] - h['n_units'])} tài khoản ({C.vint(f['n_units'])} → {C.vint(h['n_units'])}) "
            f"làm ΔAUC (có thời lượng) đổi từ {C.vi(f['point'], 4, True)} thành {C.vi(h['point'], 4, True)} "
            f"(× {C.vi(h['point'] / f['point'], 1)}): đây là dấu hiệu bất ổn do mẫu nhỏ, không phải thêm bằng chứng.",
            f"- Cấu trúc khác nhau: SMP có ~{C.vi(s['n'] / s['n_units'], 2)} bài/user nên ΔAUC của SMP về cơ bản là khác biệt "
            f"**giữa** user; ΔAUC gộp R-smp của bộ mới trộn phần giữa tài khoản ({C.vi(met['d_between'], 3, True)}) và "
            f"phần trong tài khoản ({C.vi(met['d_within'], 3, True)}) (`reports/t3_h1.md` mục 2), nên một phần khoảng "
            "cách với SMP có thể do khác cấu trúc dữ liệu."]


def report(rng: dict, seconds: float | None) -> None:
    from src.model import t3_core as C
    draws = pd.concat([pd.read_parquet(OUT / f"t3_compare_{d}.parquet") for d in ("smp", "tiktok")])
    pts = pd.DataFrame(json.loads((OUT / "t3_compare_smp.json").read_text(encoding="utf-8"))
                       + json.loads((OUT / "t3_compare_tiktok.json").read_text(encoding="utf-8")))
    P = pts.set_index(["dataset", "set", "measure", "variant"])
    L = ["# So sánh mô tả với SMP (kế hoạch mục 7)", "",
         f"Sinh tự động bởi `{C.CMD.format(mod='t3_compare')}` từ `data/results_tiktok_self/t3_compare_*.parquet` "
         "(kế hoạch khoá; sha256 kiểm trước khi chạy). **Chỉ mô tả** (mục 4.2), nhãn R-smp cùng đặc tả với SMP. "
         "Chỉ so **hướng và độ lớn chuẩn hoá** (ΔAUC; độ dốc H2 theo SD), không so AUC tuyệt đối, không gộp hai bộ. "
         "Không diễn giải là \"đã thay đổi theo thời gian\": không tách được thời gian khỏi khác biệt lấy mẫu và thước đo "
         "(SMP: `popularity` chưa rõ định nghĩa, ~1 bài/user; bộ mới: log lượt xem, 117 tài khoản chọn tay, followers hiện tại). "
         "R-acc không có bản SMP nên không xuất hiện ở đây. Tương quan, không nhân quả. "
         "Các chỗ kế hoạch chưa rõ và cách hiểu khi chạy (ghi chú thực thi) được tổng hợp ở "
         "`reports/analysis_plan_tiktok_self_appendix.md`.", "",
         "## 1. Tập hài hoà", "",
         f"- Thời lượng ≤ {MAX_DUR} s ở cả hai bộ.",
         f"- log10(followers + 1): SMP (dev, {C.vint(rng['smp']['n_units'])} user) P5 {C.vi(rng['smp']['p5'], 3)}, P95 "
         f"{C.vi(rng['smp']['p95'], 3)}; bộ mới ({C.vint(rng['tiktok']['n_units'])} tài khoản) P5 {C.vi(rng['tiktok']['p5'], 3)}, "
         f"P95 {C.vi(rng['tiktok']['p95'], 3)} → khoảng chung [{C.vi(rng['lo'], 3)}; {C.vi(rng['hi'], 3)}] "
         f"(≈ {C.vint(10 ** rng['lo'])} đến {C.vint(10 ** rng['hi'])} followers).", ""]
    for p in ("full", "harmonised"):
        h = P.xs((p, "h1", "with_duration"), level=("set", "measure", "variant"))
        L += [f"- {'Toàn bộ' if p == 'full' else 'Hài hoà'}: SMP {C.vint(h.loc['smp', 'n'])} bài / {C.vint(h.loc['smp', 'n_units'])} user; "
              f"bộ mới {C.vint(h.loc['tiktok', 'n'])} video / {C.vint(h.loc['tiktok', 'n_units'])} tài khoản."]
    L += ["", "Nhãn và ngưỡng fit lại trong fold của tập hài hoà (SMP: cột `fold` của tập phát triển; bộ mới: `fold_s42`). "
          "Tập giữ lại của SMP không được đọc.", ""]
    verdicts = {}
    for meas, title, unit in (("h1", "H1: ΔAUC (all - baseline)", 4), ("h2", "H2: độ dốc `beat_cut_R` tại M = 1, theo SD (độ dốc × SD R / SD z)", 3)):
        rows, diff_ex = [], {}
        for p in ("full", "harmonised"):
            for v in VARIANTS:
                t, s = P.loc[("tiktok", p, meas, v)], P.loc[("smp", p, meas, v)]
                dt = draws.query("dataset == 'tiktok' and set == @p and measure == @meas and variant == @v")["value"].to_numpy()
                ds = draws.query("dataset == 'smp' and set == @p and measure == @meas and variant == @v")["value"].to_numpy()
                k = min(len(dt), len(ds))
                dd = dt[:k] - ds[:k]
                lo, hi = np.quantile(dd, [0.025, 0.975])
                diff_ex[(p, v)] = lo > 0 or hi < 0
                rows.append([("Toàn bộ" if p == "full" else "Hài hoà"), C.VARIANT_VI[v],
                             f"{C.vi(t['point'], unit, True)} {C.fmt_ci(t['lo'], t['hi'], unit)}",
                             f"{C.vi(s['point'], unit, True)} {C.fmt_ci(s['lo'], s['hi'], unit)}",
                             "cùng" if np.sign(t["point"]) == np.sign(s["point"]) else "**ngược**",
                             f"{C.vi(t['point'] - s['point'], unit, True)} {C.fmt_ci(lo, hi, unit)}",
                             "có" if diff_ex[(p, v)] else "không"])
        incons = all(diff_ex.values())
        verdicts[meas] = incons
        L += [f"## {'2' if meas == 'h1' else '3'}. {title}", ""]
        L += md_table(["Tập", "Bản", "Bộ mới [CI95%]", "SMP [CI95%]", "Hướng", "Khác biệt (mới - SMP) [CI95%]",
                       "CI khác biệt không chứa 0"], rows)
        if incons:
            msg = ("**Không nhất quán với SMP**: khác biệt có CI không chứa 0 ở cả toàn bộ và tập hài hoà, cả bản có và không "
                   "thời lượng.")
        elif any(diff_ex.values()):
            msg = ("**Không đủ điều kiện gọi là \"không nhất quán với SMP\"**: khác biệt có CI không chứa 0 ở một số ô nhưng không "
                   "đủ cả ba điều kiện (toàn bộ và hài hoà, có và không thời lượng).")
        else:
            msg = "**Không thấy khác biệt có CI không chứa 0** ở ô nào; không gọi là \"không nhất quán với SMP\"."
        L += [msg, ""]
        if meas == "h1":
            L += [*_h1_notes(P), ""]
        L += ["\"Hướng\" so dấu của ước lượng điểm; khi CI của một bộ chứa 0 thì hướng của bộ đó chưa xác định, "
              "nên \"ngược\" ở dòng đó không phải bằng chứng về hướng trái nhau.", ""]
    L += ["## 4. Mức tin cậy và ghi chú thực thi", "",
          "- Mức tin cậy: **Low** (khác đại lượng nhãn, khác cách chọn mẫu, số đơn vị độc lập của bộ mới nhỏ).",
          "- CI của khác biệt: lần rút bootstrap i của bộ mới trừ lần rút i của SMP (hai bộ bootstrap độc lập, mỗi bộ 2.000 lần, "
          "seed 42; cắt về số lần rút hợp lệ ít hơn nếu có lần rút bị bỏ vì một lớp).",
          "- Kế hoạch ghi \"so lại\" trên tập hài hoà mà không nói rõ cách nhãn: hiểu là chạy lại toàn bộ phân tích (nhãn, ngưỡng, "
          "PCA, mô hình) trên tập con, như các độ nhạy theo tập con (mục 6).",
          "- Kế hoạch không nói H2 có cần tập hài hoà không: chạy cả H1 và H2 trên tập hài hoà. Bản không thời lượng của H2 dùng "
          "`z_nodur ~ beat_cut_R * M + cut_rate * M` (như `p3_h2.md`). Độ dốc chuẩn hoá = độ dốc × SD(R) / SD(z) của chính mẫu đó.",
          "- Phân vị followers tính trên một giá trị mỗi user/tài khoản (SMP: tập phát triển, không đọc tập giữ lại).",
          "- Số liệu SMP toàn bộ được tính lại từ `data/results/h1_oof.parquet` và `h2_beat.load_sample` và đối chiếu khớp với "
          "`data/results/h1_summary.csv`, `h2_main.csv`.", ""]
    if seconds is not None:
        L += [f"- Thời gian chạy: {C.vi(seconds / 60, 1)} phút.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")
    (OUT / "t3_compare_verdict.json").write_text(json.dumps({"range": rng, "inconsistent": verdicts}, indent=2), encoding="utf-8")
    print("report ->", REPORT)


def main() -> None:
    if SMP_SIDE:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--plan-locked", action="store_true")
        ap.add_argument("--range-json", required=True)
        a = ap.parse_args()
        if not a.plan_locked:
            raise SystemExit("pass --plan-locked")
        require_plan_lock()
        smp_side(json.loads(a.range_json))
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan-locked", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    if not a.plan_locked:
        raise SystemExit("confirmatory analysis runs only under the frozen plan: pass --plan-locked")
    require_plan_lock()
    rng = follower_range()
    t0 = time.time()
    if not a.report_only:
        env = {**os.environ, "SVV_DATASET": "smp", "PYTHONUTF8": "1"}
        r = subprocess.run([sys.executable, "-m", "src.model.t3_compare", "smp-side", "--plan-locked",
                            "--range-json", json.dumps(rng)], cwd=ROOT, env=env)
        if r.returncode:
            raise SystemExit("SMP side failed")
        tiktok_side(rng)
    report(rng, None if a.report_only else time.time() - t0)


if __name__ == "__main__":
    main()
