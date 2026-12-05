"""Step 2 (PLAN.md): the "beyond expectation" label (nhãn B) and the data split.

* Split: holdout = posts after the 85th percentile of post time whose user has no earlier post;
  late posts of users who also posted before the cutoff are excluded from both parts (no user
  overlap, strict time order). Dev posts get a 5-fold GroupKFold by user (seed 42).
* ExpectedLabeler (main, decision D4 2026-12-03): raw `popularity` ~ cubic B-spline of
  log10(followers+1) (knots at min/median/max of the training fold, linear extrapolation)
  + post day + log(duration); |residual| ~ the same spline -> scale; z = residual / scale.
  label = z >= the training fold's (1 - top) quantile of z. `popularity` has a ceiling (~13.35),
  so a straight line over-predicts at both ends and the spread narrows for big accounts; the
  linear version (kind="linear", the 2026-12-01 definition) leaves the label tied to followers
  (positive rate 15% / ~30% / 5.5% at low / mid / top follower deciles) and is kept for comparison.
* Fit on the training part of a fold only.

The holdout's popularity is never read by this script, not even for the report: load_base(with_label=True)
drops holdout rows right after parsing the popularity file; load_holdout_popularity() is for src.model.p3_holdout only.

    python -m src.labeling.expected_label        # writes data/labels/split.parquet + report
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer

from src.extract.common import LABELS, RAW, ROOT, SEED, md_table

SPLIT_FILE = LABELS / "split.parquet"
REPORT = ROOT / "reports" / "p2_expected_label.md"
HOLDOUT_QUANTILE = 0.85
N_FOLDS = 5
TOP = 0.20
ORIGIN = pd.Timestamp("2022-01-01")  # fixed, so the post-day feature does not depend on the data
CONTROLS = {"with_duration": ["post_day", "log_duration"], "no_duration": ["post_day"]}


# ------------------------------------------------------------------ data
def _read_train(name: str) -> pd.DataFrame:
    return pd.read_json(RAW / "train" / f"SMP-Video_anonymized_{name}_train.jsonl", lines=True)


def _holdout_pids() -> set:
    """pids of the holdout per split.parquet (refuses to guess if the split file is missing)."""
    if not SPLIT_FILE.exists():
        raise SystemExit(f"{SPLIT_FILE} missing: the split must exist before any popularity is read")
    s = pd.read_parquet(SPLIT_FILE, columns=["pid", "split"])
    return set(s.loc[s["split"] == "holdout", "pid"])


def _popularity(keep_holdout: bool) -> pd.DataFrame:
    """pid + popularity. keep_holdout=False: holdout rows are dropped right after the file is parsed,
    before anything else sees them; keep_holdout=True: holdout rows ONLY (load_holdout_popularity)."""
    pop = _read_train("popularity")[["pid", "popularity"]]
    hold = pop["pid"].isin(_holdout_pids())
    pop = pop[hold] if keep_holdout else pop[~hold]
    return pop.reset_index(drop=True)


def load_base(with_label: bool = False) -> pd.DataFrame:
    """One row per train post: ids, post time and the control variables (no label unless asked).

    with_label=True adds `popularity` for the dev and excluded posts only: the holdout rows (split.parquet)
    are dropped as soon as the popularity file is parsed, so they are never returned (P3 final plan 3.5.1).
    The holdout's popularity is read only by load_holdout_popularity(), called by src.model.p3_holdout."""
    df = (_read_train("posts")[["pid", "uid", "post_time"]]
          .merge(_read_train("videos")[["pid", "video_duration"]], on="pid", validate="1:1")
          .merge(_read_train("users")[["uid", "user_follower_count"]], on="uid", validate="m:1"))
    df["post_time"] = pd.to_datetime(df["post_time"])
    df["log_followers"] = np.log10(df["user_follower_count"].astype(float) + 1)
    df["post_day"] = (df["post_time"] - ORIGIN).dt.total_seconds() / 86400
    df["log_duration"] = np.log(df["video_duration"].astype(float))
    if with_label:
        df = df.merge(_popularity(keep_holdout=False), on="pid", validate="1:1")   # inner: holdout rows leave here
    return df.sort_values("pid").reset_index(drop=True)


HOLDOUT_READER = "src.model.p3_holdout"


def load_holdout_popularity() -> pd.DataFrame:
    """pid + popularity of the holdout posts (P3 final plan 3.5): the single, final opening.

    Only src.model.p3_holdout may call this, after it has logged "start reading" (logs/p3_holdout_reads.jsonl);
    any other caller is refused. Never call it from an exploratory or dev script."""
    import inspect
    caller = inspect.currentframe().f_back.f_globals.get("__name__", "")
    if caller not in (HOLDOUT_READER, "__main__") or (caller == "__main__" and not _main_is_holdout()):
        raise SystemExit(f"load_holdout_popularity: refused for caller {caller!r} (only {HOLDOUT_READER})")
    return _popularity(keep_holdout=True)


def _main_is_holdout() -> bool:
    import sys
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(spec, "name", "") == HOLDOUT_READER


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    cutoff = df["post_time"].quantile(HOLDOUT_QUANTILE)
    first = df.groupby("uid")["post_time"].transform("min")
    late = df["post_time"] >= cutoff
    split = np.where(~late, "dev", np.where(first >= cutoff, "holdout", "excluded"))
    out = df[["pid", "uid"]].assign(split=split, fold=-1)
    dev = out["split"] == "dev"
    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, test) in enumerate(gkf.split(out[dev], groups=out.loc[dev, "uid"])):
        out.loc[out[dev].index[test], "fold"] = k
    out.attrs["cutoff"] = str(cutoff)
    return out


def load_split() -> pd.DataFrame:
    return pd.read_parquet(SPLIT_FILE)


# ------------------------------------------------------------------ labeler
class ExpectedLabeler:
    """Fit on a training fold, then score any rows: expectation gap (z) and binary 'beyond expectation'.

    kind="spline_scale" (main): spline mean + spline scale, gap = standardized residual.
    kind="linear" (2026-12-01 definition, comparison only): linear in log followers, gap = raw residual.
    """

    def __init__(self, controls: str = "with_duration", top: float = TOP, kind: str = "spline_scale"):
        self.cols = CONTROLS[controls]
        self.top = top
        self.kind = kind

    def _foll(self, df: pd.DataFrame) -> np.ndarray:
        x = df[["log_followers"]].to_numpy(float)
        if self.kind == "linear":
            return np.column_stack([np.ones(len(df)), x])
        return self.spline_.transform(x)  # B-spline basis sums to 1 -> acts as the intercept

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self._foll(df), df[self.cols].to_numpy(float)])

    def _scale(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "linear":
            return np.ones(len(df))
        return np.maximum(self._foll(df) @ self.gamma_, self.scale_floor_)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "ExpectedLabeler":
        if self.kind != "linear":
            self.spline_ = SplineTransformer(n_knots=3, degree=3, knots="quantile",
                                             extrapolation="linear").fit(df[["log_followers"]].to_numpy(float))
        x = self._x(df)
        self.beta_ = np.linalg.lstsq(x, y, rcond=None)[0]
        resid = y - x @ self.beta_
        self.r2_ = 1 - resid.var() / y.var()
        if self.kind != "linear":
            self.gamma_ = np.linalg.lstsq(self._foll(df), np.abs(resid), rcond=None)[0]
            self.scale_floor_ = 0.25 * np.abs(resid).mean()
        self.threshold_ = float(np.quantile(resid / self._scale(df), 1 - self.top))
        return self

    def raw_residual(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return y - self._x(df) @ self.beta_

    def residual(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """Expectation gap: standardized residual (main) or raw residual (linear)."""
        return self.raw_residual(df, y) / self._scale(df)

    def label(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return (self.residual(df, y) >= self.threshold_).astype(int)

    def coef(self) -> dict:
        return dict(zip(self.cols, self.beta_[-len(self.cols):]))


def oof(dev: pd.DataFrame, controls: str = "with_duration", top: float = TOP, kind: str = "spline_scale") -> pd.DataFrame:
    """Out-of-fold gaps/labels on dev: each fold scored by a labeler fit on the other folds."""
    y = dev["popularity"].to_numpy(float)
    res = pd.DataFrame(index=dev.index, columns=["residual", "label"], dtype=float)
    fits = []
    for k in range(N_FOLDS):
        tr, te = dev["fold"] != k, dev["fold"] == k
        lab = ExpectedLabeler(controls, top, kind).fit(dev[tr], y[tr])
        z = lab.residual(dev[te], y[te])
        raw = lab.raw_residual(dev[te], y[te])
        res.loc[te, "residual"], res.loc[te, "label"] = z, (z >= lab.threshold_).astype(int)
        ss = ((y[te] - y[te].mean()) ** 2).sum()
        fits.append({"fold": k, "n_train": int(tr.sum()), "n_test": int(te.sum()), "r2_train": lab.r2_,
                     "r2_test": 1 - (raw ** 2).sum() / ss, "threshold": lab.threshold_,
                     "pos_rate_test": float((z >= lab.threshold_).mean()), **lab.coef()})
    res.attrs["fits"] = pd.DataFrame(fits)
    return res


# ------------------------------------------------------------------ report
def jaccard(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return (a & b).sum() / max((a | b).sum(), 1)


def by_group(dev, labels: dict, col, bins) -> list[str]:
    g = pd.qcut(dev[col], bins, duplicates="drop") if bins else dev[col]
    tab = pd.DataFrame({"g": g, **labels}).groupby("g", observed=True)
    return md_table(["Khoảng", "n", *[f"Tỷ lệ dương - {k}" for k in labels]],
                    [[str(k), f"{len(v):,}", *[f"{v[c].mean():.1%}" for c in labels]] for k, v in tab])


def report(base: pd.DataFrame, split: pd.DataFrame) -> list[str]:
    counts = split["split"].value_counts()
    L = ["# Bước 2 - Nhãn vượt kỳ vọng và chia dữ liệu", "",
         "Sinh tự động bởi `python -m src.labeling.expected_label`. Mọi số liệu nhãn chỉ tính trên **tập phát triển**, "
         "out-of-fold (fit trên 4 fold, chấm fold còn lại); `popularity` của tập giữ lại không được đọc.", "",
         "## 1. Chia dữ liệu", "",
         f"Mốc thời gian: phân vị {HOLDOUT_QUANTILE:.0%} của `post_time` = {split.attrs.get('cutoff', '')}.", ""]
    L += md_table(["Phần", "Số bài", "Số user", "Ghi chú"], [
        ["dev", f"{counts.get('dev', 0):,}", f"{split.loc[split.split == 'dev', 'uid'].nunique():,}",
         f"bài trước mốc; {N_FOLDS} fold GroupKFold theo user, seed {SEED}"],
        ["holdout", f"{counts.get('holdout', 0):,}", f"{split.loc[split.split == 'holdout', 'uid'].nunique():,}",
         "bài sau mốc của user chưa từng đăng trước mốc; khoá tới cuối P3"],
        ["excluded", f"{counts.get('excluded', 0):,}", f"{split.loc[split.split == 'excluded', 'uid'].nunique():,}",
         "bài sau mốc của user đã có bài trước mốc (loại để không trùng user, giữ thứ tự thời gian)"]])
    t = base.merge(split, on=["pid", "uid"])
    span = t.groupby("split")["post_time"].agg(["min", "max"])
    L += [f"- {s}: {span.loc[s, 'min']:%Y-%m-%d} đến {span.loc[s, 'max']:%Y-%m-%d}" for s in span.index] + [""]
    folds = t[t.split == "dev"].groupby("fold").agg(n=("pid", "size"), users=("uid", "nunique"))
    L += ["Kích thước fold: " + "; ".join(f"fold {k}: {r.n:,} bài / {r.users:,} user" for k, r in folds.iterrows()) + ".", ""]

    dev = t[t.split == "dev"].reset_index(drop=True)
    y = dev["popularity"].to_numpy(float)
    main = oof(dev)
    lin = oof(dev, kind="linear")
    nod = oof(dev, "no_duration")
    z, lab = main["residual"].to_numpy(float), main["label"].to_numpy(int)

    L += ["## 2. Định nghĩa (quyết định D4, 2026-12-03)", "",
          "- Kỳ vọng: `popularity` (giữ nguyên thang) ~ B-spline bậc 3 của log10(followers+1) (nút ở min/trung vị/max "
          "của fold train, ngoại suy tuyến tính) + ngày đăng + log(thời lượng).",
          "- Độ phân tán: |phần dư| ~ cùng spline → phần dư chuẩn hoá z = phần dư / độ phân tán. **z là biến liên tục cho H2.**",
          "- Vượt kỳ vọng = z ≥ phân vị 80% của z trên fold train.",
          "- Lý do: `popularity` có trần (~13,35), đường kỳ vọng cong và phân tán hẹp lại ở tài khoản lớn; bản tuyến tính "
          "(định nghĩa 2026-12-01) để nhãn còn phụ thuộc followers (mục 4).", ""]

    for c, name, res in [("with_duration", "3a. Hồi quy theo fold - có thời lượng (bản chính)", main),
                         ("no_duration", "3b. Hồi quy theo fold - không thời lượng", nod)]:
        f = res.attrs["fits"]
        L += [f"## {name}", "", "R² test = 1 - SS(phần dư thô)/SS quanh trung bình fold test. Hệ số spline không in.", ""]
        L += md_table(["Fold", "n train", "n test", "R² train", "R² test", "Ngưỡng z", "Tỷ lệ dương (test)",
                       *CONTROLS[c]],
                      [[int(r.fold), f"{int(r.n_train):,}", f"{int(r.n_test):,}", f"{r.r2_train:.3f}", f"{r.r2_test:.3f}",
                        f"{r.threshold:.3f}", f"{r.pos_rate_test:.1%}", *[f"{r[k]:.4f}" for k in CONTROLS[c]]]
                       for _, r in f.iterrows()])

    L += ["## 4. Nhãn còn phụ thuộc biến kiểm soát không?", "",
          "Nếu đã khử hết, tỷ lệ dương ở mỗi nhóm gần 20%. So bản chính với bản tuyến tính (2026-12-01).", ""]
    labs = {"chính": lab, "tuyến tính": lin["label"].to_numpy(int)}
    L += ["**log10(followers+1), thập phân vị**", ""] + by_group(dev, labs, "log_followers", 10)
    L += ["**log(thời lượng), ngũ phân vị**", ""] + by_group(dev, labs, "log_duration", 5)
    L += ["**Quý đăng**", ""] + by_group(dev.assign(q=dev["post_time"].dt.to_period("Q")), labs, "q", None)
    zero = dev["user_follower_count"] == 0
    if zero.any():
        L += [f"User có 0 follower: {zero.sum():,} bài.", ""]
    L += ["Tương quan Spearman của z với: " + ", ".join(
              f"{n} {pd.Series(z).corr(dev[c], method='spearman'):+.3f}"
              for n, c in [("log followers", "log_followers"), ("ngày đăng", "post_day"),
                           ("log thời lượng", "log_duration"), ("popularity gốc", "popularity")]) + ".", ""]

    L += ["## 5. Phân phối z (out-of-fold, bản chính)", ""]
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.8, 0.95, 0.99]
    L += md_table(["Thống kê", "Giá trị"],
                  [["Trung bình", f"{z.mean():.3f}"], ["Độ lệch chuẩn", f"{z.std():.3f}"],
                   ["Skewness", f"{pd.Series(z).skew():.3f}"], ["Kurtosis (dư)", f"{pd.Series(z).kurt():.3f}"],
                   *[[f"Phân vị {q:.0%}", f"{np.quantile(z, q):.3f}"] for q in qs],
                   ["Tỷ lệ nhãn dương", f"{lab.mean():.1%} ({lab.sum():,}/{len(lab):,})"]])

    L += ["## 6. Độ nhạy và độ ổn định", ""]
    rows = []
    for top in (0.10, 0.20, 0.30):
        a = oof(dev, "with_duration", top)["label"].to_numpy(int)
        b = oof(dev, "no_duration", top)["label"].to_numpy(int)
        li = oof(dev, "with_duration", top, "linear")["label"].to_numpy(int)
        raw = y >= np.quantile(y, 1 - top)
        rows.append([f"{top:.0%}", f"{a.sum():,}", f"{b.sum():,}", f"{jaccard(a, b):.2f}", f"{jaccard(a, li):.2f}",
                     f"{jaccard(a, raw):.2f}"])
    L += md_table(["Ngưỡng top", "Số dương (có TL)", "Số dương (không TL)", "Jaccard có/không TL",
                   "Jaccard với bản tuyến tính", "Jaccard với top `popularity` gốc"], rows)
    full = ExpectedLabeler().fit(dev, y).label(dev, y)
    L += [f"Nhãn out-of-fold so với nhãn fit trên toàn bộ dev (ngưỡng 20%): Jaccard {jaccard(lab, full):.2f}, "
          f"khớp {(lab == full).mean():.1%} số bài. Số này cao nghĩa là nhãn ít phụ thuộc vào fold dùng để fit.", "",
          f"Tương quan Spearman giữa z và phần dư tuyến tính: {pd.Series(z).corr(lin['residual'], method='spearman'):.3f}.", "",
          "## 7. Cách dùng trong P3", "",
          "- `load_split()` đọc `data/labels/split.parquet` (`pid`, `uid`, `split`, `fold`).",
          "- Trong mỗi fold: `ExpectedLabeler(controls).fit(train_df, y_train)`, rồi `.label()` (H1, H3) / `.residual()` "
          "(z, H2) cho cả train và test. Không fit trên toàn bộ dev hay trên tập giữ lại.",
          "- Bản không thời lượng: `ExpectedLabeler('no_duration')`. Bản đối chứng: `kind='linear'`.", "",
          "## 8. Hạn chế", "",
          "- Chưa rõ `popularity` đo gì (bài MVP gợi ý `log2(r/d)+1`, chưa có xác nhận) → không đổi ra lượt xem.",
          "- Followers không rõ ghi nhận lúc nào; có thể đã tăng nhờ chính video viral → phần dư của video viral bị kéo xuống.",
          "- Trần của `popularity` làm phân tán hẹp ở tài khoản lớn; z bù phần này bằng mô hình độ phân tán, "
          "nhưng video tài khoản lớn chạm trần thì không phân biệt được mức vượt.", ""]
    return L


def main() -> None:
    base = load_base()
    split = make_split(base)
    LABELS.mkdir(parents=True, exist_ok=True)
    split.to_parquet(SPLIT_FILE, index=False)
    print(split["split"].value_counts().to_dict(), "->", SPLIT_FILE)
    # Join the label for dev posts only (load_base already dropped the holdout rows; excluded dropped here).
    lab = load_base(with_label=True)[["pid", "popularity"]]
    lab = lab[lab["pid"].isin(split.loc[split["split"] == "dev", "pid"])]
    REPORT.write_text("\n".join(report(base.merge(lab, on="pid", how="left"), split)), encoding="utf-8")
    print("report ->", REPORT)


if __name__ == "__main__":
    main()
