"""P0 inventory of the SMP-Video dataset -> reports/p0_inventory.md

Run from the project root:  python -m src.p0_inventory

Step 1 lists the repo (public, no login needed).
Step 2 downloads metadata only (no .mp4) and profiles it. It needs `hf auth login`
with an account that was granted access; without it the report marks the
section as pending instead of failing.

Every number in the report is computed here. The report contains aggregates
only: no record-level values (SMP license, see CLAUDE.md section 7).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from src.extract.common import REPO, ROOT, SMP_RAW as RAW, md_table, read_jsonl

REPORT = ROOT / "reports" / "p0_inventory.md"
META_SUFFIXES = {".jsonl", ".json", ".csv", ".txt"}
MAX_META_BYTES = 200 * 1024**2
NEAR_CONSTANT = 0.99


def num(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.4g}" if abs(x) < 1000 else f"{x:,.1f}"


def list_repo(api: HfApi) -> tuple[str, list]:
    sha = api.dataset_info(REPO).sha
    tree = api.list_repo_tree(REPO, repo_type="dataset", revision=sha, recursive=True)
    return sha, [f for f in tree if hasattr(f, "size")]


def repo_section(files: list) -> list[str]:
    groups: dict[str, list[int]] = defaultdict(list)
    users: dict[str, set[str]] = defaultdict(set)
    for f in files:
        p = Path(f.path)
        if p.suffix == ".mp4":
            split = p.parts[1]
            groups[split].append(f.size)
            users[split].add(p.parts[2])

    lines = ["## 1. File trong repo", "", "### Video", ""]
    rows = [
        [s, f"{len(v):,}", f"{len(users[s]):,}", f"{sum(v) / 1e9:,.1f}",
         f"{pd.Series(v).median() / 1e6:,.1f}", f"{max(v) / 1e6:,.1f}"]
        for s, v in sorted(groups.items())
    ]
    lines += md_table(
        ["Split", "Số video", "Số user", "Tổng (GB)", "Trung vị (MB)", "Lớn nhất (MB)"], rows
    )
    if {"train", "test"} <= users.keys():
        both = users["train"] & users["test"]
        lines += [f"User (theo tên thư mục) có mặt ở cả train và test: **{len(both):,}**.", ""]
    counts = Counter(Path(f.path).parts[2] for f in files
                     if f.path.startswith("video_file/train/") and f.path.endswith(".mp4"))
    if counts:
        s = pd.Series(counts)
        lines += [
            f"Train: {(s == 1).mean():.1%} user chỉ có 1 video, nhiều nhất {s.max():,} video/user.", ""
        ]

    lines += ["### File khác (không phải video)", ""]
    others = [f for f in files if not f.path.endswith(".mp4")]
    lines += md_table(
        ["File", "Dung lượng (byte)"], [[f"`{f.path}`", f"{f.size:,}"] for f in others]
    )
    return lines


def download_metadata(sha: str, files: list) -> tuple[list[Path], str | None]:
    """Return (local paths, error). Already downloaded files are reused by the hub."""
    wanted = [f for f in files
              if Path(f.path).suffix in META_SUFFIXES and f.size <= MAX_META_BYTES]
    paths: list[Path] = []
    for f in wanted:
        try:
            paths.append(Path(hf_hub_download(
                REPO, f.path, repo_type="dataset", revision=sha, local_dir=RAW)))
        except GatedRepoError:
            return paths, "Repo gated: chưa đăng nhập hoặc tài khoản chưa được cấp quyền."
        except HfHubHTTPError as e:
            status = e.response.status_code if e.response is not None else "?"
            return paths, f"Lỗi HTTP {status} khi tải `{f.path}`."
    return paths, None


def is_missing(v) -> bool:
    if isinstance(v, (list, dict, str)):
        return len(v) == 0 or (isinstance(v, str) and not v.strip())
    return bool(pd.isna(v))


def profile(name: str, df: pd.DataFrame) -> list[str]:
    lines = [f"### `{name}` - {len(df):,} dòng, {df.shape[1]} trường", ""]
    rows = []
    for col in df.columns:
        s = df[col]
        missing = s.map(is_missing)
        present = s[~missing]
        key = present.map(lambda v: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v)
        types = "/".join(sorted({type(v).__name__ for v in present})) or "-"
        top = key.value_counts(normalize=True).iloc[0] if len(key) else float("nan")
        numeric = (pd.api.types.is_numeric_dtype(present.infer_objects())
                   and not pd.api.types.is_bool_dtype(present.infer_objects()))
        if numeric and len(present):
            v = present.astype(float)
            stats = " / ".join(num(x) for x in v.quantile([0, 0.25, 0.5, 0.75, 1]))
            zero = f"{(v == 0).mean():.1%}"
        else:
            stats, zero = "", ""
        flag = "gần hằng số" if len(key) and top >= NEAR_CONSTANT else ""
        rows.append([f"`{col}`", types, f"{missing.mean():.1%}", f"{key.nunique():,}", zero, stats, flag])
    lines += md_table(
        ["Trường", "Kiểu", "Thiếu", "Số giá trị khác nhau", "Bằng 0",
         "Min / Q1 / trung vị / Q3 / max", "Cờ"], rows)

    for col in [c for c in df.columns if "time" in c.lower() and not pd.api.types.is_numeric_dtype(df[c])]:
        t = pd.to_datetime(df[col], errors="coerce")
        if t.notna().any():
            lines += [f"`{col}`: {t.min():%Y-%m-%d} đến {t.max():%Y-%m-%d}, "
                      f"{t.isna().mean():.1%} không đọc được.", ""]
    return lines


def key_section(frames: dict[str, pd.DataFrame]) -> list[str]:
    rows = []
    for name, df in frames.items():
        for key in ("pid", "uid", "vid"):
            if key in df:
                rows.append([f"`{name}`", f"`{key}`", f"{len(df):,}", f"{df[key].nunique():,}",
                             f"{df[key].duplicated().sum():,}"])
    lines = ["### Khoá nối giữa các file", ""]
    lines += md_table(["File", "Khoá", "Số dòng", "Số khoá khác nhau", "Số dòng trùng khoá"], rows)
    labels = [n for n, df in frames.items()
              if "popularity" in df and not df["popularity"].map(is_missing).all()]
    lines += [f"File có giá trị `popularity`: {', '.join(f'`{n}`' for n in labels) or 'không có'}.", ""]
    return lines


def ols(y: np.ndarray, columns: dict[str, np.ndarray]) -> tuple[float, np.ndarray]:
    """In-sample R2 and residuals of a linear regression with intercept."""
    x = np.column_stack([np.ones(len(y)), *columns.values()])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    return 1 - resid.var() / y.var(), resid


def label_section(frames: dict[str, pd.DataFrame]) -> list[str]:
    t = "train/SMP-Video_anonymized_{}_train.jsonl"
    names = [t.format(n) for n in ("popularity", "posts", "users", "videos")]
    if not all(n in frames for n in names):
        return []
    pop, posts, users, videos = (frames[n] for n in names)
    df = (pop[["pid", "uid", "popularity"]]
          .merge(posts[["pid", "post_time"]], on="pid", validate="1:1")
          .merge(videos[["pid", "video_duration"]], on="pid", validate="1:1")
          .merge(users, on="uid", validate="m:1"))

    lines = ["## 3. Kiểm tra nhãn và biến kiểm soát (train)", "",
             f"Nối được {len(df):,}/{len(pop):,} bài có nhãn.", "", "### Chất lượng số liệu user", ""]
    for name in sorted(n for n in frames if "_users_" in n):
        u = frames[name]
        dup = u[u["uid"].duplicated(keep=False)]
        conflict = int((dup.astype(str).groupby("uid").nunique().max(axis=1) > 1).sum()) if len(dup) else 0
        lines += [
            f"- `{name}`: {(u['user_likes_count'] < 0).sum():,} dòng có `user_likes_count` âm; "
            f"`user_likes_count` bằng `user_heart_count` ở "
            f"{(u['user_likes_count'] == u['user_heart_count']).mean():.1%} số dòng; "
            f"{dup['uid'].nunique():,} user có nhiều dòng, trong đó {conflict:,} user có số liệu khác nhau "
            "giữa các dòng."]
    lines += [""]

    when = pd.to_datetime(df["post_time"])
    y = df["popularity"].to_numpy(float)
    ctrl = {
        "log10(followers+1)": np.log10(df["user_follower_count"].to_numpy(float) + 1),
        "ngày đăng": ((when - when.min()).dt.total_seconds() / 86400).to_numpy(),
        "log(thời lượng)": np.log(df["video_duration"].to_numpy(float)),
    }
    lines += ["### Tương quan Spearman với `popularity`", ""]
    lines += md_table(["Biến", "Spearman"],
                      [[k, f"{pd.Series(v).corr(pd.Series(y), method='spearman'):.3f}"]
                       for k, v in ctrl.items()])

    lines += ["### `popularity` theo quý đăng", ""]
    q = df.groupby(when.dt.to_period("Q"))["popularity"]
    lines += md_table(["Quý", "Số bài", "Q1", "Trung vị", "Q3"],
                      [[k, f"{len(g):,}", *(f"{v:.2f}" for v in g.quantile([.25, .5, .75]))]
                       for k, g in q])

    lines += ["### Thử nhãn B (hồi quy tuyến tính `popularity`, nhãn = top 20% phần dư)", "",
              "Chỉ để khảo sát, **chưa phải nhãn chính thức**: R² và phần dư tính trên chính dữ liệu đã fit.", ""]
    specs = {
        "followers": ["log10(followers+1)"],
        "followers + ngày đăng": ["log10(followers+1)", "ngày đăng"],
        "followers + ngày đăng + thời lượng": list(ctrl),
    }
    tops, rows = {}, []
    for name, cols in specs.items():
        r2, resid = ols(y, {c: ctrl[c] for c in cols})
        tops[name] = resid >= np.quantile(resid, 0.8)
        rows.append([name, f"{r2:.3f}", f"{tops[name].sum():,}"])
    lines += md_table(["Biến kiểm soát", "R²", "Số video top 20%"], rows)
    full = tops["followers + ngày đăng + thời lượng"]
    raw = y >= np.quantile(y, 0.8)
    lines += [f"Tỷ lệ video top 20% theo bản đầy đủ vẫn thuộc top 20% ở: bản bỏ thời lượng "
              f"{(full & tops['followers + ngày đăng']).sum() / full.sum():.1%}; "
              f"bản chỉ có followers {(full & tops['followers']).sum() / full.sum():.1%}; "
              f"`popularity` gốc {(full & raw).sum() / full.sum():.1%}.", ""]
    return lines


def main() -> None:
    api = HfApi()
    sha, files = list_repo(api)
    paths, error = download_metadata(sha, files)

    lines = [
        "# P0 - Kiểm kê dataset SMP-Video", "",
        f"Ngày tạo: {date.today():%Y-%m-%d} - Repo: `{REPO}` - Revision: `{sha}`", "",
        "Powered by SMP Challenge. File này do `python -m src.p0_inventory` sinh tự động, "
        "không sửa tay. Chỉ chứa số liệu tổng hợp.", "",
    ]
    lines += repo_section(files)
    lines += ["## 2. Schema metadata", ""]
    if error:
        lines += [f"**CHƯA HOÀN TẤT** - {error}", "",
                  "Cách xử lý: chạy `hf auth login` rồi chạy lại script này.", ""]

    frames = {p.relative_to(RAW).as_posix(): pd.DataFrame(read_jsonl(p)) for p in paths if p.suffix == ".jsonl"}
    for name, df in frames.items():
        lines += profile(name, df)
    if frames:
        lines += key_section(frames)
        lines += label_section(frames)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT} | metadata files: {len(paths)} | status: {error or 'complete'}")


if __name__ == "__main__":
    main()
