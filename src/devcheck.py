"""Project self-check (WORKFLOW.md, step 4 "Kiểm tra"). Run after every code change, before long jobs.

    python -m src.devcheck            # compile + pattern rules + unit tests
    python -m src.devcheck --fast     # skip unit tests

Each rule comes from a mistake already made in this project (see the reason next to it).
Exit code 1 if any ERROR; WARN lines do not fail the check.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ["src", "app", "tests"]
DOC_FILES = ["CLAUDE.md", "PLAN.md", "CONTEXT.md", "README.md", "README.vi.md", "WORKFLOW.md",
             *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "reports").glob("*.md"))]
ACCOUNTS = ROOT / "data" / "external" / "tiktok" / "accounts.csv"   # local only; absent in a public clone
PRIVATE_CODE = "src/collect/"   # gitignored collection code (decision A2, 2026-12-04)
PRIVATE_IMPORT = re.compile(r"^\s*(from|import)\s+src\.collect\b")

# (regex, level, reason) - checked line by line in .py files
CODE_RULES = [
    (re.compile(r"json\.loads.*splitlines\(|splitlines\(.*json\.loads"), "ERROR",
     "JSONL read with splitlines(): splits on U+2028 in captions (2026-12-03). Use common.read_jsonl"),
    (re.compile(r"default_rng\(\s*\)|random\.Random\(\s*\)|np\.random\.seed\(\s*\)"), "ERROR",
     "unseeded RNG: every random step uses seed 42 (CLAUDE.md 8)"),
    (re.compile(r"\.split\(\"\s*$"), "ERROR",
     "string literal cut by a real newline (sed turned \\n into a line break, 2026-12-03). Edit with the Edit tool"),
]
DOC_RULES = [
    (re.compile("—"), "WARN", "em dash: use a plain '-' (CLAUDE.md 10)"),
]


def check_compile(files: list[Path]) -> list[str]:
    out = []
    for f in files:
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:
            out.append(f"ERROR {f.relative_to(ROOT)}: does not compile: {e.msg.strip().splitlines()[-1]}")
    return out


def check_rules(files: list[Path], rules) -> list[str]:
    out = []
    for f in files:
        try:
            lines = f.read_text(encoding="utf-8").split("\n")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for i, line in enumerate(lines, 1):
            for rx, level, why in rules:
                if rx.search(line) and "devcheck: ok" not in line:
                    out.append(f"{level} {f.relative_to(ROOT)}:{i}: {why}")
    return out


def gitignored(rel: str, pats: list[str]) -> bool:
    """Rough .gitignore match for a repo-relative file path (enough for the patterns used here)."""
    return any(fnmatch.fnmatch(rel, p) or rel.startswith(p.rstrip("/") + "/") for p in pats)


def gitignore_patterns() -> list[str]:
    gi = ROOT / ".gitignore"
    lines = gi.read_text(encoding="utf-8").split("\n") if gi.exists() else []
    return [p.strip().lstrip("/") for p in lines if p.strip() and not p.strip().startswith(("#", "!"))]


def check_private_imports(files: list[Path]) -> list[str]:
    """Public code must run without the gitignored src/collect/ (decision A2)."""
    out = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        if rel.startswith(PRIVATE_CODE):
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            if PRIVATE_IMPORT.search(line):
                out.append(f"ERROR {rel}:{i}: imports {PRIVATE_CODE} (not published, A2); move the shared constant to src/extract/common.py")
    return out


def check_handles() -> list[str]:
    """Public reports must not name the self-collected TikTok accounts (decision A1). Never prints a handle."""
    if not ACCOUNTS.exists():
        return []
    with ACCOUNTS.open(encoding="utf-8", newline="") as fh:
        handles = {r[0].strip() for r in list(csv.reader(fh))[1:] if r and len(r[0].strip()) >= 4}
    if not handles:
        return []
    rx = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(handles, key=len, reverse=True))) + r")(?!\w)", re.I)
    pats, out = gitignore_patterns(), []
    for f in sorted((ROOT / "reports").glob("*.md")):
        rel = f.relative_to(ROOT).as_posix()
        if gitignored(rel, pats):
            continue
        n = len(rx.findall(f.read_text(encoding="utf-8")))
        if n:
            out.append(f"WARN {rel}: {n} mention(s) of self-collected TikTok handles in a public report (A1): remove or gitignore")
    return out


HOLDOUT_READER_OK = {"src/labeling/expected_label.py", "src/model/p3_holdout.py", "tests/test_holdout_guard.py",
                     "tests/test_p3_holdout_guard.py", "src/devcheck.py"}
# Files that read a source holding popularity (popularity file or video_file/train/metadata.jsonl) for another reason.
# Listed explicitly (critic B2, 2026-12-05); a WARN keeps them visible. Never rerun p0_inventory after the split:
# it profiles the full popularity file (P0, 2026-12-01, before the holdout existed).
HOLDOUT_READER_LEGACY = {"src/p0_benchmark.py": "reads metadata.jsonl for video_duration only",
                         "src/p0_inventory.py": "P0 profile of the whole popularity file, before the split - do not rerun"}
HOLDOUT_READER_PATTERNS = ["load_holdout_popularity", "_popularity(", "popularity_train", "metadata.jsonl",
                           '"popularity", "posts"']   # last one: file-name tuple as in p0_inventory


def check_holdout_reader(files: list[Path]) -> list[str]:
    """Only p3_holdout may read the SMP holdout popularity (P3 final plan 3.5.1, 2026-12-05)."""
    out = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        if rel in HOLDOUT_READER_OK:
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            hit =[x for x in HOLDOUT_READER_PATTERNS if x in line]
            if not hit:
                continue
            if rel in HOLDOUT_READER_LEGACY:
                out.append(f"WARN {rel}:{i}: reads a popularity source ({HOLDOUT_READER_LEGACY[rel]})")
            else:
                out.append(f"ERROR {rel}:{i}: may read the holdout popularity ({hit[0]}); only src/model/p3_holdout.py may (plan 3.5)")
    return out


def check_repo() -> list[str]:
    out = []
    gi = ROOT / ".gitignore"
    if not gi.exists() or not re.search(r"^/?data/?", gi.read_text(encoding="utf-8"), re.M):
        out.append("ERROR .gitignore missing or does not ignore data/ (SMP license: no data in git, CLAUDE.md 7)")
    if not (ROOT / "NOTICE").exists():
        out.append("WARN NOTICE file missing (SMP license, CLAUDE.md 7)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip unit tests")
    a = ap.parse_args()
    py = [p for d in CODE_DIRS for p in sorted((ROOT / d).rglob("*.py")) if "__pycache__" not in p.parts]
    docs = [ROOT / f for f in DOC_FILES if (ROOT / f).exists()]
    msgs = (check_compile(py) + check_rules(py, CODE_RULES) + check_private_imports(py) + check_holdout_reader(py) + check_rules(docs, DOC_RULES)
            + check_handles() + check_repo())
    if not a.fast and (ROOT / "tests").exists():
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
        tail = (r.stdout.strip().split("\n") or [""])[-1]
        msgs.append(f"{'INFO' if r.returncode == 0 else 'ERROR'} tests: {tail}")
    for m in msgs:
        print(m)
    n_err = sum(m.startswith("ERROR") for m in msgs)
    print(f"devcheck: {len(py)} code files, {len(docs)} docs; {n_err} errors, {sum(m.startswith('WARN') for m in msgs)} warnings")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
