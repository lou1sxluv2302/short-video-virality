"""Check the frozen analysis plan before a confirmatory run (`--plan-locked`).

PLAN.md section 7 holds a block "KẾ HOẠCH ĐÃ KHOÁ <date> (sha256):" followed by lines
"> - `<path>`: `<sha256>`". Every listed file must hash to its recorded value; a line marked
"không thuộc đặc tả" (recorded for reference only) gives a warning instead of a refusal.

    from src.labeling.plan_lock import require_plan_lock
    require_plan_lock()        # SystemExit on any mismatch
    require_plan_lock(block=P3_FINAL)   # SMP final P3 plan (H3 + holdout): block "KẾ HOẠCH P3 CUỐI - KHOÁ 1 ..."
    require_plan_lock(block=P3_LOCK2)   # holdout opening (src.model.p3_holdout): block "KẾ HOẠCH P3 CUỐI - KHOÁ 2 ..."
"""
from __future__ import annotations

import hashlib
import re

from src.extract.common import ROOT

PLAN = ROOT / "PLAN.md"
_BLOCK = re.compile(r"KẾ HOẠCH ĐÃ KHOÁ[^\n]*sha256")              # TikTok self-collected plan (default)
P3_FINAL = re.compile(r"KẾ HOẠCH P3 CUỐI - KHOÁ 1[^\n]*sha256")   # SMP final P3 plan, lock 1
P3_LOCK2 = re.compile(P3_FINAL.pattern.replace(" 1[", " 2["))   # lock 2: code + inputs of the holdout opening
_LINE = re.compile(r"^>\s*-\s*`([^`]+)`([^:]*):\s*`([0-9a-f]{64})`")


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def locked_hashes(block: re.Pattern = _BLOCK) -> list[tuple[str, str, bool]]:
    """(relative path, sha256, part of the specification) for every file in the lock block."""
    lines = PLAN.read_text(encoding="utf-8").split("\n")
    start = next((i for i, x in enumerate(lines) if block.search(x)), None)
    if start is None:
        raise SystemExit(f"PLAN.md: no lock block matching {block.pattern!r} - plan not locked")
    out = []
    for x in lines[start + 1:]:
        m = _LINE.match(x)
        if m:
            out.append((m.group(1), m.group(3), "không thuộc đặc tả" not in m.group(2)))
        elif out:
            break
    if not out:
        raise SystemExit("PLAN.md: lock block has no file hashes")
    return out


def require_plan_lock(verbose: bool = True, block: re.Pattern = _BLOCK) -> dict[str, str]:
    """Verify the locked files of one block; refuse (SystemExit) on any mismatch of a specification file."""
    bad, ok = [], {}
    for rel, want, spec in locked_hashes(block):
        p = ROOT / rel
        got = sha256(p) if p.exists() else "missing"
        if got == want:
            ok[rel] = got
        elif spec:
            bad.append(f"{rel}: expected {want[:12]}..., got {got[:12]}...")
        elif verbose:
            print(f"WARN plan lock: reference-only file changed: {rel}")
    if bad:
        raise SystemExit("plan lock FAILED - refusing to run:\n  " + "\n  ".join(bad))
    if verbose:
        print(f"plan lock OK ({len(ok)} files)")
    return ok
