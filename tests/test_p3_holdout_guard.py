"""One-run rules of src/model/p3_holdout.py (P3 final plan 3.5) on temporary paths: never calls run() and never
reads any popularity. Run: python -m pytest tests -q"""
import json

import pytest

from src.model import p3_holdout as ph


def paths(tmp_path):
    p = ph.Paths("dryrun")
    p.out, p.log = tmp_path, tmp_path / "reads.jsonl"
    p.h1, p.h2, p.coef = (tmp_path / f"{n}.csv" for n in ("h1", "h2", "coef"))
    p.pred, p.sample, p.meta = tmp_path / "pred.parquet", tmp_path / "sample.parquet", tmp_path / "meta.json"
    return p


def write_log(p, *events):
    p.log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def test_fresh_log_allows(tmp_path):
    ph.check_can_open(paths(tmp_path), after_error=False)


def test_completed_log_refuses_even_with_after_error(tmp_path):
    p = paths(tmp_path)
    write_log(p, {"event": "start"}, {"event": "complete"})
    for flag in (False, True):
        with pytest.raises(SystemExit, match="completed opening"):
            ph.check_can_open(p, after_error=flag)


def test_existing_results_refuse(tmp_path):
    p = paths(tmp_path)
    p.h1.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exist"):
        ph.check_can_open(p, after_error=False)


def test_start_then_error_then_killed_start_is_technical(tmp_path):
    """Only events after the LAST start count: [start, error, start (killed)] -> rerun only with the flag."""
    p = paths(tmp_path)
    write_log(p, {"event": "start"}, {"event": "error", "after_h1": False}, {"event": "start"})
    with pytest.raises(SystemExit, match="no end line"):
        ph.check_can_open(p, after_error=False)
    ph.check_can_open(p, after_error=True)


def test_start_only_is_technical(tmp_path):
    p = paths(tmp_path)
    write_log(p, {"event": "start"}, {"event": "h1_done"})
    with pytest.raises(SystemExit, match="no end line"):
        ph.check_can_open(p, after_error=False)
    ph.check_can_open(p, after_error=True)


def test_start_then_error_needs_flag(tmp_path):
    p = paths(tmp_path)
    write_log(p, {"event": "start"}, {"event": "h1_done"}, {"event": "error", "after_h1": True})
    p.h1.write_text("x", encoding="utf-8")          # partly written results do not block a technical rerun
    with pytest.raises(SystemExit, match="error line"):
        ph.check_can_open(p, after_error=False)
    ph.check_can_open(p, after_error=True)


def test_complete_anywhere_refuses(tmp_path):
    p = paths(tmp_path)
    write_log(p, {"event": "start"}, {"event": "complete"}, {"event": "start"}, {"event": "error"})
    with pytest.raises(SystemExit, match="completed opening"):
        ph.check_can_open(p, after_error=True)


def test_lock2_required_files_match_plan():
    must = {"p3_holdout.py", "expected_label.py", "h1_ablation.py", "features.py", "h2_beat.py", "music_score.py",
            "label_source.py", "split.parquet", "model_table.parquet", "claude__claude-haiku-5-5__v6.jsonl",
            "bootstrap.py", "vlm_classify.py", "common.py", "plan_lock.py", "p3_final_plan_appendix.md",
            "h1_oof.parquet", "h1_summary.csv", "p3_holdout_pred_frozen.parquet",
            "SMP-Video_anonymized_popularity_train.jsonl"}
    assert {r.split("/")[-1] for r in ph.LOCK2_REQUIRED} == must


def test_verdict_rule():
    assert ph.verdict_code(0.05, 0.01, 0.09) == "replicated"
    assert ph.verdict_code(0.005, 0.001, 0.009) == "weak"
    assert ph.verdict_code(0.05, -0.01, 0.11) == "not_detected"
    assert ph.verdict_code(-0.05, -0.09, -0.01) == "negative"


def test_require_lock2_refuses_without_lock2_block():
    from src.labeling.plan_lock import PLAN, P3_LOCK2
    if not PLAN.exists() or P3_LOCK2.search(PLAN.read_text(encoding="utf-8")):
        pytest.skip("no PLAN.md, or lock 2 already written")
    with pytest.raises(SystemExit, match="no lock block"):
        ph.require_lock2()
