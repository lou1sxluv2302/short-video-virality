"""Holdout guard (P3 final plan 3.5.1): load_base never returns a holdout post, and only
src.model.p3_holdout may call load_holdout_popularity. Data tests skip in a public clone (no data/).
Run: python -m pytest tests -q"""
import pytest

from src.labeling import expected_label as el

HAS_DATA = el.SPLIT_FILE.exists() and (el.RAW / "train" / "SMP-Video_anonymized_popularity_train.jsonl").exists()


@pytest.mark.skipif(not HAS_DATA, reason="SMP data not present")
def test_load_base_has_no_holdout_pid():
    split = el.load_split()
    hold = set(split.loc[split["split"] == "holdout", "pid"])
    assert hold, "split has no holdout rows"
    with_label = el.load_base(with_label=True)
    assert not hold & set(with_label["pid"])
    assert with_label["popularity"].notna().all()
    # dev rows are all there; the unlabelled frame is unchanged (all 4,000 posts, no popularity column)
    dev = set(split.loc[split["split"] == "dev", "pid"])
    assert dev <= set(with_label["pid"])
    base = el.load_base()
    assert "popularity" not in base and len(base) == len(split)


def test_holdout_reader_refuses_other_callers():
    with pytest.raises(SystemExit, match="refused"):
        el.load_holdout_popularity()
