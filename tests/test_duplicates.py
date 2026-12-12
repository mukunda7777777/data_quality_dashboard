"""Tests for duplicate detection and non-mutating deduplication."""

from __future__ import annotations

import pandas as pd

from modules.duplicates import analyze_duplicates, remove_duplicates


def test_duplicate_detection_and_removal_preserves_original():
    df = pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 3, 3],
            "val": ["a", "b", "b", "c", "c", "c"],
        }
    )
    res = analyze_duplicates(df)
    assert res["total_rows"] == 6
    assert res["unique_rows"] == 3
    assert res["duplicate_count"] == 3
    assert res["duplicate_pct"] == 50.0
    assert res["all_involved_count"] == 5

    cleaned = remove_duplicates(df)
    assert len(cleaned) == 3
    # Original DataFrame must remain untouched
    assert len(df) == 6


def test_duplicates_empty_df():
    df = pd.DataFrame({"a": []})
    res = analyze_duplicates(df)
    assert res["duplicate_count"] == 0
    assert res["duplicate_pct"] == 0.0

