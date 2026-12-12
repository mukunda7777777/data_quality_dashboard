"""Tests for missing value detection and recommendations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.missing_values import analyze_missing_values


def test_missing_values_counts_and_excessive_flag():
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, 4.0],
            "b": [np.nan, np.nan, np.nan, "x"],
            "c": [10, 20, 30, 40],
        }
    )
    res = analyze_missing_values(df, excessive_threshold=50.0)
    assert res["total_missing_cells"] == 4
    assert res["columns_with_missing"] == 2
    assert res["complete_rows"] == 1
    assert "b" in res["excessive_columns"]
    assert "a" not in res["excessive_columns"]


def test_missing_values_empty_df():
    df = pd.DataFrame()
    res = analyze_missing_values(df)
    assert res["total_cells"] == 0
    assert res["overall_missing_pct"] == 0.0
    assert res["excessive_columns"] == []


def test_no_missing_values():
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    res = analyze_missing_values(df)
    assert res["total_missing_cells"] == 0
    assert res["overall_missing_pct"] == 0.0
    assert "No missing values" in res["recommendations"][0]

