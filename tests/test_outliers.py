"""Tests for IQR and Z-score outlier detection and before/after comparisons."""

from __future__ import annotations

import pandas as pd

from modules.outliers import (
    analyze_outliers,
    compare_before_after_outliers,
    detect_outliers_iqr,
    detect_outliers_zscore,
)


def test_iqr_and_zscore_detect_extreme_outlier():
    values = [10, 11, 12, 11, 10, 12, 11, 10, 12, 11, 10, 12, 500]
    s = pd.Series(values)

    iqr_res = detect_outliers_iqr(s)
    assert iqr_res["outlier_count"] == 1
    assert 500 in iqr_res["outlier_values"]

    z_res = detect_outliers_zscore(s, threshold=3.0)
    assert z_res["outlier_count"] == 1


def test_constant_column_zero_division_safe():
    s = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])
    iqr_res = detect_outliers_iqr(s)
    z_res = detect_outliers_zscore(s)
    assert iqr_res["outlier_count"] == 0
    assert z_res["outlier_count"] == 0
    assert z_res["std"] == 0.0


def test_small_dataset_and_before_after_comparison():
    df = pd.DataFrame({"score": [10, 12, 11, 13, 200], "cat": ["a", "b", "a", "b", "a"]})
    summary = analyze_outliers(df)
    assert list(summary["analyzed_columns"]) == ["score"]

    comp = compare_before_after_outliers(df, "score", method="iqr")
    assert comp["removed_count"] == 1
    assert comp["after_stats"]["max"] < comp["before_stats"]["max"]
    # Original df preserved
    assert len(df) == 5


def test_outlier_detection_ignores_infinite_values():
    import numpy as np

    s = pd.Series([10.0, 12.0, 14.0, 16.0, np.inf, -np.inf, 100.0])
    assert detect_outliers_iqr(s)["valid_count"] == 5
    assert detect_outliers_zscore(s)["valid_count"] == 5

