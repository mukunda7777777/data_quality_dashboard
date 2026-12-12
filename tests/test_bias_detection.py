"""Tests for class imbalance and preliminary statistical bias screening."""

from __future__ import annotations

import pandas as pd

from modules.bias_detection import run_bias_screening
from modules.class_imbalance import analyze_class_imbalance


def test_bias_screening_metrics_and_disparity():
    df = pd.DataFrame(
        {
            "group": ["A"] * 10 + ["B"] * 10,
            "income": [100, 110, 105, 102, 108, 101, 103, 104, 106, 107]
            + [50, 52, 51, 53, 49, 50, 54, 55, 48, 51],
            "approved": ["Yes"] * 8 + ["No"] * 2 + ["Yes"] * 2 + ["No"] * 8,
        }
    )
    res = run_bias_screening(df, group_col="group", target_col="approved", favorable_outcome="Yes")
    assert res["representation"]["num_groups"] == 2
    assert res["representation"]["representation_ratio"] == 1.0

    out = res["outcome"]
    assert out is not None
    # Group A rate = 0.8, Group B rate = 0.2 -> DPD = 0.6, DIR = 0.25
    assert out["demographic_parity_difference"] == 0.6
    assert out["disparate_impact_ratio"] == 0.25


def test_bias_screening_zero_favorable_safe():
    df = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "outcome": ["No", "No", "No", "No"],
        }
    )
    res = run_bias_screening(df, group_col="group", target_col="outcome", favorable_outcome="Yes")
    assert res["outcome"]["demographic_parity_difference"] == 0.0
    assert res["outcome"]["disparate_impact_ratio"] is None


def test_class_imbalance_calculation():
    df = pd.DataFrame({"target": ["Yes"] * 9 + ["No"] * 3})
    res = analyze_class_imbalance(df, "target")
    assert res["imbalance_ratio"] == 3.0
    assert res["severity"] == "Severe Imbalance"
    assert res["is_imbalanced"] is True


def test_bias_numeric_disparities_ignores_infinite_values():
    import numpy as np

    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B"],
            "metric": [10.0, 20.0, np.inf, 30.0, 40.0, -np.inf],
        }
    )
    res = run_bias_screening(df, group_col="group")
    means = res["numeric"]["group_stats_df"]["Mean"]
    assert np.isfinite(means).all()
    assert list(means) == [15.0, 35.0]

