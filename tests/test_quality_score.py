"""Tests for transparent heuristic data quality scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.quality_score import QUALITY_WEIGHTS, compute_quality_score


def test_perfect_dataset_scores_100():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "category": ["Alpha", "Beta", "Gamma", "Delta"],
            "score": [10.0, 20.0, 30.0, 40.0],
        }
    )
    res = compute_quality_score(df)
    assert sum(QUALITY_WEIGHTS.values()) == 1.0
    assert res["overall_score"] == 100.0
    assert res["tier"] == "Excellent"


def test_quality_penalizes_missing_duplicates_and_whitespace():
    df = pd.DataFrame(
        {
            "name": ["Alice", "alice", " Bob ", "Bob", " Bob "],
            "val": [10.0, np.nan, 20.0, 20.0, 20.0],
        }
    )
    res = compute_quality_score(df)
    assert res["dimensions"]["Completeness"] < 100.0
    assert res["dimensions"]["Uniqueness"] < 100.0
    assert res["dimensions"]["Consistency"] < 100.0
    assert res["overall_score"] < 100.0


def test_empty_dataset_quality_score():
    res = compute_quality_score(pd.DataFrame())
    assert res["overall_score"] == 0.0
    assert res["tier"] == "Empty Dataset"

