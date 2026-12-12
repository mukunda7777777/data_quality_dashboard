"""Outlier detection using IQR and Z-score methods with safe before/after comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Coerce series to finite numeric values, dropping NaN and +/-inf."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan).dropna()


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> dict[str, Any]:
    """
    Detect outliers in a numeric Series using the Interquartile Range (IQR) rule.
    Outliers are values < Q1 - multiplier * IQR or > Q3 + multiplier * IQR.
    """
    valid = _clean_numeric_series(series)
    n = int(len(valid))
    mask = pd.Series(False, index=series.index)

    if n < 4:
        return {
            "method": "IQR",
            "valid_count": n,
            "q1": float(valid.quantile(0.25)) if n > 0 else None,
            "q3": float(valid.quantile(0.75)) if n > 0 else None,
            "iqr": 0.0,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_mask": mask,
            "outlier_values": [],
            "note": "Fewer than 4 valid numeric values; IQR detection skipped.",
        }

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = float(q3 - q1)
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    if iqr == 0.0:
        # Constant middle 50%: only flag values strictly outside [q1, q3] if multiplier > 0?
        # Standard IQR rule with IQR=0 flags any value != Q1, which can over-flag discrete sparse data.
        # Still compute exact standard bounds [q1, q3] and note zero IQR transparently.
        note = "IQR is 0 (over 50% of values share the same value); values differing from median are flagged."
    else:
        note = ""

    outlier_valid_mask = (valid < lower_bound) | (valid > upper_bound)
    mask.loc[valid.index] = outlier_valid_mask
    outlier_count = int(outlier_valid_mask.sum())
    outlier_pct = round((outlier_count / n) * 100.0, 2) if n > 0 else 0.0

    return {
        "method": "IQR",
        "valid_count": n,
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "outlier_mask": mask,
        "outlier_values": valid.loc[outlier_valid_mask].tolist()[:50],
        "note": note,
    }


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> dict[str, Any]:
    """
    Detect outliers in a numeric Series using absolute Z-score > threshold.
    Safely handles zero standard deviation without division by zero.
    """
    valid = _clean_numeric_series(series)
    n = int(len(valid))
    mask = pd.Series(False, index=series.index)

    if n < 2:
        return {
            "method": "Z-score",
            "valid_count": n,
            "mean": float(valid.mean()) if n > 0 else None,
            "std": 0.0,
            "threshold": float(threshold),
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_mask": mask,
            "outlier_values": [],
            "note": "Fewer than 2 valid numeric values; Z-score detection skipped.",
        }

    mean_val = float(valid.mean())
    std_val = float(valid.std(ddof=0))

    if std_val == 0.0 or np.isclose(std_val, 0.0):
        return {
            "method": "Z-score",
            "valid_count": n,
            "mean": round(mean_val, 4),
            "std": 0.0,
            "threshold": float(threshold),
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_mask": mask,
            "outlier_values": [],
            "note": "Standard deviation is 0 (constant column); no Z-score outliers exist.",
        }

    z_scores = np.abs(stats.zscore(valid.to_numpy(dtype=float), ddof=0))
    outlier_valid_mask = pd.Series(z_scores > threshold, index=valid.index)
    mask.loc[valid.index] = outlier_valid_mask
    outlier_count = int(outlier_valid_mask.sum())
    outlier_pct = round((outlier_count / n) * 100.0, 2) if n > 0 else 0.0

    return {
        "method": "Z-score",
        "valid_count": n,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "threshold": float(threshold),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "outlier_mask": mask,
        "outlier_values": valid.loc[outlier_valid_mask].tolist()[:50],
        "note": "",
    }


def analyze_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Run both IQR and Z-score outlier detection across selected numerical columns.
    """
    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    selected_cols = [c for c in (columns or numeric_cols) if c in df.columns]

    rows = []
    details: dict[str, dict[str, Any]] = {}

    for col in selected_cols:
        iqr_res = detect_outliers_iqr(df[col], multiplier=iqr_multiplier)
        z_res = detect_outliers_zscore(df[col], threshold=z_threshold)
        details[col] = {"iqr": iqr_res, "zscore": z_res}

        rows.append(
            {
                "Column": col,
                "Valid Count": iqr_res["valid_count"],
                "IQR Outliers": iqr_res["outlier_count"],
                "IQR Outliers (%)": iqr_res["outlier_pct"],
                "IQR Lower": iqr_res["lower_bound"],
                "IQR Upper": iqr_res["upper_bound"],
                "Z-Score Outliers": z_res["outlier_count"],
                "Z-Score Outliers (%)": z_res["outlier_pct"],
            }
        )

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            by=["IQR Outliers (%)", "Z-Score Outliers (%)"], ascending=[False, False]
        ).reset_index(drop=True)

    return {
        "numeric_columns": numeric_cols,
        "analyzed_columns": selected_cols,
        "iqr_multiplier": float(iqr_multiplier),
        "z_threshold": float(z_threshold),
        "summary_df": summary_df,
        "details": details,
        "disclaimer": (
            "Potential outliers are statistical anomalies relative to the column distribution. "
            "Outliers are NOT necessarily data errors—they can represent legitimate extreme observations "
            "(e.g., executive salaries, rare clinical measurements, or high-value transactions). "
            "Always verify domain context before removing or capping."
        ),
    }


def _series_stats(series: pd.Series) -> dict[str, Any]:
    """Compute descriptive statistics safely for a numeric Series."""
    valid = _clean_numeric_series(series)
    if valid.empty:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "count": int(len(valid)),
        "mean": round(float(valid.mean()), 4),
        "median": round(float(valid.median()), 4),
        "std": round(float(valid.std(ddof=1)) if len(valid) > 1 else 0.0, 4),
        "min": round(float(valid.min()), 4),
        "max": round(float(valid.max()), 4),
    }


def compare_before_after_outliers(
    df: pd.DataFrame,
    column: str,
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Compare column distribution and summary statistics before vs. after removing detected outliers.
    Never modifies the input DataFrame in place.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")

    if method.lower() == "zscore":
        detection = detect_outliers_zscore(df[column], threshold=z_threshold)
    else:
        detection = detect_outliers_iqr(df[column], multiplier=iqr_multiplier)

    mask = detection["outlier_mask"]
    before_series = _clean_numeric_series(df[column])
    after_df = df.loc[~mask].copy()
    after_series = _clean_numeric_series(after_df[column])

    before_stats = _series_stats(before_series)
    after_stats = _series_stats(after_series)

    comparison_df = pd.DataFrame(
        [
            {"Metric": "Valid Observations", "Before": before_stats["count"], "After": after_stats["count"]},
            {"Metric": "Mean", "Before": before_stats["mean"], "After": after_stats["mean"]},
            {"Metric": "Median", "Before": before_stats["median"], "After": after_stats["median"]},
            {"Metric": "Std Dev", "Before": before_stats["std"], "After": after_stats["std"]},
            {"Metric": "Minimum", "Before": before_stats["min"], "After": after_stats["min"]},
            {"Metric": "Maximum", "Before": before_stats["max"], "After": after_stats["max"]},
        ]
    )

    return {
        "column": column,
        "method": detection["method"],
        "removed_count": int(detection["outlier_count"]),
        "before_series": before_series,
        "after_series": after_series,
        "before_stats": before_stats,
        "after_stats": after_stats,
        "comparison_df": comparison_df,
    }

