"""Missing value detection, distribution analysis, and remediation recommendations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _recommend_missing_action(series: pd.Series, missing_pct: float) -> str:
    """Generate a tailored recommendation based on column dtype and missing percentage."""
    if missing_pct == 0:
        return "No action needed (complete column)."
    if missing_pct >= 50.0:
        return "Consider dropping column (>50% missing) unless missingness itself is informative; add missing indicator if retained."
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if missing_pct < 5.0:
            return "Low missingness: impute with median (robust to skew/outliers) or mean, or drop affected rows."
        return "Moderate missingness: use median imputation or model-based/KNN imputation, plus a binary missingness flag."
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Impute via forward/backward fill for time-ordered data, or drop rows with missing timestamps."
    if missing_pct < 5.0:
        return "Low missingness: impute with mode (most frequent category) or assign 'Unknown'."
    return "Moderate missingness: assign an explicit 'Missing'/'Unknown' category to preserve sample size."


def _classify_missing_severity(missing_pct: float, excessive_threshold: float) -> str:
    """Classify column missingness into severity tiers."""
    if missing_pct == 0:
        return "Complete"
    if missing_pct < 5.0:
        return "Low"
    if missing_pct < excessive_threshold:
        return "Moderate"
    return "Excessive"


def analyze_missing_values(df: pd.DataFrame, excessive_threshold: float = 30.0) -> dict[str, Any]:
    """
    Analyze missing values across all columns of a DataFrame.

    Args:
        df: Input pandas DataFrame.
        excessive_threshold: Percentage threshold above which missing values are flagged excessive.

    Returns:
        Dictionary containing overall stats, per-column summary DataFrame, excessive columns list,
        heatmap matrix DataFrame, and high-level recommendations.
    """
    total_rows, total_cols = df.shape
    total_cells = int(total_rows * total_cols)

    if total_rows == 0 or total_cols == 0:
        empty_summary = pd.DataFrame(
            columns=[
                "Column",
                "Data Type",
                "Missing Count",
                "Present Count",
                "Missing (%)",
                "Severity",
                "Recommendation",
            ]
        )
        return {
            "total_rows": int(total_rows),
            "total_cols": int(total_cols),
            "total_cells": 0,
            "total_missing_cells": 0,
            "overall_missing_pct": 0.0,
            "columns_with_missing": 0,
            "complete_rows": 0,
            "rows_with_missing": 0,
            "excessive_threshold": float(excessive_threshold),
            "excessive_columns": [],
            "summary_df": empty_summary,
            "heatmap_matrix": pd.DataFrame(),
            "recommendations": ["Dataset is empty; no missing value analysis possible."],
        }

    missing_counts = df.isna().sum()
    total_missing_cells = int(missing_counts.sum())
    overall_missing_pct = round((total_missing_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

    rows_with_any_missing = int(df.isna().any(axis=1).sum())
    complete_rows = int(total_rows - rows_with_any_missing)

    records = []
    excessive_columns: list[str] = []

    for col in df.columns:
        m_count = int(missing_counts[col])
        present_count = int(total_rows - m_count)
        m_pct = round((m_count / total_rows) * 100.0, 2)
        severity = _classify_missing_severity(m_pct, excessive_threshold)
        if m_pct >= excessive_threshold:
            excessive_columns.append(col)

        records.append(
            {
                "Column": col,
                "Data Type": str(df[col].dtype),
                "Missing Count": m_count,
                "Present Count": present_count,
                "Missing (%)": m_pct,
                "Severity": severity,
                "Recommendation": _recommend_missing_action(df[col], m_pct),
            }
        )

    summary_df = pd.DataFrame(records).sort_values(
        by=["Missing (%)", "Missing Count"], ascending=[False, False]
    ).reset_index(drop=True)

    # Downsample rows evenly for responsive heatmap rendering on large datasets
    max_heatmap_rows = 150
    if total_rows > max_heatmap_rows:
        indices = np.linspace(0, total_rows - 1, max_heatmap_rows, dtype=int)
        heatmap_source = df.iloc[indices]
    else:
        heatmap_source = df
    heatmap_matrix = heatmap_source.isna().astype(int)

    columns_with_missing = int((summary_df["Missing Count"] > 0).sum())

    # Global recommendations
    recommendations: list[str] = []
    if total_missing_cells == 0:
        recommendations.append("No missing values detected across any column.")
    else:
        recommendations.append(
            f"{columns_with_missing} of {total_cols} columns contain missing values "
            f"({total_missing_cells:,} missing cells; {overall_missing_pct:.2f}% overall)."
        )
        if excessive_columns:
            recommendations.append(
                f"Columns exceeding {excessive_threshold:.0f}% missingness ({', '.join(excessive_columns)}) "
                "may degrade model reliability if naively imputed; evaluate dropping or creating missingness indicators."
            )
        if rows_with_any_missing / total_rows > 0.25:
            recommendations.append(
                "More than 25% of rows contain at least one missing value; prefer column-wise imputation over listwise row deletion."
            )
        else:
            recommendations.append(
                "Missingness affects a relatively small share of rows; targeted imputation or selective row dropping is feasible."
            )

    return {
        "total_rows": int(total_rows),
        "total_cols": int(total_cols),
        "total_cells": total_cells,
        "total_missing_cells": total_missing_cells,
        "overall_missing_pct": overall_missing_pct,
        "columns_with_missing": columns_with_missing,
        "complete_rows": complete_rows,
        "rows_with_missing": rows_with_any_missing,
        "excessive_threshold": float(excessive_threshold),
        "excessive_columns": excessive_columns,
        "summary_df": summary_df,
        "heatmap_matrix": heatmap_matrix,
        "recommendations": recommendations,
    }

