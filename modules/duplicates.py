"""Duplicate record detection and non-mutating deduplication utilities."""

from __future__ import annotations

from typing import Any

import pandas as pd


def analyze_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> dict[str, Any]:
    """
    Identify completely duplicated rows (or duplicates across a column subset).

    Args:
        df: Input pandas DataFrame.
        subset: Optional list of column names to check for duplicates. None checks full rows.

    Returns:
        Dictionary containing counts, percentages, duplicate DataFrames, and summary metrics.
    """
    total_rows = int(len(df))
    if total_rows == 0 or df.shape[1] == 0:
        return {
            "total_rows": total_rows,
            "unique_rows": 0,
            "duplicate_count": 0,
            "duplicate_pct": 0.0,
            "all_involved_count": 0,
            "duplicate_rows_df": pd.DataFrame(columns=df.columns),
            "all_occurrences_df": pd.DataFrame(columns=df.columns),
        }

    # Handle unhashable values (e.g. dicts/lists in mixed object columns) safely
    try:
        extra_mask = df.duplicated(subset=subset, keep="first")
        all_mask = df.duplicated(subset=subset, keep=False)
    except TypeError:
        target_df = df[subset] if subset else df
        str_proxy = target_df.astype(str)
        extra_mask = str_proxy.duplicated(keep="first")
        all_mask = str_proxy.duplicated(keep=False)

    duplicate_count = int(extra_mask.sum())
    unique_rows = int(total_rows - duplicate_count)
    duplicate_pct = round((duplicate_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
    all_involved_count = int(all_mask.sum())

    duplicate_rows_df = df.loc[extra_mask].copy()
    all_occurrences_df = df.loc[all_mask].copy()

    if not all_occurrences_df.empty:
        sort_cols = subset if subset else list(all_occurrences_df.columns[: min(3, len(all_occurrences_df.columns))])
        try:
            all_occurrences_df = all_occurrences_df.sort_values(by=sort_cols, na_position="last")
        except TypeError:
            pass

    return {
        "total_rows": total_rows,
        "unique_rows": unique_rows,
        "duplicate_count": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "all_involved_count": all_involved_count,
        "duplicate_rows_df": duplicate_rows_df,
        "all_occurrences_df": all_occurrences_df,
    }


def remove_duplicates(df: pd.DataFrame, subset: list[str] | None = None, keep: str = "first") -> pd.DataFrame:
    """
    Return a copy of the DataFrame with duplicate rows removed.
    Never modifies the input DataFrame in place.
    """
    if df.empty:
        return df.copy()
    try:
        return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    except TypeError:
        target_df = df[subset] if subset else df
        mask = ~target_df.astype(str).duplicated(keep=keep)
        return df.loc[mask].copy().reset_index(drop=True)

