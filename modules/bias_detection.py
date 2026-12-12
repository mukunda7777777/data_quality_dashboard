"""Preliminary statistical data bias and group-disparity screening module."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BIAS_DISCLAIMER = (
    "Statistical Screening Disclaimer: These metrics are preliminary statistical screening indicators "
    "designed to surface representation skew, missingness differences, and outcome disparities across groups. "
    "They are NOT proof of unlawful discrimination, causal bias, or legal fairness certification. "
    "Interpret findings alongside domain context, confounding variables, and ethical review."
)


def get_binary_target_candidates(df: pd.DataFrame) -> list[str]:
    """Return columns that contain exactly 2 distinct non-null values (candidate binary targets)."""
    candidates: list[str] = []
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        try:
            nunique = int(non_null.nunique())
        except TypeError:
            nunique = int(non_null.astype(str).nunique())
        if nunique == 2:
            candidates.append(col)
    return candidates


def analyze_group_representation(df: pd.DataFrame, group_col: str) -> dict[str, Any]:
    """
    Analyze sample size and representation parity across categories of a user-selected group column.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset.")

    total_rows = int(len(df))
    missing_group_count = int(df[group_col].isna().sum())
    valid = df[group_col].dropna().astype(str)

    if valid.empty:
        return {
            "group_col": group_col,
            "total_rows": total_rows,
            "valid_rows": 0,
            "missing_group_count": missing_group_count,
            "num_groups": 0,
            "representation_ratio": None,
            "is_skewed": False,
            "table": pd.DataFrame(columns=["Group", "Count", "Share (%)", "Parity vs Largest"]),
        }

    counts = valid.value_counts()
    valid_rows = int(len(valid))
    max_count = int(counts.iloc[0])
    min_count = int(counts.iloc[-1])

    rows = []
    for grp, cnt in counts.items():
        cnt_int = int(cnt)
        share_pct = round((cnt_int / valid_rows) * 100.0, 2) if valid_rows > 0 else 0.0
        parity_vs_max = round(cnt_int / max_count, 3) if max_count > 0 else 0.0
        rows.append(
            {
                "Group": str(grp),
                "Count": cnt_int,
                "Share (%)": share_pct,
                "Parity vs Largest": parity_vs_max,
            }
        )

    rep_ratio = round(min_count / max_count, 3) if max_count > 0 else None
    is_skewed = rep_ratio is not None and len(counts) > 1 and rep_ratio < 0.5

    return {
        "group_col": group_col,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "missing_group_count": missing_group_count,
        "num_groups": int(len(counts)),
        "representation_ratio": rep_ratio,
        "is_skewed": is_skewed,
        "table": pd.DataFrame(rows),
    }


def analyze_group_missingness(df: pd.DataFrame, group_col: str) -> dict[str, Any]:
    """
    Compute overall and per-column missing value percentages broken down by group.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset.")

    other_cols = [c for c in df.columns if c != group_col]
    valid_df = df.dropna(subset=[group_col]).copy()
    if valid_df.empty or not other_cols:
        return {
            "group_col": group_col,
            "overall_by_group": pd.DataFrame(columns=["Group", "Records", "Missing Cells", "Missing Rate (%)"]),
            "per_column_matrix": pd.DataFrame(),
            "max_gap_pct": 0.0,
        }

    valid_df["_grp_str"] = valid_df[group_col].astype(str)
    overall_rows = []
    matrix_data: dict[str, dict[str, float]] = {}

    for grp, grp_df in valid_df.groupby("_grp_str", sort=True):
        n_rows = int(len(grp_df))
        total_cells = n_rows * len(other_cols)
        miss_per_col = grp_df[other_cols].isna().sum()
        total_miss = int(miss_per_col.sum())
        rate_pct = round((total_miss / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

        overall_rows.append(
            {
                "Group": str(grp),
                "Records": n_rows,
                "Missing Cells": total_miss,
                "Missing Rate (%)": rate_pct,
            }
        )
        matrix_data[str(grp)] = {
            col: round((int(miss_per_col[col]) / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
            for col in other_cols
        }

    overall_df = pd.DataFrame(overall_rows).sort_values("Missing Rate (%)", ascending=False).reset_index(drop=True)
    matrix_df = pd.DataFrame.from_dict(matrix_data, orient="index")
    matrix_df.index.name = "Group"

    max_gap_pct = 0.0
    if len(overall_df) >= 2:
        max_gap_pct = round(
            float(overall_df["Missing Rate (%)"].max() - overall_df["Missing Rate (%)"].min()), 2
        )

    return {
        "group_col": group_col,
        "overall_by_group": overall_df,
        "per_column_matrix": matrix_df,
        "max_gap_pct": max_gap_pct,
    }


def analyze_numerical_disparities(
    df: pd.DataFrame,
    group_col: str,
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compare numerical feature distributions across groups using summary stats and Kruskal-Wallis H-test.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset.")

    available_num = [
        c
        for c in df.columns
        if c != group_col and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    selected = [c for c in (numeric_cols or available_num) if c in available_num]

    valid_df = df.dropna(subset=[group_col]).copy()
    if valid_df.empty or not selected:
        return {
            "group_col": group_col,
            "analyzed_columns": [],
            "group_stats_df": pd.DataFrame(),
            "test_summary_df": pd.DataFrame(),
        }

    valid_df["_grp_str"] = valid_df[group_col].astype(str)
    stat_rows = []
    test_rows = []

    for col in selected:
        col_numeric = pd.to_numeric(valid_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        temp = pd.DataFrame({"group": valid_df["_grp_str"], "value": col_numeric}).dropna()

        samples = []
        for grp, sub in temp.groupby("group", sort=True):
            vals = sub["value"].to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            samples.append(vals)
            stat_rows.append(
                {
                    "Feature": col,
                    "Group": str(grp),
                    "Count": int(len(vals)),
                    "Mean": round(float(np.mean(vals)), 4),
                    "Median": round(float(np.median(vals)), 4),
                    "Std Dev": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                }
            )

        p_val = None
        h_stat = None
        significant = False
        note = ""
        # Kruskal-Wallis requires >= 2 groups and non-identical values across all samples
        if len(samples) >= 2 and all(len(s) >= 2 for s in samples):
            combined = np.concatenate(samples)
            if np.unique(combined).size > 1:
                try:
                    h_raw, p_raw = stats.kruskal(*samples)
                    h_stat = round(float(h_raw), 4)
                    p_val = round(float(p_raw), 6)
                    significant = bool(p_raw < 0.05)
                except ValueError:
                    note = "Test inapplicable (identical values)."
            else:
                note = "Constant feature across all groups."
        else:
            note = "Insufficient group sample sizes for Kruskal-Wallis test."

        test_rows.append(
            {
                "Feature": col,
                "Kruskal-Wallis H": h_stat,
                "p-value": p_val,
                "Difference Flag (p < 0.05)": "Yes" if significant else "No",
                "Note": note,
            }
        )

    return {
        "group_col": group_col,
        "analyzed_columns": selected,
        "group_stats_df": pd.DataFrame(stat_rows),
        "test_summary_df": pd.DataFrame(test_rows),
    }


def analyze_outcome_disparities(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    favorable_outcome: Any,
) -> dict[str, Any]:
    """
    Compute group-wise outcome proportions, demographic parity difference (DPD),
    disparate impact ratio (DIR), and Chi-square test of independence.
    """
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in dataset.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    if group_col == target_col:
        raise ValueError("Group attribute and target column must be different columns.")

    valid = df[[group_col, target_col]].dropna().copy()
    if valid.empty:
        return {
            "group_col": group_col,
            "target_col": target_col,
            "favorable_outcome": str(favorable_outcome),
            "valid_rows": 0,
            "group_rates_df": pd.DataFrame(),
            "proportion_crosstab_df": pd.DataFrame(),
            "demographic_parity_difference": None,
            "disparate_impact_ratio": None,
            "chi2_pvalue": None,
            "highest_rate_group": None,
            "lowest_rate_group": None,
            "flags": ["No valid non-null pairs of group and target values found."],
            "disclaimer": BIAS_DISCLAIMER,
        }

    valid["_grp"] = valid[group_col].astype(str)
    valid["_tgt"] = valid[target_col].astype(str)
    fav_str = str(favorable_outcome)

    # Full group x target proportion crosstab (%)
    counts_ct = pd.crosstab(valid["_grp"], valid["_tgt"])
    prop_ct = (pd.crosstab(valid["_grp"], valid["_tgt"], normalize="index") * 100.0).round(2)
    prop_ct.index.name = "Group"

    # Favorable outcome rate per group
    valid["_is_fav"] = (valid["_tgt"] == fav_str).astype(int)
    rate_rows = []
    for grp, sub in valid.groupby("_grp", sort=True):
        total = int(len(sub))
        fav_cnt = int(sub["_is_fav"].sum())
        rate = fav_cnt / total if total > 0 else 0.0
        rate_rows.append(
            {
                "Group": str(grp),
                "Total Records": total,
                "Favorable Count": fav_cnt,
                "Favorable Rate": round(rate, 4),
                "Favorable Rate (%)": round(rate * 100.0, 2),
            }
        )

    group_rates_df = pd.DataFrame(rate_rows).sort_values("Favorable Rate", ascending=False).reset_index(drop=True)

    dpd: float | None = None
    dir_ratio: float | None = None
    highest_grp: str | None = None
    lowest_grp: str | None = None

    if len(group_rates_df) >= 2:
        max_rate = float(group_rates_df["Favorable Rate"].max())
        min_rate = float(group_rates_df["Favorable Rate"].min())
        dpd = round(max_rate - min_rate, 4)
        dir_ratio = round(min_rate / max_rate, 4) if max_rate > 0 else None
        highest_grp = str(group_rates_df.iloc[0]["Group"])
        lowest_grp = str(group_rates_df.iloc[-1]["Group"])

    # Chi-square test on contingency table
    chi2_pvalue: float | None = None
    if counts_ct.shape[0] >= 2 and counts_ct.shape[1] >= 2:
        try:
            _, p_raw, _, _ = stats.chi2_contingency(counts_ct)
            chi2_pvalue = round(float(p_raw), 6)
        except ValueError:
            chi2_pvalue = None

    flags: list[str] = []
    if dpd is not None:
        if dpd >= 0.10:
            flags.append(
                f"Notable Demographic Parity Difference of {dpd:.3f} ({dpd * 100:.1f} percentage points) "
                f"between '{highest_grp}' and '{lowest_grp}'."
            )
        else:
            flags.append(
                f"Demographic Parity Difference is {dpd:.3f} ({dpd * 100:.1f} percentage points), within <10 pp threshold."
            )
    if dir_ratio is not None:
        if dir_ratio < 0.80:
            flags.append(
                f"Disparate Impact Ratio is {dir_ratio:.3f} (< 0.80 screening heuristic) — inspect group outcomes closely."
            )
        else:
            flags.append(f"Disparate Impact Ratio is {dir_ratio:.3f} (>= 0.80).")
    if chi2_pvalue is not None:
        if chi2_pvalue < 0.05:
            flags.append(f"Chi-square test indicates statistically significant group-outcome association (p = {chi2_pvalue:.4g}).")
        else:
            flags.append(f"Chi-square test did not detect statistically significant association (p = {chi2_pvalue:.4g}).")

    return {
        "group_col": group_col,
        "target_col": target_col,
        "favorable_outcome": fav_str,
        "valid_rows": int(len(valid)),
        "group_rates_df": group_rates_df,
        "proportion_crosstab_df": prop_ct,
        "demographic_parity_difference": dpd,
        "disparate_impact_ratio": dir_ratio,
        "chi2_pvalue": chi2_pvalue,
        "highest_rate_group": highest_grp,
        "lowest_rate_group": lowest_grp,
        "flags": flags,
        "disclaimer": BIAS_DISCLAIMER,
    }


def run_bias_screening(
    df: pd.DataFrame,
    group_col: str,
    target_col: str | None = None,
    favorable_outcome: Any = None,
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Run complete preliminary bias screening across representation, missingness, numeric, and outcome dimensions."""
    representation = analyze_group_representation(df, group_col)
    missingness = analyze_group_missingness(df, group_col)
    numeric = analyze_numerical_disparities(df, group_col, numeric_cols=numeric_cols)
    outcome = None
    if target_col and favorable_outcome is not None and target_col != group_col:
        outcome = analyze_outcome_disparities(df, group_col, target_col, favorable_outcome)

    return {
        "group_col": group_col,
        "representation": representation,
        "missingness": missingness,
        "numeric": numeric,
        "outcome": outcome,
        "disclaimer": BIAS_DISCLAIMER,
    }

