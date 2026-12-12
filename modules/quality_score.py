"""Transparent heuristic data quality scoring system with documented weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from modules.outliers import detect_outliers_iqr

QUALITY_WEIGHTS: dict[str, float] = {
    "completeness": 0.35,
    "uniqueness": 0.25,
    "validity": 0.20,
    "consistency": 0.20,
}

QUALITY_DISCLAIMER = (
    "Heuristic Quality Indicator: These scores provide a transparent, rule-based summary of dataset health "
    "using documented weights (Completeness 35%, Uniqueness 25%, Validity 20%, Consistency 20%). "
    "They are intended for exploratory diagnostics and are NOT an industry-standard audit or certification."
)


def _compute_validity_details(df: pd.DataFrame) -> tuple[float, list[str]]:
    """
    Evaluate cell-level validity across numeric and text columns:
    - Numeric columns: infinite values (+/-inf) and extreme IQR outliers (3.0 * IQR fence).
    - String/object columns: blank or whitespace-only strings (non-null cells that are empty after strip).
    """
    total_non_null = int(df.notna().sum().sum())
    if total_non_null == 0:
        return 0.0, ["No non-null values exist to evaluate validity."]

    invalid_cells = 0
    notes: list[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            num = pd.to_numeric(series, errors="coerce")
            inf_count = int(np.isinf(num.dropna()).sum())
            invalid_cells += inf_count
            if inf_count > 0:
                notes.append(f"Column '{col}' contains {inf_count} infinite (+/-inf) value(s).")

            # Extreme anomaly fence (3.0 * IQR) flags severe numeric validity outliers
            iqr_res = detect_outliers_iqr(series, multiplier=3.0)
            extreme_cnt = int(iqr_res["outlier_count"])
            invalid_cells += extreme_cnt
            if extreme_cnt > 0:
                notes.append(
                    f"Column '{col}' has {extreme_cnt} extreme numeric value(s) beyond 3.0xIQR bounds."
                )
        elif series.dtype == object or pd.api.types.is_string_dtype(series):
            non_null_str = series.dropna().astype(str)
            blank_count = int((non_null_str.str.strip() == "").sum())
            invalid_cells += blank_count
            if blank_count > 0:
                notes.append(f"Column '{col}' contains {blank_count} whitespace-only/empty string value(s).")

    invalid_cells = min(invalid_cells, total_non_null)
    score = round(max(0.0, (1.0 - (invalid_cells / total_non_null)) * 100.0), 2)
    return score, notes


def _compute_consistency_details(df: pd.DataFrame) -> tuple[float, list[str]]:
    """
    Evaluate structural and formatting consistency per column:
    - Mixed Python types within object columns (e.g., numbers mixed with strings)
    - Case inconsistencies in categorical strings (e.g., 'Male' vs 'male')
    - Leading/trailing whitespace inconsistencies in string values
    - Zero-variance (constant) columns when dataset has > 1 row
    """
    n_cols = int(df.shape[1])
    n_rows = int(df.shape[0])
    if n_cols == 0 or n_rows == 0:
        return 0.0, ["Dataset is empty; consistency cannot be evaluated."]

    col_scores: list[float] = []
    notes: list[str] = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        col_penalty = 0.0

        if non_null.empty:
            col_scores.append(50.0)
            notes.append(f"Column '{col}' is 100% missing.")
            continue

        # Check constant/zero-variance column on multi-row datasets
        try:
            nunique = int(non_null.nunique())
        except TypeError:
            nunique = int(non_null.astype(str).nunique())

        if n_rows > 1 and nunique <= 1:
            col_penalty += 25.0
            notes.append(f"Column '{col}' has constant value (zero variance).")

        # Check object/string column consistency
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            raw_types = {type(v).__name__ for v in non_null}
            if len(raw_types) > 1:
                col_penalty += 30.0
                notes.append(f"Column '{col}' mixes Python types ({', '.join(sorted(raw_types))}).")

            str_vals = non_null.astype(str)
            # Leading/trailing whitespace check
            has_ws = int((str_vals != str_vals.str.strip()).sum())
            if has_ws > 0:
                ws_ratio = has_ws / len(str_vals)
                col_penalty += min(25.0, ws_ratio * 50.0)
                notes.append(f"Column '{col}' has {has_ws} value(s) with leading/trailing whitespace.")

            # Casing collisions (distinct raw strings that collapse when lowercased/stripped)
            raw_unique = str_vals.str.strip().nunique()
            norm_unique = str_vals.str.strip().str.lower().nunique()
            if raw_unique > norm_unique:
                collisions = raw_unique - norm_unique
                col_penalty += min(30.0, collisions * 10.0)
                notes.append(
                    f"Column '{col}' has {collisions} case-variant label collision(s) (e.g., 'Yes' vs 'yes')."
                )

        col_scores.append(max(0.0, 100.0 - col_penalty))

    overall_consistency = round(float(np.mean(col_scores)), 2)
    return overall_consistency, notes


def _assign_tier(score: float) -> str:
    """Map numeric quality score (0-100) to a descriptive tier label."""
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 55:
        return "Fair"
    return "Needs Attention"


def compute_quality_score(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute transparent data quality scores (Completeness, Uniqueness, Validity, Consistency)
    and an overall weighted score, along with major issues and corrective recommendations.
    """
    rows, cols = df.shape
    total_cells = rows * cols

    if rows == 0 or cols == 0:
        return {
            "overall_score": 0.0,
            "tier": "Empty Dataset",
            "weights": QUALITY_WEIGHTS,
            "dimensions": {
                "Completeness": 0.0,
                "Uniqueness": 0.0,
                "Validity": 0.0,
                "Consistency": 0.0,
            },
            "summary_df": pd.DataFrame(
                [
                    {"Dimension": k.title(), "Score": 0.0, "Weight (%)": int(v * 100)}
                    for k, v in QUALITY_WEIGHTS.items()
                ]
            ),
            "major_issues": ["Dataset has zero rows or zero columns."],
            "recommendations": ["Upload a non-empty CSV, XLSX, or XLS dataset."],
            "disclaimer": QUALITY_DISCLAIMER,
        }

    # 1. Completeness: proportion of non-missing cells
    missing_cells = int(df.isna().sum().sum())
    completeness = round(max(0.0, (1.0 - (missing_cells / total_cells)) * 100.0), 2)

    # 2. Uniqueness: proportion of non-duplicate rows
    try:
        dup_rows = int(df.duplicated(keep="first").sum())
    except TypeError:
        dup_rows = int(df.astype(str).duplicated(keep="first").sum())
    uniqueness = round(max(0.0, (1.0 - (dup_rows / rows)) * 100.0), 2)

    # 3. Validity
    validity, validity_notes = _compute_validity_details(df)

    # 4. Consistency
    consistency, consistency_notes = _compute_consistency_details(df)

    overall_score = round(
        completeness * QUALITY_WEIGHTS["completeness"]
        + uniqueness * QUALITY_WEIGHTS["uniqueness"]
        + validity * QUALITY_WEIGHTS["validity"]
        + consistency * QUALITY_WEIGHTS["consistency"],
        2,
    )

    major_issues: list[str] = []
    recommendations: list[str] = []

    if missing_cells > 0:
        miss_pct = (missing_cells / total_cells) * 100.0
        major_issues.append(f"Missing data: {missing_cells:,} missing cells ({miss_pct:.2f}% of dataset).")
        recommendations.append("Use the Data Cleaning module to impute missing values or drop sparse columns.")

    if dup_rows > 0:
        dup_pct = (dup_rows / rows) * 100.0
        major_issues.append(f"Duplicate records: {dup_rows:,} duplicate rows ({dup_pct:.2f}%).")
        recommendations.append("Remove exact duplicate rows before model training or aggregation.")

    major_issues.extend(validity_notes[:5])
    major_issues.extend(consistency_notes[:5])

    if validity < 95.0:
        recommendations.append("Inspect extreme numerical outliers and clean blank/infinite entries in Data Cleaning.")
    if consistency < 95.0:
        recommendations.append("Trim whitespace, standardize label casing, and resolve mixed-type columns.")

    if not major_issues:
        major_issues.append("No major structural or quality anomalies detected.")
        recommendations.append("Dataset appears clean; proceed to class balance and bias screening.")

    dimensions = {
        "Completeness": completeness,
        "Uniqueness": uniqueness,
        "Validity": validity,
        "Consistency": consistency,
    }

    summary_df = pd.DataFrame(
        [
            {
                "Dimension": "Completeness",
                "Score": completeness,
                "Weight (%)": int(QUALITY_WEIGHTS["completeness"] * 100),
                "Weighted Contribution": round(completeness * QUALITY_WEIGHTS["completeness"], 2),
                "Rationale": f"{total_cells - missing_cells:,} / {total_cells:,} cells populated",
            },
            {
                "Dimension": "Uniqueness",
                "Score": uniqueness,
                "Weight (%)": int(QUALITY_WEIGHTS["uniqueness"] * 100),
                "Weighted Contribution": round(uniqueness * QUALITY_WEIGHTS["uniqueness"], 2),
                "Rationale": f"{rows - dup_rows:,} / {rows:,} distinct rows",
            },
            {
                "Dimension": "Validity",
                "Score": validity,
                "Weight (%)": int(QUALITY_WEIGHTS["validity"] * 100),
                "Weighted Contribution": round(validity * QUALITY_WEIGHTS["validity"], 2),
                "Rationale": "Free of +/-inf, blank strings, and extreme 3xIQR anomalies",
            },
            {
                "Dimension": "Consistency",
                "Score": consistency,
                "Weight (%)": int(QUALITY_WEIGHTS["consistency"] * 100),
                "Weighted Contribution": round(consistency * QUALITY_WEIGHTS["consistency"], 2),
                "Rationale": "Type homogeneity, casing consistency, whitespace, variance",
            },
        ]
    )

    return {
        "overall_score": overall_score,
        "tier": _assign_tier(overall_score),
        "weights": QUALITY_WEIGHTS,
        "dimensions": dimensions,
        "summary_df": summary_df,
        "major_issues": major_issues,
        "recommendations": recommendations,
        "disclaimer": QUALITY_DISCLAIMER,
    }

