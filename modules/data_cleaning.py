"""Non-mutating data cleaning pipeline and CSV/Excel export helpers."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

from modules.outliers import detect_outliers_iqr, detect_outliers_zscore
from modules.quality_score import compute_quality_score


def apply_cleaning_pipeline(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply user-selected cleaning steps to a copy of the DataFrame.
    The original input DataFrame is never modified in place.

    Supported config keys:
        - trim_whitespace (bool): strip leading/trailing spaces and turn empty strings into NaN.
        - remove_duplicates (bool): drop exact duplicate rows (keep='first').
        - drop_high_missing_cols (bool): drop columns whose missing % >= missing_col_threshold.
        - missing_col_threshold (float): threshold percentage (default 50.0).
        - numeric_missing_strategy (str): 'none' | 'median' | 'mean' | 'zero' | 'drop_rows'
        - categorical_missing_strategy (str): 'none' | 'mode' | 'constant' | 'drop_rows'
        - categorical_fill_value (str): fill value when categorical_missing_strategy == 'constant'
        - outlier_action (str): 'none' | 'cap' | 'remove'
        - outlier_method (str): 'iqr' | 'zscore'
        - outlier_columns (list[str]): numeric columns to clean outliers on
        - iqr_multiplier (float): default 1.5
        - z_threshold (float): default 3.0
    """
    cleaned = df.copy(deep=True)
    actions_log: list[str] = []

    before_rows, before_cols = df.shape
    before_missing = int(df.isna().sum().sum())
    try:
        before_dups = int(df.duplicated(keep="first").sum())
    except TypeError:
        before_dups = int(df.astype(str).duplicated(keep="first").sum())

    # 1. Optional whitespace trimming & blank-to-NaN normalization
    if config.get("trim_whitespace", False):
        trimmed_cols = 0
        for col in cleaned.columns:
            if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
                non_null_mask = cleaned[col].notna()
                if non_null_mask.any():
                    cleaned.loc[non_null_mask, col] = (
                        cleaned.loc[non_null_mask, col].astype(str).str.strip()
                    )
                    cleaned[col] = cleaned[col].replace("", np.nan)
                    trimmed_cols += 1
        actions_log.append(f"Trimmed whitespace and normalized blank strings across {trimmed_cols} text column(s).")

    # 2. Optional duplicate removal
    if config.get("remove_duplicates", False):
        rows_pre = len(cleaned)
        try:
            cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
        except TypeError:
            mask = ~cleaned.astype(str).duplicated(keep="first")
            cleaned = cleaned.loc[mask].copy().reset_index(drop=True)
        removed = rows_pre - len(cleaned)
        actions_log.append(f"Removed {removed:,} exact duplicate row(s).")

    # 3. Optional dropping of sparse columns
    if config.get("drop_high_missing_cols", False) and len(cleaned) > 0:
        threshold = float(config.get("missing_col_threshold", 50.0))
        miss_pct = (cleaned.isna().sum() / len(cleaned)) * 100.0
        cols_to_drop = [c for c in cleaned.columns if miss_pct[c] >= threshold]
        if cols_to_drop:
            cleaned = cleaned.drop(columns=cols_to_drop)
            actions_log.append(
                f"Dropped {len(cols_to_drop)} column(s) with >= {threshold:.0f}% missingness: {', '.join(cols_to_drop)}."
            )
        else:
            actions_log.append(f"No columns exceeded {threshold:.0f}% missingness threshold.")

    # 4. Missing value handling (numeric & categorical independently)
    num_strategy = config.get("numeric_missing_strategy", "none")
    cat_strategy = config.get("categorical_missing_strategy", "none")
    fill_const = config.get("categorical_fill_value", "Unknown")

    if num_strategy == "drop_rows" or cat_strategy == "drop_rows":
        subset_cols: list[str] = []
        if num_strategy == "drop_rows":
            subset_cols.extend(
                [c for c in cleaned.columns if pd.api.types.is_numeric_dtype(cleaned[c]) and not pd.api.types.is_bool_dtype(cleaned[c])]
            )
        if cat_strategy == "drop_rows":
            subset_cols.extend(
                [c for c in cleaned.columns if not (pd.api.types.is_numeric_dtype(cleaned[c]) and not pd.api.types.is_bool_dtype(cleaned[c]))]
            )
        if subset_cols:
            pre_len = len(cleaned)
            cleaned = cleaned.dropna(subset=subset_cols).reset_index(drop=True)
            actions_log.append(f"Dropped {pre_len - len(cleaned):,} row(s) containing missing values in selected column types.")

    if num_strategy in {"median", "mean", "zero"}:
        imputed_num = 0
        for col in cleaned.columns:
            if pd.api.types.is_numeric_dtype(cleaned[col]) and not pd.api.types.is_bool_dtype(cleaned[col]):
                miss_cnt = int(cleaned[col].isna().sum())
                if miss_cnt == 0:
                    continue
                valid_vals = pd.to_numeric(cleaned[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if valid_vals.empty:
                    continue
                if num_strategy == "median":
                    fill_val = float(valid_vals.median())
                elif num_strategy == "mean":
                    fill_val = float(valid_vals.mean())
                else:
                    fill_val = 0.0
                # Cast safely if integer column gets float fill
                if pd.api.types.is_integer_dtype(cleaned[col]) and not float(fill_val).is_integer():
                    cleaned[col] = cleaned[col].astype(float)
                cleaned[col] = cleaned[col].fillna(fill_val)
                imputed_num += miss_cnt
        actions_log.append(f"Imputed {imputed_num:,} numeric missing cell(s) using '{num_strategy}'.")

    if cat_strategy in {"mode", "constant"}:
        imputed_cat = 0
        for col in cleaned.columns:
            is_num = pd.api.types.is_numeric_dtype(cleaned[col]) and not pd.api.types.is_bool_dtype(cleaned[col])
            if is_num:
                continue
            miss_cnt = int(cleaned[col].isna().sum())
            if miss_cnt == 0:
                continue
            if cat_strategy == "mode":
                mode_vals = cleaned[col].dropna().mode()
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else fill_const
            else:
                fill_val = fill_const
            if isinstance(cleaned[col].dtype, pd.CategoricalDtype):
                if fill_val not in cleaned[col].cat.categories:
                    cleaned[col] = cleaned[col].cat.add_categories([fill_val])
            cleaned[col] = cleaned[col].fillna(fill_val)
            imputed_cat += miss_cnt
        actions_log.append(f"Imputed {imputed_cat:,} categorical/text missing cell(s) using '{cat_strategy}'.")

    # 5. Outlier handling (remove or cap)
    outlier_action = config.get("outlier_action", "none")
    outlier_method = config.get("outlier_method", "iqr")
    outlier_cols = [c for c in config.get("outlier_columns", []) if c in cleaned.columns]
    iqr_mult = float(config.get("iqr_multiplier", 1.5))
    z_thresh = float(config.get("z_threshold", 3.0))

    if outlier_action in {"cap", "remove"} and outlier_cols and not cleaned.empty:
        if outlier_action == "remove":
            combined_outlier_mask = pd.Series(False, index=cleaned.index)
            for col in outlier_cols:
                if not pd.api.types.is_numeric_dtype(cleaned[col]):
                    continue
                res = (
                    detect_outliers_zscore(cleaned[col], threshold=z_thresh)
                    if outlier_method == "zscore"
                    else detect_outliers_iqr(cleaned[col], multiplier=iqr_mult)
                )
                combined_outlier_mask |= res["outlier_mask"]
            pre_len = len(cleaned)
            cleaned = cleaned.loc[~combined_outlier_mask].copy().reset_index(drop=True)
            actions_log.append(
                f"Removed {pre_len - len(cleaned):,} row(s) flagged as outliers ({outlier_method.upper()}) across {len(outlier_cols)} column(s)."
            )
        elif outlier_action == "cap":
            capped_total = 0
            for col in outlier_cols:
                if not pd.api.types.is_numeric_dtype(cleaned[col]):
                    continue
                valid = pd.to_numeric(cleaned[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if len(valid) < 4:
                    continue
                if outlier_method == "zscore":
                    mean_v = float(valid.mean())
                    std_v = float(valid.std(ddof=0))
                    if std_v == 0.0:
                        continue
                    low = mean_v - z_thresh * std_v
                    high = mean_v + z_thresh * std_v
                else:
                    q1 = float(valid.quantile(0.25))
                    q3 = float(valid.quantile(0.75))
                    iqr = q3 - q1
                    low = q1 - iqr_mult * iqr
                    high = q3 + iqr_mult * iqr

                num_col = pd.to_numeric(cleaned[col], errors="coerce")
                exceed_mask = (num_col < low) | (num_col > high)
                capped_cnt = int(exceed_mask.sum())
                if capped_cnt > 0:
                    if pd.api.types.is_integer_dtype(cleaned[col]):
                        cleaned[col] = cleaned[col].astype(float)
                    cleaned[col] = num_col.clip(lower=low, upper=high)
                    capped_total += capped_cnt
            actions_log.append(
                f"Capped (Winsorized) {capped_total:,} value(s) to {outlier_method.upper()} bounds across {len(outlier_cols)} column(s)."
            )

    if not actions_log:
        actions_log.append("No cleaning transformations were selected; dataset remains unchanged.")

    after_rows, after_cols = cleaned.shape
    after_missing = int(cleaned.isna().sum().sum())
    try:
        after_dups = int(cleaned.duplicated(keep="first").sum())
    except TypeError:
        after_dups = int(cleaned.astype(str).duplicated(keep="first").sum())

    before_quality = compute_quality_score(df)
    after_quality = compute_quality_score(cleaned)

    comparison_df = pd.DataFrame(
        [
            {"Metric": "Rows", "Before": before_rows, "After": after_rows, "Delta": after_rows - before_rows},
            {"Metric": "Columns", "Before": before_cols, "After": after_cols, "Delta": after_cols - before_cols},
            {"Metric": "Missing Cells", "Before": before_missing, "After": after_missing, "Delta": after_missing - before_missing},
            {"Metric": "Duplicate Rows", "Before": before_dups, "After": after_dups, "Delta": after_dups - before_dups},
            {
                "Metric": "Overall Quality Score",
                "Before": before_quality["overall_score"],
                "After": after_quality["overall_score"],
                "Delta": round(after_quality["overall_score"] - before_quality["overall_score"], 2),
            },
        ]
    )

    summary = {
        "actions_log": actions_log,
        "comparison_df": comparison_df,
        "before_quality": before_quality,
        "after_quality": after_quality,
    }
    return cleaned, summary


def export_dataframe_csv(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_dataframe_excel(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to XLSX bytes using openpyxl."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
    buffer.seek(0)
    return buffer.getvalue()

