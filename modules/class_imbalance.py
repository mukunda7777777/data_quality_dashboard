"""Class imbalance detection and mitigation recommendations for classification targets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight


def get_candidate_target_columns(df: pd.DataFrame, max_unique: int = 30) -> list[str]:
    """
    Identify plausible categorical or low-cardinality discrete target columns
    without assuming every categorical column is automatically a target.
    """
    candidates: list[str] = []
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        try:
            nunique = int(non_null.nunique())
        except TypeError:
            nunique = int(non_null.astype(str).nunique())

        is_cat_or_bool = (
            pd.api.types.is_bool_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or df[col].dtype == object
            or pd.api.types.is_string_dtype(df[col])
        )
        if is_cat_or_bool and 2 <= nunique <= max_unique:
            candidates.append(col)
        elif pd.api.types.is_integer_dtype(df[col]) and 2 <= nunique <= 15:
            candidates.append(col)
    return candidates


def analyze_class_imbalance(
    df: pd.DataFrame,
    target_col: str,
    mild_ratio: float = 1.5,
    severe_ratio: float = 3.0,
) -> dict[str, Any]:
    """
    Analyze class distribution and imbalance ratio for a user-selected target column.

    Args:
        df: Input pandas DataFrame.
        target_col: Target column name selected explicitly by the user.
        mild_ratio: Ratio above which mild imbalance is flagged.
        severe_ratio: Ratio above which severe imbalance is flagged.

    Returns:
        Dictionary containing class counts DataFrame, imbalance ratio, severity,
        warnings (e.g. high-cardinality column), and mitigation recommendations.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in dataset.")

    raw_series = df[target_col]
    missing_target_count = int(raw_series.isna().sum())
    valid_series = raw_series.dropna()

    if valid_series.empty:
        return {
            "target_col": target_col,
            "total_valid": 0,
            "missing_target_count": missing_target_count,
            "num_classes": 0,
            "majority_class": None,
            "minority_class": None,
            "majority_count": 0,
            "minority_count": 0,
            "imbalance_ratio": None,
            "severity": "No Valid Data",
            "is_imbalanced": False,
            "high_cardinality_warning": False,
            "distribution_df": pd.DataFrame(
                columns=["Class", "Count", "Percentage (%)", "Suggested Class Weight"]
            ),
            "recommendations": ["Selected target column has no non-null values to analyze."],
        }

    # Convert to string labels for consistent display & grouping across mixed/numeric types
    str_series = valid_series.astype(str)
    counts = str_series.value_counts()
    total_valid = int(len(str_series))
    num_classes = int(len(counts))

    # Compute balanced class weights via Scikit-learn for ML mitigation guidance
    classes_arr = np.array(counts.index.tolist())
    weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=classes_arr,
        y=str_series.to_numpy(),
    )
    weight_map = {str(cls): round(float(w), 3) for cls, w in zip(classes_arr, weights_arr)}

    distribution_df = pd.DataFrame(
        {
            "Class": counts.index.tolist(),
            "Count": counts.values.astype(int),
            "Percentage (%)": [round((c / total_valid) * 100.0, 2) for c in counts.values],
            "Suggested Class Weight": [weight_map[str(c)] for c in counts.index.tolist()],
        }
    )

    majority_class = str(counts.index[0])
    majority_count = int(counts.iloc[0])
    minority_class = str(counts.index[-1])
    minority_count = int(counts.iloc[-1])

    high_cardinality_warning = num_classes > 25

    if num_classes < 2:
        imbalance_ratio = None
        severity = "Single Class (Cannot Classify)"
        is_imbalanced = True
        recommendations = [
            f"Column '{target_col}' has only 1 unique value ('{majority_class}'). "
            "Classification modeling requires at least 2 distinct target classes."
        ]
    else:
        # Guard against division by zero
        imbalance_ratio = round(majority_count / minority_count, 2) if minority_count > 0 else float("inf")

        if imbalance_ratio >= severe_ratio:
            severity = "Severe Imbalance"
            is_imbalanced = True
        elif imbalance_ratio >= mild_ratio:
            severity = "Moderate Imbalance"
            is_imbalanced = True
        elif imbalance_ratio >= 1.25:
            severity = "Mild Imbalance"
            is_imbalanced = False
        else:
            severity = "Balanced"
            is_imbalanced = False

        recommendations = _build_imbalance_recommendations(
            severity=severity,
            imbalance_ratio=imbalance_ratio,
            majority_class=majority_class,
            minority_class=minority_class,
            high_cardinality_warning=high_cardinality_warning,
            missing_target_count=missing_target_count,
        )

    return {
        "target_col": target_col,
        "total_valid": total_valid,
        "missing_target_count": missing_target_count,
        "num_classes": num_classes,
        "majority_class": majority_class,
        "minority_class": minority_class,
        "majority_count": majority_count,
        "minority_count": minority_count,
        "imbalance_ratio": imbalance_ratio,
        "severity": severity,
        "is_imbalanced": is_imbalanced,
        "high_cardinality_warning": high_cardinality_warning,
        "distribution_df": distribution_df,
        "recommendations": recommendations,
    }


def _build_imbalance_recommendations(
    severity: str,
    imbalance_ratio: float,
    majority_class: str,
    minority_class: str,
    high_cardinality_warning: bool,
    missing_target_count: int,
) -> list[str]:
    """Generate practical modeling and sampling recommendations for class imbalance."""
    recs: list[str] = []
    if missing_target_count > 0:
        recs.append(
            f"{missing_target_count:,} rows have missing target labels; drop or separately isolate unlabeled records before supervised training."
        )
    if high_cardinality_warning:
        recs.append(
            "High cardinality (>25 classes) detected: verify that this column is genuinely a categorical classification target rather than an ID or continuous numeric variable."
        )

    if severity == "Balanced":
        recs.append(
            f"Class distribution is well balanced (ratio {imbalance_ratio:.2f}:1). Standard stratified train/test splitting is appropriate."
        )
    elif severity == "Mild Imbalance":
        recs.append(
            f"Mild class skew detected (ratio {imbalance_ratio:.2f}:1 between '{majority_class}' and '{minority_class}'). "
            "Use stratified cross-validation and monitor F1-score / ROC-AUC alongside accuracy."
        )
    else:
        recs.append(
            f"{severity} detected (ratio {imbalance_ratio:.2f}:1 between '{majority_class}' and '{minority_class}'). "
            "Plain accuracy can be misleading."
        )
        recs.append(
            "Class Weighting: Apply `class_weight='balanced'` in Scikit-learn models (e.g., LogisticRegression, RandomForest) to penalize minority misclassifications."
        )
        recs.append(
            "Oversampling: Consider SMOTE or random oversampling on the training fold ONLY (never before train-test split to avoid data leakage)."
        )
        recs.append(
            "Undersampling & Metrics: Consider controlled majority undersampling for large datasets and evaluate with Precision-Recall AUC, Macro-F1, or Balanced Accuracy."
        )
    return recs

