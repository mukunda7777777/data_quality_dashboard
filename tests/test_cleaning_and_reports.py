"""Integration tests for cleaning pipeline, report generation, and visualizations."""

from __future__ import annotations

from pathlib import Path

from modules.bias_detection import run_bias_screening
from modules.class_imbalance import analyze_class_imbalance
from modules.data_cleaning import (
    apply_cleaning_pipeline,
    export_dataframe_csv,
    export_dataframe_excel,
)
from modules.data_loader import load_dataset
from modules.duplicates import analyze_duplicates
from modules.missing_values import analyze_missing_values
from modules.outliers import analyze_outliers
from modules.quality_score import compute_quality_score
from modules.report_generator import generate_csv_report, generate_pdf_report
from utils.visualizations import (
    plot_bias_outcome_rates,
    plot_class_distribution_bar,
    plot_class_distribution_pie,
    plot_missing_bar,
    plot_missing_heatmap,
    plot_outlier_boxplot,
    plot_quality_gauge,
)

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"


def test_full_end_to_end_pipeline_and_reports():
    original_df, meta = load_dataset(SAMPLE_CSV)
    original_snapshot = original_df.copy(deep=True)

    missing = analyze_missing_values(original_df)
    duplicates = analyze_duplicates(original_df)
    outliers = analyze_outliers(original_df)
    quality = compute_quality_score(original_df)
    imbalance = analyze_class_imbalance(original_df, "loan_approved")
    bias = run_bias_screening(
        original_df, group_col="gender", target_col="loan_approved", favorable_outcome="Approved"
    )

    assert missing["total_missing_cells"] > 0
    assert duplicates["duplicate_count"] == 12
    assert not outliers["summary_df"].empty
    assert bias["outcome"]["demographic_parity_difference"] is not None

    # Clean without modifying original_df
    cleaned_df, summary = apply_cleaning_pipeline(
        original_df,
        {
            "trim_whitespace": True,
            "remove_duplicates": True,
            "drop_high_missing_cols": True,
            "missing_col_threshold": 35.0,
            "numeric_missing_strategy": "median",
            "categorical_missing_strategy": "mode",
            "outlier_action": "cap",
            "outlier_method": "iqr",
            "outlier_columns": ["annual_income", "age"],
        },
    )

    assert original_df.equals(original_snapshot)
    assert cleaned_df.isna().sum().sum() == 0
    assert cleaned_df.duplicated().sum() == 0
    assert summary["after_quality"]["overall_score"] >= summary["before_quality"]["overall_score"]

    # Export cleaned CSV & Excel
    assert len(export_dataframe_csv(cleaned_df)) > 100
    assert len(export_dataframe_excel(cleaned_df)) > 100

    # Reports
    bundle = {
        "metadata": meta,
        "quality": quality,
        "missing": missing,
        "duplicates": duplicates,
        "outliers": outliers,
        "imbalance": imbalance,
        "bias": bias,
    }
    csv_rep = generate_csv_report(bundle)
    pdf_rep = generate_pdf_report(bundle)
    assert b"DATA QUALITY & BIAS DETECTION" in csv_rep
    assert pdf_rep.startswith(b"%PDF")

    # Smoke test chart builders
    assert plot_quality_gauge(quality["overall_score"], quality["tier"]) is not None
    assert plot_missing_bar(missing["summary_df"]) is not None
    assert plot_missing_heatmap(missing["heatmap_matrix"]) is not None
    assert plot_outlier_boxplot(original_df, "annual_income") is not None
    assert plot_class_distribution_bar(imbalance["distribution_df"], "loan_approved") is not None
    assert plot_class_distribution_pie(imbalance["distribution_df"], "loan_approved") is not None
    assert plot_bias_outcome_rates(bias["outcome"]["group_rates_df"], "gender", "Approved") is not None


def test_edge_cases_all_rows_dropped_and_single_column_boxplot():
    import numpy as np
    import pandas as pd
    from utils.visualizations import plot_bias_numeric_boxplot

    df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    empty_cleaned, _ = apply_cleaning_pipeline(df, {"numeric_missing_strategy": "drop_rows"})
    assert len(empty_cleaned) == 0
    assert len(export_dataframe_csv(empty_cleaned)) > 0
    assert len(export_dataframe_excel(empty_cleaned)) > 0

    single_col_df = pd.DataFrame({"x": [42]})
    assert plot_bias_numeric_boxplot(single_col_df, "x", "x") is not None

