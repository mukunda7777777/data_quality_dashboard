"""Main Streamlit application for the Data Quality and Bias Detection Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from modules.bias_detection import (
    BIAS_DISCLAIMER,
    get_binary_target_candidates,
    run_bias_screening,
)
from modules.class_imbalance import analyze_class_imbalance, get_candidate_target_columns
from modules.data_cleaning import (
    apply_cleaning_pipeline,
    export_dataframe_csv,
    export_dataframe_excel,
)
from modules.data_loader import (
    get_column_types,
    get_dataset_metadata,
    load_dataset,
    safe_preview_dataframe,
)
from modules.duplicates import analyze_duplicates, remove_duplicates
from modules.missing_values import analyze_missing_values
from modules.outliers import analyze_outliers, compare_before_after_outliers
from modules.quality_score import QUALITY_DISCLAIMER, compute_quality_score
from modules.report_generator import generate_csv_report, generate_pdf_report
from utils.visualizations import (
    plot_bias_group_missingness,
    plot_bias_group_representation,
    plot_bias_numeric_boxplot,
    plot_bias_outcome_rates,
    plot_class_distribution_bar,
    plot_class_distribution_pie,
    plot_duplicate_summary,
    plot_missing_bar,
    plot_missing_heatmap,
    plot_outlier_before_after,
    plot_outlier_boxplot,
    plot_quality_breakdown_bar,
    plot_quality_gauge,
)

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_dataset.csv"

NAV_SECTIONS = [
    "Dashboard Overview",
    "Dataset Explorer",
    "Missing Values",
    "Duplicate Detection",
    "Outlier Analysis",
    "Class Imbalance",
    "Bias Detection",
    "Data Cleaning",
    "Reports",
]

st.set_page_config(
    page_title="Data Quality & Bias Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply modern dark-navy analytics styling with blue/cyan accents."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #111c33 0%, #0b1120 55%);
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background-color: #0e1628;
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }
        .dq-hero {
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(19, 28, 49, 0.95) 0%, rgba(14, 116, 144, 0.22) 100%);
            border: 1px solid rgba(0, 212, 255, 0.25);
            margin-bottom: 1.1rem;
        }
        .dq-hero h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.01em;
        }
        .dq-hero p {
            margin: 0.3rem 0 0 0;
            color: #94a3b8;
            font-size: 0.92rem;
        }
        .metric-card {
            background: rgba(19, 28, 49, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.28rem;
        }
        .metric-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #00d4ff;
            line-height: 1.15;
        }
        .metric-sub {
            font-size: 0.78rem;
            color: #cbd5e1;
            margin-top: 0.28rem;
        }
        .section-banner {
            border-left: 4px solid #00d4ff;
            padding-left: 0.85rem;
            margin: 0.35rem 0 1rem 0;
        }
        .section-banner h2 {
            margin: 0;
            font-size: 1.35rem;
            color: #f1f5f9;
        }
        .section-banner p {
            margin: 0.2rem 0 0 0;
            font-size: 0.88rem;
            color: #94a3b8;
        }
        .disclaimer-box {
            background: rgba(245, 158, 11, 0.1);
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #fde68a;
            margin: 0.6rem 0 1rem 0;
        }
        .info-box {
            background: rgba(0, 212, 255, 0.08);
            border: 1px solid rgba(0, 212, 255, 0.28);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.88rem;
            color: #bae6fd;
            margin: 0.5rem 0 1rem 0;
        }
        div.stDownloadButton > button, div.stButton > button[kind="primary"] {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled HTML KPI card."""
    sub_html = f'<div class="metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section_header(title: str, subtitle: str) -> None:
    """Render a consistent section header with left cyan accent bar."""
    st.markdown(
        f"""
        <div class="section-banner">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys cleanly."""
    defaults: dict[str, Any] = {
        "original_df": None,
        "dataset_meta": None,
        "dataset_source_id": None,
        "cleaned_df": None,
        "cleaning_summary": None,
        "target_col": None,
        "bias_group_col": None,
        "bias_target_col": None,
        "bias_favorable_val": None,
        "active_section": "Dashboard Overview",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _set_active_dataset(df: pd.DataFrame, meta: dict[str, Any], source_id: str) -> None:
    """Store newly loaded dataset without mutating prior references and reset derived cleaning state."""
    st.session_state["original_df"] = df.copy(deep=True)
    st.session_state["dataset_meta"] = meta
    st.session_state["dataset_source_id"] = source_id
    st.session_state["cleaned_df"] = None
    st.session_state["cleaning_summary"] = None
    st.session_state["target_col"] = None
    st.session_state["bias_group_col"] = None
    st.session_state["bias_target_col"] = None
    st.session_state["bias_favorable_val"] = None


@st.cache_data(show_spinner=False)
def _cached_core_analyses(
    df: pd.DataFrame,
    excessive_missing_thresh: float = 30.0,
    iqr_mult: float = 1.5,
    z_thresh: float = 3.0,
) -> dict[str, Any]:
    """Run and cache core dataset-wide diagnostics for snappy navigation."""
    missing = analyze_missing_values(df, excessive_threshold=excessive_missing_thresh)
    duplicates = analyze_duplicates(df)
    outliers = analyze_outliers(df, iqr_multiplier=iqr_mult, z_threshold=z_thresh)
    quality = compute_quality_score(df)
    return {
        "missing": missing,
        "duplicates": duplicates,
        "outliers": outliers,
        "quality": quality,
    }


def _render_sidebar() -> str:
    """Render sidebar navigation, file upload, sample loader, and target selection."""
    with st.sidebar:
        st.markdown("### 🛡️ Data Quality Studio")
        st.caption("Local Data Diagnostics & Bias Screening")

        section = st.radio(
            "Navigation",
            NAV_SECTIONS,
            key="active_section",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("#### Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose CSV, XLSX, or XLS",
            type=["csv", "xlsx", "xls"],
            help="All analysis runs locally in memory. Original uploaded data is preserved.",
        )

        if uploaded_file is not None:
            file_token = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state["dataset_source_id"] != file_token:
                try:
                    df, meta = load_dataset(uploaded_file)
                    _set_active_dataset(df, meta, file_token)
                    st.success(f"Loaded `{meta['name']}` ({meta['rows']:,} rows)")
                except ValueError as exc:
                    st.error(f"Upload failed: {exc}")

        if SAMPLE_DATA_PATH.exists():
            if st.button("Load Sample Dataset", use_container_width=True):
                try:
                    df, meta = load_dataset(SAMPLE_DATA_PATH)
                    _set_active_dataset(df, meta, f"sample:{SAMPLE_DATA_PATH.name}")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        df = st.session_state["original_df"]
        meta = st.session_state["dataset_meta"]
        if df is not None and meta is not None:
            st.divider()
            st.markdown("#### Active Dataset")
            st.markdown(f"**File:** `{meta['name']}`")
            st.caption(f"{meta['rows']:,} rows × {meta['columns']} cols · {meta['memory_formatted']}")

            # Target column selector (never auto-inferred blindly)
            col_options = ["None (No Target Selected)"] + list(df.columns)
            current_target = st.session_state.get("target_col")
            default_idx = col_options.index(current_target) if current_target in col_options else 0
            chosen = st.selectbox(
                "Classification Target (Optional)",
                options=col_options,
                index=default_idx,
                help="Explicitly select a categorical target column for class imbalance analysis.",
            )
            st.session_state["target_col"] = None if chosen == "None (No Target Selected)" else chosen

            if st.session_state["cleaned_df"] is not None:
                c_df = st.session_state["cleaned_df"]
                st.success(f"Cleaned copy ready ({len(c_df):,} rows)")

    return section


def _render_empty_landing() -> None:
    """Welcome view displayed before a dataset is loaded."""
    st.markdown(
        """
        <div class="dq-hero">
            <h1>Data Quality & Bias Detection Dashboard</h1>
            <p>Upload a CSV or Excel dataset from the sidebar—or load the bundled sample dataset—to inspect completeness, duplicates, outliers, class balance, preliminary bias indicators, and export clean reports.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        _metric_card("Quality Diagnostics", "4 Dimensions", "Completeness · Uniqueness · Validity · Consistency")
    with c2:
        _metric_card("Bias & Balance", "Interactive", "Class imbalance + preliminary group disparity screening")
    with c3:
        _metric_card("Safe Remediation", "Non-Destructive", "Original data preserved; export CSV, XLSX & PDF")

    st.info("Use the sidebar on the left to **upload your dataset** or click **Load Sample Dataset** to start immediately.")


def _render_dashboard_overview(df: pd.DataFrame, meta: dict[str, Any], core: dict[str, Any]) -> None:
    _section_header(
        "Dashboard Overview",
        "Executive snapshot of dataset health, structural integrity, and detected data quality issues.",
    )
    quality = core["quality"]
    missing = core["missing"]
    duplicates = core["duplicates"]
    outliers = core["outliers"]

    col_out_summary = outliers["summary_df"]
    total_iqr_outliers = int(col_out_summary["IQR Outliers"].sum()) if not col_out_summary.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Dataset Shape", f"{meta['rows']:,} × {meta['columns']}", f"Size: {meta['size_formatted']} | RAM: {meta['memory_formatted']}")
    with k2:
        _metric_card("Overall Quality", f"{quality['overall_score']:.1f} / 100", f"Tier: {quality['tier']} (Heuristic)")
    with k3:
        _metric_card("Missing Cells", f"{missing['total_missing_cells']:,}", f"{missing['overall_missing_pct']:.2f}% across {missing['columns_with_missing']} col(s)")
    with k4:
        _metric_card("Duplicate Rows", f"{duplicates['duplicate_count']:,}", f"{duplicates['duplicate_pct']:.2f}% exact duplicates | {total_iqr_outliers:,} IQR outlier pts")

    st.markdown(f'<div class="info-box">{QUALITY_DISCLAIMER}</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1, 1.3])
    with c_left:
        st.plotly_chart(plot_quality_gauge(quality["overall_score"], quality["tier"]), use_container_width=True)
    with c_right:
        st.plotly_chart(plot_quality_breakdown_bar(quality["summary_df"]), use_container_width=True)

    st.subheader("Transparent Score Breakdown")
    st.dataframe(quality["summary_df"], use_container_width=True, hide_index=True)

    col_i, col_r = st.columns(2)
    with col_i:
        st.subheader("Major Detected Issues")
        for issue in quality["major_issues"]:
            st.warning(issue)
    with col_r:
        st.subheader("Recommended Corrective Actions")
        for rec in quality["recommendations"]:
            st.success(rec)


def _render_dataset_explorer(df: pd.DataFrame, meta: dict[str, Any]) -> None:
    _section_header(
        "Dataset Explorer",
        "Inspect raw records, schema types, memory footprint, and summary statistics.",
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("File Name", meta["name"][:24], f"File size: {meta['size_formatted']}")
    with c2:
        _metric_card("Total Rows", f"{meta['rows']:,}", f"Columns: {meta['columns']}")
    with c3:
        _metric_card("Memory Usage", meta["memory_formatted"], f"Shape: {meta['shape']}")
    with c4:
        _metric_card("Feature Types", f"{meta['numeric_count']} Num / {meta['categorical_count']} Cat", "Auto-detected schema")

    preview_rows = st.slider("Preview Row Count", min_value=5, max_value=min(100, max(5, len(df))), value=min(15, len(df)))
    st.subheader(f"First {preview_rows} Rows")
    st.dataframe(safe_preview_dataframe(df, n=preview_rows), use_container_width=True)

    st.subheader("Column Schema & Data Types")
    st.dataframe(meta["schema_df"], use_container_width=True, hide_index=True)

    num_cols = meta["column_types"]["numeric"]
    if num_cols:
        st.subheader("Numerical Summary Statistics")
        st.dataframe(df[num_cols].describe().T.round(4), use_container_width=True)


def _render_missing_values(df: pd.DataFrame) -> None:
    _section_header(
        "Missing Value Detection",
        "Quantify missingness per column, flag sparse columns, and visualize missingness patterns.",
    )
    thresh = st.slider(
        "Excessive Missingness Threshold (%)",
        min_value=5.0,
        max_value=80.0,
        value=30.0,
        step=5.0,
        help="Columns at or above this percentage are flagged as excessively missing.",
    )
    res = analyze_missing_values(df, excessive_threshold=thresh)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Total Missing Cells", f"{res['total_missing_cells']:,}", f"Out of {res['total_cells']:,} cells")
    with k2:
        _metric_card("Overall Missing Rate", f"{res['overall_missing_pct']:.2f}%", f"{res['columns_with_missing']} / {res['total_cols']} columns affected")
    with k3:
        _metric_card("Complete Rows", f"{res['complete_rows']:,}", f"{res['rows_with_missing']:,} rows with >=1 missing")
    with k4:
        _metric_card("Excessive Columns", f"{len(res['excessive_columns'])}", f"Threshold >= {thresh:.0f}%")

    if res["excessive_columns"]:
        st.error(f"Columns exceeding {thresh:.0f}% missingness: **{', '.join(res['excessive_columns'])}**")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_missing_bar(res["summary_df"]), use_container_width=True)
    with c2:
        st.plotly_chart(plot_missing_heatmap(res["heatmap_matrix"]), use_container_width=True)

    st.subheader("Column-Level Missing Value Breakdown & Recommendations")
    st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

    st.subheader("Actionable Guidance")
    for rec in res["recommendations"]:
        st.info(rec)


def _render_duplicate_detection(df: pd.DataFrame) -> None:
    _section_header(
        "Duplicate Detection",
        "Identify exact duplicate records, export duplicates for audit, or create a deduplicated dataset copy.",
    )
    subset_cols = st.multiselect(
        "Optional: Check duplicates on specific columns (leave empty for full-row exact duplicates)",
        options=list(df.columns),
        default=[],
    )
    res = analyze_duplicates(df, subset=subset_cols or None)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Total Rows", f"{res['total_rows']:,}")
    with k2:
        _metric_card("Unique Rows", f"{res['unique_rows']:,}")
    with k3:
        _metric_card("Extra Duplicate Rows", f"{res['duplicate_count']:,}", f"{res['duplicate_pct']:.2f}% of dataset")
    with k4:
        _metric_card("All Involved Rows", f"{res['all_involved_count']:,}", "Includes first + repeated occurrences")

    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.plotly_chart(plot_duplicate_summary(res["unique_rows"], res["duplicate_count"]), use_container_width=True)
    with c2:
        st.subheader("Duplicate Records Preview")
        if res["duplicate_count"] == 0:
            st.success("No duplicate records detected for the selected scope.")
        else:
            st.dataframe(safe_preview_dataframe(res["all_occurrences_df"], n=100), use_container_width=True)

    if res["duplicate_count"] > 0:
        b1, b2 = st.columns(2)
        with b1:
            dup_csv = export_dataframe_csv(res["duplicate_rows_df"])
            st.download_button(
                "Download Duplicate Records (CSV)",
                data=dup_csv,
                file_name="duplicate_records.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with b2:
            if st.button("Create Cleaned Dataset Without Duplicates", type="primary", use_container_width=True):
                deduped = remove_duplicates(df, subset=subset_cols or None)
                st.session_state["cleaned_df"] = deduped
                st.session_state["cleaning_summary"] = {
                    "actions_log": [f"Created deduplicated dataset copy ({len(df) - len(deduped):,} rows removed). Original dataset preserved."],
                    "comparison_df": pd.DataFrame(
                        [{"Metric": "Rows", "Before": len(df), "After": len(deduped), "Delta": len(deduped) - len(df)}]
                    ),
                }
                st.success(f"Cleaned copy created with {len(deduped):,} unique rows (original dataset preserved). View or download in Data Cleaning.")


def _render_outlier_analysis(df: pd.DataFrame) -> None:
    _section_header(
        "Outlier Analysis",
        "Screen numerical features via IQR fences, Z-scores, box plots, and before/after distribution comparisons.",
    )
    st.markdown(
        '<div class="disclaimer-box">'
        "<b>Important Note:</b> Statistical outliers are NOT necessarily data errors. Extreme values can represent "
        "legitimate domain phenomena (e.g., high-income earners, rare medical readings, or VIP transactions). "
        "Review domain context before removing or capping outliers."
        "</div>",
        unsafe_allow_html=True,
    )

    col_types = get_column_types(df)
    num_cols = col_types["numeric"]
    if not num_cols:
        st.warning("No numerical columns were detected in this dataset.")
        return

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 1])
    with c_ctrl1:
        selected_cols = st.multiselect("Select Numerical Columns", options=num_cols, default=num_cols)
    with c_ctrl2:
        iqr_mult = st.number_input("IQR Multiplier", min_value=0.5, max_value=5.0, value=1.5, step=0.25)
    with c_ctrl3:
        z_thresh = st.number_input("Z-Score Threshold", min_value=1.5, max_value=6.0, value=3.0, step=0.5)

    if not selected_cols:
        st.info("Select at least one numerical column to run outlier analysis.")
        return

    res = analyze_outliers(df, columns=selected_cols, iqr_multiplier=iqr_mult, z_threshold=z_thresh)
    st.subheader("Outlier Summary Across Selected Columns")
    st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Column Deep-Dive & Before/After Comparison")
    c_col, c_method = st.columns([2, 1])
    with c_col:
        focus_col = st.selectbox("Inspect Column", options=selected_cols)
    with c_method:
        removal_method = st.selectbox("Comparison Method", options=["IQR", "Z-Score"])

    comp = compare_before_after_outliers(
        df,
        column=focus_col,
        method="zscore" if removal_method == "Z-Score" else "iqr",
        iqr_multiplier=iqr_mult,
        z_threshold=z_thresh,
    )

    col_detail = res["details"][focus_col]
    active_detail = col_detail["zscore"] if removal_method == "Z-Score" else col_detail["iqr"]
    if active_detail.get("note"):
        st.info(active_detail["note"])

    m1, m2, m3 = st.columns(3)
    with m1:
        _metric_card("IQR Outliers", f"{col_detail['iqr']['outlier_count']:,}", f"{col_detail['iqr']['outlier_pct']:.2f}% of valid values")
    with m2:
        _metric_card("Z-Score Outliers", f"{col_detail['zscore']['outlier_count']:,}", f"{col_detail['zscore']['outlier_pct']:.2f}% of valid values")
    with m3:
        _metric_card("Bounds (IQR)", f"[{col_detail['iqr']['lower_bound']}, {col_detail['iqr']['upper_bound']}]", f"Q1={col_detail['iqr']['q1']}, Q3={col_detail['iqr']['q3']}")

    g1, g2 = st.columns([1, 1.35])
    with g1:
        st.plotly_chart(plot_outlier_boxplot(df, focus_col), use_container_width=True)
    with g2:
        st.plotly_chart(
            plot_outlier_before_after(comp["before_series"], comp["after_series"], focus_col),
            use_container_width=True,
        )

    st.subheader(f"Summary Statistics Before vs. After Optional {removal_method} Removal")
    st.dataframe(comp["comparison_df"], use_container_width=True, hide_index=True)


def _render_class_imbalance(df: pd.DataFrame) -> None:
    _section_header(
        "Class Imbalance Analysis",
        "Evaluate target class proportions, imbalance ratios, and recommended resampling or weighting strategies.",
    )
    candidates = get_candidate_target_columns(df)
    all_cols = list(df.columns)
    current_target = st.session_state.get("target_col")
    target_choices = ["-- Select a Categorical Target --"] + all_cols

    c1, c2 = st.columns([2, 1])
    with c1:
        default_idx = target_choices.index(current_target) if current_target in target_choices else 0
        chosen_target = st.selectbox(
            "Select Categorical Target Column",
            options=target_choices,
            index=default_idx,
            help="We never assume every categorical column is a classification target—select your target explicitly.",
        )
    with c2:
        severe_ratio = st.number_input("Severe Imbalance Ratio (>)", min_value=2.0, max_value=20.0, value=3.0, step=0.5)

    if candidates:
        st.caption(f"Suggested low-cardinality candidate columns: {', '.join(f'`{c}`' for c in candidates)}")

    if chosen_target == "-- Select a Categorical Target --":
        st.session_state["target_col"] = None
        st.info("Please explicitly select a categorical target column above to analyze class frequencies and imbalance.")
        return

    selected_target = chosen_target
    res = analyze_class_imbalance(df, selected_target, severe_ratio=severe_ratio)
    st.session_state["target_col"] = selected_target

    if res["high_cardinality_warning"]:
        st.warning(
            f"Column `{selected_target}` has {res['num_classes']} unique values. "
            "Verify that it is a categorical classification target and not an ID or continuous feature."
        )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Distinct Classes", f"{res['num_classes']}", f"Valid rows: {res['total_valid']:,}")
    with k2:
        _metric_card("Majority Class", str(res["majority_class"]), f"{res['majority_count']:,} records")
    with k3:
        _metric_card("Minority Class", str(res["minority_class"]), f"{res['minority_count']:,} records")
    with k4:
        ratio_txt = f"{res['imbalance_ratio']:.2f} : 1" if res["imbalance_ratio"] is not None else "N/A"
        _metric_card("Imbalance Ratio", ratio_txt, f"Status: {res['severity']}")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(plot_class_distribution_bar(res["distribution_df"], selected_target), use_container_width=True)
    with g2:
        st.plotly_chart(plot_class_distribution_pie(res["distribution_df"], selected_target), use_container_width=True)

    st.subheader("Class Distribution Table")
    st.dataframe(res["distribution_df"], use_container_width=True, hide_index=True)

    st.subheader("Mitigation Recommendations")
    for rec in res["recommendations"]:
        st.info(rec)


def _render_bias_detection(df: pd.DataFrame) -> None:
    _section_header(
        "Preliminary Data Bias Screening",
        "Screen for group representation skew, differential missingness, numerical feature disparities, and outcome rate differences.",
    )
    st.markdown(f'<div class="disclaimer-box">{BIAS_DISCLAIMER}</div>', unsafe_allow_html=True)

    col_types = get_column_types(df)
    cat_cols = col_types["categorical"]
    all_cols = list(df.columns)
    group_options = ["-- Select a Group Attribute --"] + (cat_cols if cat_cols else all_cols)

    if len(group_options) <= 1:
        st.warning("No columns available for group screening.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        prev_grp = st.session_state.get("bias_group_col")
        grp_idx = group_options.index(prev_grp) if prev_grp in group_options else 0
        chosen_group = st.selectbox(
            "Sensitive / Group Attribute",
            options=group_options,
            index=grp_idx,
            help="Explicitly choose the demographic or grouping attribute to screen (never auto-inferred).",
        )
        group_col = None if chosen_group == "-- Select a Group Attribute --" else chosen_group
        st.session_state["bias_group_col"] = group_col

    if group_col is None:
        with c2:
            st.selectbox("Binary Target Column (for Outcome Parity)", options=["Select group attribute first"], disabled=True)
        with c3:
            st.selectbox("Favorable Outcome Value", options=["Select target first"], disabled=True)
        def _safe_nunique(col_name: str) -> int:
            s = df[col_name].dropna()
            try:
                return int(s.nunique())
            except TypeError:
                return int(s.astype(str).nunique())

        low_card_cats = [c for c in (cat_cols if cat_cols else all_cols) if 2 <= _safe_nunique(c) <= 20]
        if low_card_cats:
            st.caption(f"Available low-cardinality columns: {', '.join(f'`{c}`' for c in low_card_cats)}")
        st.info("Select a **Sensitive / Group Attribute** above to run preliminary bias screening. Sensitive attributes are never inferred automatically.")
        return

    try:
        grp_nunique = int(df[group_col].dropna().nunique())
    except TypeError:
        grp_nunique = int(df[group_col].dropna().astype(str).nunique())
    if grp_nunique > 30:
        st.warning(
            f"Selected group column `{group_col}` has {grp_nunique} unique values—it may be an identifier rather than a grouping attribute."
        )

    binary_candidates = [c for c in get_binary_target_candidates(df) if c != group_col]
    target_options = ["None (Representation & Features Only)"] + [c for c in all_cols if c != group_col]
    with c2:
        prev_tgt = st.session_state.get("bias_target_col")
        if prev_tgt in target_options:
            tgt_idx = target_options.index(prev_tgt)
        else:
            tgt_idx = 0
        chosen_target = st.selectbox(
            "Binary Target Column (for Outcome Parity)",
            options=target_options,
            index=tgt_idx,
        )
        target_col = None if chosen_target.startswith("None") else chosen_target
        st.session_state["bias_target_col"] = target_col
        if binary_candidates and target_col is None:
            st.caption(f"Binary target candidates: {', '.join(f'`{c}`' for c in binary_candidates)}")

    favorable_val = None
    with c3:
        if target_col:
            unique_outcomes = [str(v) for v in df[target_col].dropna().unique().tolist()]
            if unique_outcomes:
                prev_fav = st.session_state.get("bias_favorable_val")
                fav_idx = unique_outcomes.index(prev_fav) if prev_fav in unique_outcomes else 0
                favorable_val = st.selectbox("Favorable Outcome Value", options=unique_outcomes, index=fav_idx)
                st.session_state["bias_favorable_val"] = favorable_val
                if len(unique_outcomes) != 2:
                    st.caption("Note: Selected target has != 2 classes; favorable outcome vs. rest is computed.")
        else:
            st.caption("Select a target column to compute Demographic Parity Difference.")

    screening = run_bias_screening(
        df,
        group_col=group_col,
        target_col=target_col,
        favorable_outcome=favorable_val,
    )

    rep = screening["representation"]
    miss = screening["missingness"]
    num = screening["numeric"]
    out = screening["outcome"]

    # Top KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _metric_card("Distinct Groups", f"{rep['num_groups']}", f"Missing group values: {rep['missing_group_count']:,}")
    with k2:
        rep_txt = f"{rep['representation_ratio']:.3f}" if rep["representation_ratio"] is not None else "N/A"
        _metric_card("Min/Max Group Ratio", rep_txt, "Skew flagged" if rep["is_skewed"] else "Balanced sample sizes")
    with k3:
        _metric_card("Missingness Gap", f"{miss['max_gap_pct']:.2f} pp", "Max vs min group missing rate")
    with k4:
        if out and out["demographic_parity_difference"] is not None:
            dpd = out["demographic_parity_difference"]
            dir_r = out["disparate_impact_ratio"]
            dir_str = f"{dir_r:.3f}" if dir_r is not None else "N/A"
            _metric_card("Demographic Parity Diff", f"{dpd:.3f}", f"Disparate Impact Ratio: {dir_str}")
        else:
            _metric_card("Demographic Parity Diff", "N/A", "Select binary target & favorable outcome")

    tab_rep, tab_out, tab_num, tab_miss = st.tabs(
        ["1. Group Representation", "2. Outcome Disparities", "3. Numerical Differences", "4. Group Missingness"]
    )

    with tab_rep:
        c_l, c_r = st.columns([1.2, 1])
        with c_l:
            st.plotly_chart(plot_bias_group_representation(rep["table"], group_col), use_container_width=True)
        with c_r:
            st.dataframe(rep["table"], use_container_width=True, hide_index=True)

    with tab_out:
        if not out:
            st.info("Select a target column and favorable outcome above to screen outcome disparities.")
        else:
            for flag in out["flags"]:
                st.info(flag)
            c_l, c_r = st.columns([1.2, 1])
            with c_l:
                st.plotly_chart(
                    plot_bias_outcome_rates(out["group_rates_df"], group_col, out["favorable_outcome"]),
                    use_container_width=True,
                )
            with c_r:
                st.subheader("Favorable Outcome Rates")
                st.dataframe(out["group_rates_df"], use_container_width=True, hide_index=True)
                st.subheader("Full Outcome Proportions (%)")
                st.dataframe(out["proportion_crosstab_df"], use_container_width=True)

    with tab_num:
        if not num["analyzed_columns"]:
            st.info("No numerical columns available to compare across groups.")
        else:
            st.subheader("Kruskal-Wallis Distribution Difference Screening")
            st.dataframe(num["test_summary_df"], use_container_width=True, hide_index=True)
            chosen_num = st.selectbox("Visualize Feature Distribution Across Groups", options=num["analyzed_columns"])
            c_l, c_r = st.columns([1.2, 1])
            with c_l:
                st.plotly_chart(plot_bias_numeric_boxplot(df, group_col, chosen_num), use_container_width=True)
            with c_r:
                feat_stats = num["group_stats_df"]
                st.dataframe(feat_stats[feat_stats["Feature"] == chosen_num], use_container_width=True, hide_index=True)

    with tab_miss:
        c_l, c_r = st.columns([1.1, 1])
        with c_l:
            st.plotly_chart(plot_bias_group_missingness(miss["overall_by_group"], group_col), use_container_width=True)
        with c_r:
            st.subheader("Group-Wise Overall Missingness")
            st.dataframe(miss["overall_by_group"], use_container_width=True, hide_index=True)
        if not miss["per_column_matrix"].empty:
            st.subheader("Per-Column Missingness Rate (%) by Group")
            st.dataframe(miss["per_column_matrix"], use_container_width=True)


def _render_data_cleaning(df: pd.DataFrame) -> None:
    _section_header(
        "Data Cleaning Studio",
        "Apply independent, non-destructive cleaning operations and compare before-and-after metrics.",
    )
    st.markdown(
        '<div class="info-box">Your original uploaded dataset is strictly preserved in memory. '
        "Cleaning operations produce a separate downloadable copy.</div>",
        unsafe_allow_html=True,
    )

    col_types = get_column_types(df)
    num_cols = col_types["numeric"]

    with st.form("cleaning_pipeline_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### Structure & Duplicates")
            opt_trim = st.checkbox("Trim whitespace & normalize blank strings", value=True)
            opt_dedup = st.checkbox("Remove exact duplicate rows", value=True)
            opt_drop_sparse = st.checkbox("Drop columns with excessive missingness", value=False)
            sparse_thresh = st.slider("Drop Column Threshold (%)", 20.0, 90.0, 50.0, 5.0)

        with c2:
            st.markdown("##### Missing Value Imputation")
            num_strat = st.selectbox(
                "Numeric Missing Strategy",
                options=["none", "median", "mean", "zero", "drop_rows"],
                index=1,
            )
            cat_strat = st.selectbox(
                "Categorical Missing Strategy",
                options=["none", "mode", "constant", "drop_rows"],
                index=1,
            )
            cat_const = st.text_input("Constant Fill Value (if 'constant')", value="Unknown")

        with c3:
            st.markdown("##### Outlier Handling")
            out_action = st.selectbox(
                "Outlier Action",
                options=["none", "cap", "remove"],
                format_func=lambda x: {"none": "No Outlier Modification", "cap": "Cap (Winsorize) to Bounds", "remove": "Remove Outlier Rows"}[x],
            )
            out_method = st.selectbox("Outlier Detection Method", options=["iqr", "zscore"], format_func=str.upper)
            out_cols = st.multiselect("Columns for Outlier Cleaning", options=num_cols, default=num_cols[:2] if num_cols else [])

        submitted = st.form_submit_button("Run Cleaning Pipeline", type="primary", use_container_width=True)

    if submitted:
        config = {
            "trim_whitespace": opt_trim,
            "remove_duplicates": opt_dedup,
            "drop_high_missing_cols": opt_drop_sparse,
            "missing_col_threshold": sparse_thresh,
            "numeric_missing_strategy": num_strat,
            "categorical_missing_strategy": cat_strat,
            "categorical_fill_value": cat_const,
            "outlier_action": out_action,
            "outlier_method": out_method,
            "outlier_columns": out_cols,
        }
        cleaned_df, summary = apply_cleaning_pipeline(df, config)
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["cleaning_summary"] = summary

    cleaned_df = st.session_state.get("cleaned_df")
    summary = st.session_state.get("cleaning_summary")

    if cleaned_df is not None and summary is not None:
        st.subheader("Before vs. After Cleaning Comparison")
        st.dataframe(summary["comparison_df"], use_container_width=True, hide_index=True)

        st.subheader("Applied Cleaning Actions")
        for action in summary["actions_log"]:
            st.success(action)

        st.subheader("Cleaned Dataset Preview")
        st.dataframe(safe_preview_dataframe(cleaned_df, n=15), use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Cleaned Dataset (CSV)",
                data=export_dataframe_csv(cleaned_df),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download Cleaned Dataset (Excel XLSX)",
                data=export_dataframe_excel(cleaned_df),
                file_name="cleaned_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    else:
        st.info("Configure your cleaning rules above and click **Run Cleaning Pipeline** to generate a cleaned dataset.")


def _render_reports(df: pd.DataFrame, meta: dict[str, Any], core: dict[str, Any]) -> None:
    _section_header(
        "Reports & Exports",
        "Download comprehensive CSV and PDF analytical summaries, as well as the cleaned dataset.",
    )
    target_col = st.session_state.get("target_col")
    imbalance_res = analyze_class_imbalance(df, target_col) if target_col and target_col in df.columns else None

    bias_group = st.session_state.get("bias_group_col")
    bias_target = st.session_state.get("bias_target_col")
    bias_fav = st.session_state.get("bias_favorable_val")
    bias_res = (
        run_bias_screening(df, group_col=bias_group, target_col=bias_target, favorable_outcome=bias_fav)
        if bias_group and bias_group in df.columns
        else None
    )

    bundle = {
        "metadata": meta,
        "quality": core["quality"],
        "missing": core["missing"],
        "duplicates": core["duplicates"],
        "outliers": core["outliers"],
        "imbalance": imbalance_res,
        "bias": bias_res,
    }

    c1, c2, c3 = st.columns(3)
    with c1:
        _metric_card("Quality Score", f"{core['quality']['overall_score']:.1f} / 100", core["quality"]["tier"])
    with c2:
        _metric_card(
            "Imbalance Report",
            imbalance_res["severity"] if imbalance_res else "Not Selected",
            f"Target: {target_col}" if target_col else "Select target in Class Imbalance",
        )
    with c3:
        _metric_card(
            "Bias Screening",
            f"Group: {bias_group}" if bias_group else "Not Selected",
            "Included in report" if bias_res else "Configure in Bias Detection",
        )

    st.subheader("Download Analytical Reports")
    r1, r2 = st.columns(2)
    with r1:
        csv_bytes = generate_csv_report(bundle)
        st.download_button(
            "Download Full Analysis Report (CSV)",
            data=csv_bytes,
            file_name="data_quality_analysis_report.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    with r2:
        pdf_bytes = generate_pdf_report(bundle)
        st.download_button(
            "Download Executive Summary Report (PDF)",
            data=pdf_bytes,
            file_name="data_quality_summary_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

    cleaned_df = st.session_state.get("cleaned_df")
    st.divider()
    st.subheader("Download Cleaned Dataset")
    if cleaned_df is not None:
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Cleaned Dataset (CSV)",
                data=export_dataframe_csv(cleaned_df),
                file_name="cleaned_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download Cleaned Dataset (XLSX)",
                data=export_dataframe_excel(cleaned_df),
                file_name="cleaned_dataset.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    else:
        st.info("No cleaned dataset has been generated yet. Run a cleaning pipeline in **Data Cleaning** or deduplicate in **Duplicate Detection** to enable cleaned data downloads.")


def main() -> None:
    _inject_custom_css()
    _init_session_state()

    section = _render_sidebar()

    df = st.session_state.get("original_df")
    meta = st.session_state.get("dataset_meta")

    if df is None or meta is None:
        _render_empty_landing()
        return

    # Refresh metadata dynamically if needed while preserving original df
    if meta is None:
        meta = get_dataset_metadata(df)

    core = _cached_core_analyses(df)

    if section == "Dashboard Overview":
        _render_dashboard_overview(df, meta, core)
    elif section == "Dataset Explorer":
        _render_dataset_explorer(df, meta)
    elif section == "Missing Values":
        _render_missing_values(df)
    elif section == "Duplicate Detection":
        _render_duplicate_detection(df)
    elif section == "Outlier Analysis":
        _render_outlier_analysis(df)
    elif section == "Class Imbalance":
        _render_class_imbalance(df)
    elif section == "Bias Detection":
        _render_bias_detection(df)
    elif section == "Data Cleaning":
        _render_data_cleaning(df)
    elif section == "Reports":
        _render_reports(df, meta, core)


if __name__ == "__main__":
    main()

