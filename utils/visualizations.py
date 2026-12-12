"""Reusable Plotly visualization builders styled for the dark-navy analytics theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ACCENT_CYAN = "#00D4FF"
ACCENT_BLUE = "#3B82F6"
ACCENT_GREEN = "#10B981"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_PURPLE = "#8B5CF6"
PALETTE = [ACCENT_CYAN, ACCENT_BLUE, ACCENT_GREEN, ACCENT_AMBER, ACCENT_PURPLE, ACCENT_RED]

TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
CARD_BG = "rgba(19, 28, 49, 0.55)"


def _apply_dark_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent dark-navy styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR, family="sans-serif"), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, family="sans-serif", size=12),
        height=height,
        margin=dict(l=45, r=25, t=50 if title else 25, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_COLOR)),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    return fig


def plot_quality_gauge(score: float, tier: str) -> go.Figure:
    """Render an overall data quality gauge indicator (0-100)."""
    bar_color = (
        ACCENT_GREEN if score >= 85 else ACCENT_CYAN if score >= 70 else ACCENT_AMBER if score >= 50 else ACCENT_RED
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 28, "color": TEXT_COLOR}},
            title={"text": f"Overall Quality ({tier})", "font": {"size": 14, "color": MUTED_TEXT}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": MUTED_TEXT},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(15, 23, 42, 0.8)",
                "borderwidth": 1,
                "bordercolor": "#1E293B",
                "steps": [
                    {"range": [0, 55], "color": "rgba(239, 68, 68, 0.16)"},
                    {"range": [55, 75], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [75, 90], "color": "rgba(0, 212, 255, 0.14)"},
                    {"range": [90, 100], "color": "rgba(16, 185, 129, 0.18)"},
                ],
            },
        )
    )
    fig = _apply_dark_theme(fig, height=280)
    fig.update_layout(margin=dict(l=42, r=45, t=55, b=20))
    return fig


def plot_quality_breakdown_bar(summary_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of the 4 data quality dimensions."""
    if summary_df.empty:
        return _apply_dark_theme(go.Figure(), "Quality Dimension Breakdown")

    ordered = summary_df.iloc[::-1]
    colors = [
        ACCENT_GREEN if s >= 85 else ACCENT_CYAN if s >= 70 else ACCENT_AMBER if s >= 50 else ACCENT_RED
        for s in ordered["Score"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ordered["Score"],
            y=ordered["Dimension"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{s:.1f}%" for s in ordered["Score"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Score: %{x:.2f}/100<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 112], title="Score (0-100)")
    return _apply_dark_theme(fig, "Quality Dimensions Breakdown", height=280)


def plot_missing_bar(summary_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing missing percentage per column."""
    if summary_df.empty:
        return _apply_dark_theme(go.Figure(), "Missing Values by Column")

    # Show columns with missing first, or top 20 columns if many
    display_df = summary_df.head(25)
    colors = [
        ACCENT_RED if sev == "Excessive" else ACCENT_AMBER if sev == "Moderate" else ACCENT_CYAN if sev == "Low" else ACCENT_GREEN
        for sev in display_df["Severity"]
    ]
    fig = go.Figure(
        go.Bar(
            x=display_df["Column"],
            y=display_df["Missing (%)"],
            marker=dict(color=colors),
            text=[f"{p:.1f}%" for p in display_df["Missing (%)"]],
            textposition="outside",
            customdata=display_df["Missing Count"],
            hovertemplate="<b>%{x}</b><br>Missing: %{y:.2f}% (%{customdata:,} rows)<extra></extra>",
        )
    )
    max_y = max(15.0, float(display_df["Missing (%)"].max()) * 1.18) if not display_df.empty else 100.0
    fig.update_yaxes(range=[0, min(108.0, max_y)], title="Missing (%)")
    fig.update_xaxes(tickangle=-30)
    return _apply_dark_theme(fig, "Missing Value Percentage by Column", height=380)


def plot_missing_heatmap(heatmap_matrix: pd.DataFrame) -> go.Figure:
    """Heatmap visualizing missingness patterns across sampled rows and columns."""
    if heatmap_matrix.empty:
        return _apply_dark_theme(go.Figure(), "Missingness Pattern Heatmap")

    z = heatmap_matrix.to_numpy()
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(heatmap_matrix.columns),
            y=[f"Row {i}" for i in heatmap_matrix.index],
            colorscale=[[0.0, "#131C31"], [1.0, ACCENT_AMBER]],
            zmin=0,
            zmax=1,
            showscale=False,
            hovertemplate="Column: %{x}<br>%{y}<br>Missing: %{z}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(showticklabels=len(heatmap_matrix) <= 25)
    return _apply_dark_theme(fig, "Missing Value Pattern Heatmap (Amber = Missing)", height=380)


def plot_duplicate_summary(unique_rows: int, duplicate_rows: int) -> go.Figure:
    """Donut chart comparing unique vs duplicate rows."""
    fig = go.Figure(
        go.Pie(
            labels=["Unique Records", "Duplicate Records"],
            values=[unique_rows, duplicate_rows],
            hole=0.58,
            marker=dict(colors=[ACCENT_CYAN, ACCENT_RED]),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Rows: %{value:,} (%{percent})<extra></extra>",
        )
    )
    return _apply_dark_theme(fig, "Record Uniqueness Distribution", height=340)


def plot_outlier_boxplot(df: pd.DataFrame, column: str) -> go.Figure:
    """Box plot with overlaid points for small datasets to inspect outliers."""
    series = pd.to_numeric(df[column], errors="coerce").replace([float("inf"), float("-inf")], pd.NA).dropna()
    if series.empty:
        return _apply_dark_theme(go.Figure(), f"Box Plot: {column}")

    points_mode = "all" if len(series) <= 200 else "outliers"
    fig = go.Figure(
        go.Box(
            y=series,
            name=column,
            boxpoints=points_mode,
            jitter=0.35,
            marker=dict(color=ACCENT_CYAN, outliercolor=ACCENT_RED, size=5),
            line=dict(color=ACCENT_BLUE),
            fillcolor="rgba(0, 212, 255, 0.18)",
        )
    )
    fig.update_yaxes(title=column)
    return _apply_dark_theme(fig, f"Box Plot & Outlier Spread: {column}", height=380)


def plot_outlier_before_after(before_series: pd.Series, after_series: pd.Series, column: str) -> go.Figure:
    """Side-by-side distribution comparison before and after optional outlier removal."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Before Outlier Removal", "After Outlier Removal"))

    if not before_series.empty:
        fig.add_trace(
            go.Histogram(x=before_series, name="Before", marker_color=ACCENT_AMBER, opacity=0.85, nbinsx=25),
            row=1,
            col=1,
        )
    if not after_series.empty:
        fig.add_trace(
            go.Histogram(x=after_series, name="After", marker_color=ACCENT_CYAN, opacity=0.85, nbinsx=25),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text=column, row=1, col=1)
    fig.update_xaxes(title_text=column, row=1, col=2)
    fig.update_yaxes(title_text="Frequency", row=1, col=1)
    return _apply_dark_theme(fig, f"Distribution Comparison: {column}", height=360)


def plot_class_distribution_bar(distribution_df: pd.DataFrame, target_col: str) -> go.Figure:
    """Bar chart of class counts and percentages."""
    if distribution_df.empty:
        return _apply_dark_theme(go.Figure(), f"Class Distribution: {target_col}")

    fig = go.Figure(
        go.Bar(
            x=distribution_df["Class"],
            y=distribution_df["Count"],
            marker=dict(color=PALETTE[: len(distribution_df)] if len(distribution_df) <= len(PALETTE) else ACCENT_CYAN),
            text=[f"{c:,} ({p:.1f}%)" for c, p in zip(distribution_df["Count"], distribution_df["Percentage (%)"])],
            textposition="outside",
        )
    )
    max_c = float(distribution_df["Count"].max()) * 1.18 if not distribution_df.empty else 10.0
    fig.update_yaxes(range=[0, max(1.0, max_c)], title="Record Count")
    fig.update_xaxes(title=target_col)
    return _apply_dark_theme(fig, f"Class Frequencies: {target_col}", height=360)


def plot_class_distribution_pie(distribution_df: pd.DataFrame, target_col: str) -> go.Figure:
    """Pie/donut chart of class proportions."""
    if distribution_df.empty:
        return _apply_dark_theme(go.Figure(), f"Class Share: {target_col}")

    fig = go.Figure(
        go.Pie(
            labels=distribution_df["Class"],
            values=distribution_df["Count"],
            hole=0.45,
            marker=dict(colors=PALETTE),
            textinfo="label+percent",
        )
    )
    return _apply_dark_theme(fig, f"Class Proportion Share: {target_col}", height=360)


def plot_bias_group_representation(rep_table: pd.DataFrame, group_col: str) -> go.Figure:
    """Bar chart showing sample representation across sensitive/group categories."""
    if rep_table.empty:
        return _apply_dark_theme(go.Figure(), f"Group Representation: {group_col}")

    fig = go.Figure(
        go.Bar(
            x=rep_table["Group"],
            y=rep_table["Share (%)"],
            marker=dict(color=ACCENT_BLUE),
            text=[f"{s:.1f}% (n={c:,})" for s, c in zip(rep_table["Share (%)"], rep_table["Count"])],
            textposition="outside",
        )
    )
    max_s = float(rep_table["Share (%)"].max()) * 1.18 if not rep_table.empty else 100.0
    fig.update_yaxes(range=[0, min(108.0, max(10.0, max_s))], title="Dataset Share (%)")
    fig.update_xaxes(title=group_col)
    return _apply_dark_theme(fig, f"Group Representation across '{group_col}'", height=360)


def plot_bias_outcome_rates(group_rates_df: pd.DataFrame, group_col: str, favorable_outcome: str) -> go.Figure:
    """Bar chart of favorable outcome rates by group for demographic parity screening."""
    if group_rates_df.empty:
        return _apply_dark_theme(go.Figure(), "Favorable Outcome Rate by Group")

    fig = go.Figure(
        go.Bar(
            x=group_rates_df["Group"],
            y=group_rates_df["Favorable Rate (%)"],
            marker=dict(color=ACCENT_CYAN),
            text=[f"{r:.1f}%" for r in group_rates_df["Favorable Rate (%)"]],
            textposition="outside",
            customdata=group_rates_df["Total Records"],
            hovertemplate="<b>%{x}</b><br>Favorable Rate: %{y:.2f}%<br>Group n=%{customdata:,}<extra></extra>",
        )
    )
    max_r = float(group_rates_df["Favorable Rate (%)"].max()) * 1.18 if not group_rates_df.empty else 100.0
    fig.update_yaxes(range=[0, min(108.0, max(10.0, max_r))], title=f"Rate of '{favorable_outcome}' (%)")
    fig.update_xaxes(title=group_col)
    return _apply_dark_theme(fig, f"Group Favorable Outcome Rate ('{favorable_outcome}')", height=360)


def plot_bias_group_missingness(overall_by_group: pd.DataFrame, group_col: str) -> go.Figure:
    """Bar chart comparing missing cell rates across groups."""
    if overall_by_group.empty:
        return _apply_dark_theme(go.Figure(), "Group-Wise Missingness")

    fig = go.Figure(
        go.Bar(
            x=overall_by_group["Group"],
            y=overall_by_group["Missing Rate (%)"],
            marker=dict(color=ACCENT_AMBER),
            text=[f"{m:.2f}%" for m in overall_by_group["Missing Rate (%)"]],
            textposition="outside",
        )
    )
    max_m = float(overall_by_group["Missing Rate (%)"].max()) * 1.25 if not overall_by_group.empty else 10.0
    fig.update_yaxes(range=[0, max(5.0, min(108.0, max_m))], title="Missing Cell Rate (%)")
    fig.update_xaxes(title=group_col)
    return _apply_dark_theme(fig, f"Missing Value Rate by '{group_col}'", height=350)


def plot_bias_numeric_boxplot(df: pd.DataFrame, group_col: str, numeric_col: str) -> go.Figure:
    """Grouped box plot comparing a numeric feature across categories of group_col."""
    if group_col == numeric_col or group_col not in df.columns or numeric_col not in df.columns:
        return _apply_dark_theme(go.Figure(), f"{numeric_col} by {group_col}")
    sub = df[[group_col, numeric_col]].dropna().copy()
    sub[numeric_col] = pd.to_numeric(sub[numeric_col], errors="coerce").replace([float("inf"), float("-inf")], pd.NA)
    sub = sub.dropna()
    if sub.empty:
        return _apply_dark_theme(go.Figure(), f"{numeric_col} by {group_col}")

    sub[group_col] = sub[group_col].astype(str)
    fig = px.box(
        sub,
        x=group_col,
        y=numeric_col,
        color=group_col,
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False)
    return _apply_dark_theme(fig, f"Distribution of '{numeric_col}' by '{group_col}'", height=360)

