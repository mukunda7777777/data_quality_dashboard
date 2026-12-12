"""Analytical CSV and PDF summary report generation."""

from __future__ import annotations

import io
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _pdf_safe_text(text: Any) -> str:
    """Normalize text for standard FPDF Latin-1 core fonts so Unicode characters never crash export."""
    s = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def generate_csv_report(bundle: dict[str, Any]) -> bytes:
    """
    Generate a structured multi-section CSV analytical report from the analysis bundle.
    """
    buf = io.StringIO()
    meta = bundle.get("metadata", {})
    quality = bundle.get("quality", {})
    missing = bundle.get("missing", {})
    duplicates = bundle.get("duplicates", {})
    outliers = bundle.get("outliers", {})
    imbalance = bundle.get("imbalance")
    bias = bundle.get("bias")

    buf.write("=== DATA QUALITY & BIAS DETECTION ANALYTICAL REPORT ===\n")
    buf.write(f"Generated At,{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    buf.write(f"Dataset Name,{meta.get('name', 'N/A')}\n")
    buf.write(f"Rows,{meta.get('rows', 0)}\n")
    buf.write(f"Columns,{meta.get('columns', 0)}\n")
    buf.write(f"Memory Usage,{meta.get('memory_formatted', 'N/A')}\n")
    buf.write(f"File Size,{meta.get('size_formatted', 'N/A')}\n\n")

    buf.write("=== DATA QUALITY SCORE SUMMARY (HEURISTIC INDICATOR) ===\n")
    buf.write(f"Overall Score,{quality.get('overall_score', 0)}\n")
    buf.write(f"Quality Tier,{quality.get('tier', 'N/A')}\n")
    if isinstance(quality.get("summary_df"), pd.DataFrame) and not quality["summary_df"].empty:
        quality["summary_df"].to_csv(buf, index=False)
    buf.write("\n")

    buf.write("=== MISSING VALUES ANALYSIS ===\n")
    buf.write(f"Total Missing Cells,{missing.get('total_missing_cells', 0)}\n")
    buf.write(f"Overall Missing (%),{missing.get('overall_missing_pct', 0.0)}\n")
    if isinstance(missing.get("summary_df"), pd.DataFrame) and not missing["summary_df"].empty:
        missing["summary_df"].to_csv(buf, index=False)
    buf.write("\n")

    buf.write("=== DUPLICATE DETECTION ===\n")
    buf.write(f"Duplicate Rows,{duplicates.get('duplicate_count', 0)}\n")
    buf.write(f"Duplicate Percentage (%),{duplicates.get('duplicate_pct', 0.0)}\n")
    buf.write(f"Unique Rows,{duplicates.get('unique_rows', 0)}\n\n")

    buf.write("=== OUTLIER ANALYSIS ===\n")
    if isinstance(outliers.get("summary_df"), pd.DataFrame) and not outliers["summary_df"].empty:
        outliers["summary_df"].to_csv(buf, index=False)
    else:
        buf.write("No numerical columns analyzed.\n")
    buf.write("\n")

    if imbalance:
        buf.write("=== CLASS IMBALANCE ANALYSIS ===\n")
        buf.write(f"Target Column,{imbalance.get('target_col', 'N/A')}\n")
        buf.write(f"Severity,{imbalance.get('severity', 'N/A')}\n")
        buf.write(f"Imbalance Ratio,{imbalance.get('imbalance_ratio', 'N/A')}\n")
        if isinstance(imbalance.get("distribution_df"), pd.DataFrame) and not imbalance["distribution_df"].empty:
            imbalance["distribution_df"].to_csv(buf, index=False)
        buf.write("\n")

    if bias:
        buf.write("=== PRELIMINARY BIAS SCREENING ===\n")
        buf.write(f"Group Attribute,{bias.get('group_col', 'N/A')}\n")
        rep = bias.get("representation", {})
        if isinstance(rep.get("table"), pd.DataFrame) and not rep["table"].empty:
            rep["table"].to_csv(buf, index=False)
        outcome = bias.get("outcome")
        if outcome:
            buf.write(f"Target Column,{outcome.get('target_col', 'N/A')}\n")
            buf.write(f"Favorable Outcome,{outcome.get('favorable_outcome', 'N/A')}\n")
            buf.write(f"Demographic Parity Difference,{outcome.get('demographic_parity_difference', 'N/A')}\n")
            buf.write(f"Disparate Impact Ratio,{outcome.get('disparate_impact_ratio', 'N/A')}\n")
            if isinstance(outcome.get("group_rates_df"), pd.DataFrame) and not outcome["group_rates_df"].empty:
                outcome["group_rates_df"].to_csv(buf, index=False)
        buf.write(f"Disclaimer,\"{_pdf_safe_text(bias.get('disclaimer', ''))}\"\n")

    return buf.getvalue().encode("utf-8")


def _create_quality_summary_chart(quality: dict[str, Any], missing: dict[str, Any]) -> str | None:
    """Create a compact Matplotlib visual summary image for embedding into the PDF report."""
    dims = quality.get("dimensions", {})
    miss_df = missing.get("summary_df", pd.DataFrame())
    if not dims:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")

    # Left: Quality score dimensions
    labels = list(dims.keys())
    values = [float(dims[k]) for k in labels]
    colors = ["#0284C7", "#0EA5E9", "#10B981", "#6366F1"]
    axes[0].barh(labels[::-1], values[::-1], color=colors[::-1], height=0.55)
    axes[0].set_xlim(0, 108)
    axes[0].set_title("Quality Dimensions (0-100)", fontsize=10, fontweight="bold", color="#0F172A")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].set_facecolor("#FFFFFF")
    for idx, v in enumerate(values[::-1]):
        axes[0].text(min(v + 1.5, 98), idx, f"{v:.1f}", va="center", fontsize=8, color="#0F172A")

    # Right: Top missing columns
    axes[1].set_facecolor("#FFFFFF")
    if isinstance(miss_df, pd.DataFrame) and not miss_df.empty and (miss_df["Missing (%)"] > 0).any():
        top_miss = miss_df[miss_df["Missing (%)"] > 0].head(6)
        axes[1].barh(
            top_miss["Column"].astype(str).tolist()[::-1],
            top_miss["Missing (%)"].tolist()[::-1],
            color="#F59E0B",
            height=0.55,
        )
        axes[1].set_xlim(0, max(100, float(top_miss["Missing (%)"].max()) + 10))
        axes[1].set_title("Top Missing Columns (%)", fontsize=10, fontweight="bold", color="#0F172A")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    else:
        axes[1].text(0.5, 0.5, "No Missing Values Detected", ha="center", va="center", fontsize=10, color="#10B981")
        axes[1].set_title("Missing Value Profile", fontsize=10, fontweight="bold", color="#0F172A")
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    plt.tight_layout()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    tmp.close()
    fig.savefig(tmp.name, bbox_inches="tight")
    plt.close(fig)
    return tmp.name


class _DashboardPDF(FPDF):
    """Custom FPDF layout with clean header and footer."""

    def header(self) -> None:
        self.set_fill_color(11, 17, 32)
        self.rect(0, 0, 210, 20, "F")
        self.set_xy(10, 5)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(0, 212, 255)
        self.cell(0, 6, "Data Quality & Bias Detection Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_x(10)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(203, 213, 225)
        self.cell(
            0,
            5,
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(6)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()} | Local Analytics Summary", align="C")

    def write_line(self, text: str, h: float = 5.5) -> None:
        self.set_x(self.l_margin)
        self.cell(self.epw, h, _pdf_safe_text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def write_paragraph(self, text: str, h: float = 4.5) -> None:
        self.set_x(self.l_margin)
        self.multi_cell(self.epw, h, _pdf_safe_text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def section_title(self, title: str) -> None:
        self.ln(3)
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 23, 42)
        self.set_fill_color(224, 242, 254)
        self.cell(self.epw, 7, f"  {_pdf_safe_text(title)}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        self.ln(2)

    def render_table(self, df: pd.DataFrame, max_rows: int = 12, col_widths: list[float] | None = None) -> None:
        self.set_x(self.l_margin)
        if df.empty:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(100, 116, 139)
            self.write_line("No records to display.", h=6)
            return

        display_df = df.head(max_rows).copy()
        n_cols = len(display_df.columns)
        usable_width = self.epw
        if col_widths is None or len(col_widths) != n_cols:
            col_widths = [usable_width / n_cols] * n_cols

        # Header
        self.set_font("Helvetica", "B", 8)
        self.set_fill_color(30, 41, 59)
        self.set_text_color(248, 250, 252)
        for i, col_name in enumerate(display_df.columns):
            txt = _pdf_safe_text(col_name)[:26]
            self.cell(col_widths[i], 6, txt, border=1, fill=True)
        self.ln()

        # Body
        self.set_font("Helvetica", "", 8)
        self.set_text_color(30, 41, 59)
        for row_idx, (_, row) in enumerate(display_df.iterrows()):
            self.set_x(self.l_margin)
            if row_idx % 2 == 0:
                self.set_fill_color(248, 250, 252)
            else:
                self.set_fill_color(255, 255, 255)
            for i, col_name in enumerate(display_df.columns):
                val = _pdf_safe_text(row[col_name])
                max_chars = max(8, int(col_widths[i] / 2.1))
                if len(val) > max_chars:
                    val = val[: max_chars - 2] + ".."
                self.cell(col_widths[i], 5.5, val, border=1, fill=True)
            self.ln()


def generate_pdf_report(bundle: dict[str, Any]) -> bytes:
    """
    Generate an executive PDF summary report covering dataset overview, quality score,
    missing values, duplicates, outliers, class imbalance, and preliminary bias screening.
    """
    meta = bundle.get("metadata", {})
    quality = bundle.get("quality", {})
    missing = bundle.get("missing", {})
    duplicates = bundle.get("duplicates", {})
    outliers = bundle.get("outliers", {})
    imbalance = bundle.get("imbalance")
    bias = bundle.get("bias")

    pdf = _DashboardPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # 1. Dataset Overview
    pdf.section_title("1. Dataset Overview")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    overview_lines = [
        f"Dataset Name: {meta.get('name', 'N/A')}",
        f"Shape: {meta.get('rows', 0):,} rows x {meta.get('columns', 0)} columns | Memory: {meta.get('memory_formatted', 'N/A')} | File Size: {meta.get('size_formatted', 'N/A')}",
        f"Numeric Columns: {meta.get('numeric_count', 0)} | Categorical/Other Columns: {meta.get('categorical_count', 0)}",
    ]
    for line in overview_lines:
        pdf.write_line(line)

    # 2. Data Quality Score
    pdf.section_title("2. Heuristic Data Quality Score")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(2, 132, 199)
    pdf.write_line(f"Overall Score: {quality.get('overall_score', 0):.2f} / 100  ({quality.get('tier', 'N/A')})", h=6)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(71, 85, 105)
    pdf.write_paragraph(str(quality.get("disclaimer", "")))
    pdf.ln(2)

    q_df = quality.get("summary_df", pd.DataFrame())
    if isinstance(q_df, pd.DataFrame) and not q_df.empty:
        pdf.render_table(
            q_df[["Dimension", "Score", "Weight (%)", "Weighted Contribution"]],
            col_widths=[55, 40, 40, 55],
        )

    # Embed chart
    chart_path = _create_quality_summary_chart(quality, missing)
    if chart_path:
        try:
            pdf.ln(3)
            pdf.image(chart_path, x=pdf.l_margin, w=pdf.epw)
            pdf.set_x(pdf.l_margin)
        finally:
            Path(chart_path).unlink(missing_ok=True)

    # Major issues & recommendations
    issues = quality.get("major_issues", [])
    if issues:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.write_line("Major Detected Issues:")
        pdf.set_font("Helvetica", "", 8.5)
        for item in issues[:6]:
            pdf.write_paragraph(f"* {item}")

    # 3. Missing Values
    pdf.section_title("3. Missing Values & Duplicate Summary")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    pdf.write_line(
        f"Missing Cells: {missing.get('total_missing_cells', 0):,} ({missing.get('overall_missing_pct', 0.0):.2f}%) | "
        f"Duplicate Rows: {duplicates.get('duplicate_count', 0):,} ({duplicates.get('duplicate_pct', 0.0):.2f}%)"
    )
    miss_df = missing.get("summary_df", pd.DataFrame())
    if isinstance(miss_df, pd.DataFrame) and not miss_df.empty:
        miss_subset = miss_df[["Column", "Missing Count", "Missing (%)", "Severity"]].head(10)
        pdf.render_table(miss_subset, max_rows=10, col_widths=[70, 40, 40, 40])

    # 4. Outliers
    pdf.section_title("4. Numerical Outlier Screening")
    out_df = outliers.get("summary_df", pd.DataFrame())
    if isinstance(out_df, pd.DataFrame) and not out_df.empty:
        pdf.render_table(
            out_df[["Column", "Valid Count", "IQR Outliers", "IQR Outliers (%)", "Z-Score Outliers", "Z-Score Outliers (%)"]],
            max_rows=10,
            col_widths=[50, 26, 28, 28, 29, 29],
        )
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.write_line("No numerical columns detected for outlier screening.")

    # 5. Class Imbalance
    pdf.section_title("5. Class Imbalance Screening")
    if imbalance:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(30, 41, 59)
        pdf.write_line(
            f"Target: {imbalance.get('target_col')} | Severity: {imbalance.get('severity')} | "
            f"Imbalance Ratio: {imbalance.get('imbalance_ratio')}"
        )
        dist_df = imbalance.get("distribution_df", pd.DataFrame())
        if isinstance(dist_df, pd.DataFrame) and not dist_df.empty:
            pdf.render_table(dist_df, max_rows=8, col_widths=[60, 40, 45, 45])
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.write_line("No classification target column selected.")

    # 6. Bias Screening
    pdf.section_title("6. Preliminary Statistical Bias Screening")
    if bias:
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(71, 85, 105)
        pdf.write_paragraph(str(bias.get("disclaimer", "")))
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(30, 41, 59)
        rep = bias.get("representation", {})
        pdf.write_line(
            f"Group Attribute: {bias.get('group_col')} | Groups: {rep.get('num_groups', 0)} | "
            f"Min/Max Representation Ratio: {rep.get('representation_ratio', 'N/A')}"
        )
        if isinstance(rep.get("table"), pd.DataFrame) and not rep["table"].empty:
            pdf.render_table(rep["table"], max_rows=8, col_widths=[60, 40, 45, 45])

        outcome = bias.get("outcome")
        if outcome:
            pdf.ln(2)
            pdf.write_line(
                f"Target: {outcome.get('target_col')} (Favorable='{outcome.get('favorable_outcome')}') | "
                f"Demographic Parity Diff: {outcome.get('demographic_parity_difference')} | "
                f"Disparate Impact Ratio: {outcome.get('disparate_impact_ratio')}"
            )
            if isinstance(outcome.get("group_rates_df"), pd.DataFrame) and not outcome["group_rates_df"].empty:
                pdf.render_table(outcome["group_rates_df"], max_rows=8, col_widths=[50, 35, 35, 35, 35])
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.write_line("No sensitive/group attribute selected for bias screening.")

    raw_out = pdf.output()
    return bytes(raw_out) if isinstance(raw_out, (bytes, bytearray)) else raw_out.encode("latin-1")
