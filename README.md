# Data Quality and Bias Detection Dashboard

A local, interactive Python & Streamlit analytics application for automated dataset profiling, data quality scoring, anomaly detection, preliminary statistical bias screening, non-destructive data cleaning, and downloadable CSV/XLSX/PDF reporting.

---

## Features & Modules

| Section | Capabilities |
| :--- | :--- |
| **1. Dashboard Overview** | Overall heuristic Data Quality Score (0–100), weighted dimension breakdown (Completeness 35%, Uniqueness 25%, Validity 20%, Consistency 20%), major detected issues, and corrective actions. |
| **2. Dataset Explorer** | File metadata (name, size, shape, memory usage), interactive row preview, column schema & logical types, and descriptive statistics. |
| **3. Missing Values** | Per-column missing counts & percentages, configurable excessive-missingness threshold, bar chart, missingness pattern heatmap, and column-specific remediation guidance. |
| **4. Duplicate Detection** | Exact full-row or subset duplicate identification, duplicate record inspector, CSV export of duplicates, and one-click non-destructive deduplication. |
| **5. Outlier Analysis** | IQR fence & Z-score outlier screening across numerical columns, box plots, and before/after removal distribution comparisons (with domain-context notice). |
| **6. Class Imbalance** | Explicit categorical target selection, class frequency & percentage tables, imbalance ratio, severity classification, bar & pie charts, and ML mitigation recommendations. |
| **7. Bias Detection** | Preliminary statistical bias screening across user-selected group attributes and binary targets: group representation, group-wise missingness, Kruskal-Wallis numerical differences, Demographic Parity Difference (DPD), Disparate Impact Ratio (DIR), and Chi-square testing. |
| **8. Data Cleaning** | Independent, non-mutating cleaning pipeline (whitespace trimming, duplicate removal, sparse-column dropping, numeric/categorical imputation, IQR/Z-score outlier capping or removal) with before/after comparison and CSV/XLSX download. |
| **9. Reports** | One-click download of a multi-section **CSV Analytical Report**, an executive **PDF Summary Report** (with embedded charts & tables), and the **Cleaned Dataset** (CSV/XLSX). |

---

## Project Structure

```text
data_quality_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── data/
│   ├── sample_dataset.csv
│   └── sample_dataset.xlsx
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── missing_values.py
│   ├── duplicates.py
│   ├── outliers.py
│   ├── class_imbalance.py
│   ├── bias_detection.py
│   ├── quality_score.py
│   ├── data_cleaning.py
│   └── report_generator.py
├── utils/
│   ├── __init__.py
│   └── visualizations.py
├── screenshots/
└── tests/
    ├── test_data_loader.py
    ├── test_missing_values.py
    ├── test_duplicates.py
    ├── test_outliers.py
    ├── test_bias_detection.py
    ├── test_quality_score.py
    └── test_cleaning_and_reports.py
```

---

## Local Installation & Execution

### Prerequisites
- Python 3.12+

### Setup
```bash
cd data_quality_dashboard
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Dashboard
```bash
streamlit run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

You can immediately click **Load Sample Dataset** in the sidebar or upload your own `.csv`, `.xlsx`, or `.xls` file.

---

## Running Automated Tests

```bash
pytest -v
```

---

## Methodological Disclaimers

- **Quality Score:** The 0–100 Data Quality Score is an internal heuristic indicator using documented weights (`Completeness: 35%`, `Uniqueness: 25%`, `Validity: 20%`, `Consistency: 20%`). It is not an industry-standard certification.
- **Outliers:** Statistical outliers are flagged relative to distribution spread and are not automatically data errors.
- **Bias Screening:** Group disparity metrics (Demographic Parity Difference, Disparate Impact Ratio, Kruskal-Wallis, Chi-square) are preliminary statistical screening indicators—not proof of discrimination or legal fairness certification.

