# Data Quality and Bias Detection Dashboard
## Technical & Academic Project Documentation

---

### 1. Executive Summary

The **Data Quality and Bias Detection Dashboard** is an enterprise-grade, local Python application designed to automate the end-to-end audit, profiling, anomaly detection, preliminary bias screening, and non-destructive remediation of structured tabular datasets.

Engineered with **Streamlit**, **Pandas**, **NumPy**, **Plotly**, **Scikit-learn**, and **SciPy**, the platform allows data scientists, ML engineers, researchers, and academic evaluators to upload tabular data (CSV, XLSX, XLS), inspect data health across four rigorous dimensions, detect representation and outcome disparities across demographic groups, execute reproducible cleaning pipelines without modifying raw data, and export publication-ready analytical reports (PDF, CSV, Excel).

---

### 2. Technology Stack & Dependencies

| Technology | Version / Requirement | Role & Purpose |
| :--- | :--- | :--- |
| **Python** | 3.12+ | Core runtime environment |
| **Streamlit** | >= 1.38.0 (Tested on 1.67.0) | Interactive reactive web UI, sidebar routing, session state |
| **Pandas** | >= 2.2.0 (Tested on 3.1.1) | Vectorized data manipulation, schema inspection, deduplication |
| **NumPy** | >= 1.26.0 (Tested on 2.5.4) | Numerical operations, array filtering, quantile boundaries |
| **Plotly** | >= 5.22.0 (Tested on 7.1.0) | Interactive dark-navy themed charts (gauges, boxplots, heatmaps) |
| **Scikit-learn**| >= 1.5.0 (Tested on 1.9.1) | Analytical utility (`compute_class_weight` for balanced weighting) |
| **SciPy** | >= 1.13.0 (Tested on 1.18.1) | Statistical tests (Kruskal-Wallis H, Chi-square $\chi^2$, Z-scores) |
| **Matplotlib** | >= 3.9.0 | Offscreen headless chart rendering for PDF report embedding |
| **openpyxl** | >= 3.1.2 | High-fidelity `.xlsx` parsing and spreadsheet serialization |
| **xlrd** | >= 2.0.1 | Legacy `.xls` spreadsheet parser fallback |
| **fpdf2** | >= 2.7.9 (Tested on 2.9.0) | Multi-page executive PDF report generation |
| **pytest** | >= 8.2.0 (Tested on 9.2.0) | Comprehensive automated unit, integration, and UI smoke testing |

The application operates **100% locally**. It requires no external cloud APIs, no database credentials, and transmits no data over third-party networks, ensuring strict privacy and reproducibility.

---

### 3. System Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw Dataset\n(.csv, .xlsx, .xls)"] --> B["Module A: Data Loader\n(Validation & Schema Typing)"]
    B --> C["Streamlit Session State\n(original_df: Immutable Snapshot)"]
    
    C --> D["Module B: Missing Values\n(Counts, %, Heatmap, Severity)"]
    C --> E["Module C: Duplicates\n(Exact & Subset Hash Matching)"]
    C --> F["Module D: Outlier Analysis\n(IQR & Z-Score Screening)"]
    C --> G["Module E: Class Imbalance\n(Ratios & Scikit-learn Weights)"]
    C --> H["Module F: Bias Screening\n(DPD, DIR, Kruskal-Wallis, Chi-square)"]
    C --> I["Module G: Quality Score\n(Completeness, Uniqueness, Validity, Consistency)"]
    
    C --> J["Module H: Data Cleaning Pipeline\n(Non-Mutating Copy)"]
    J --> K["cleaned_df Snapshot\n(Before vs. After Delta Table)"]
    
    C --> L["Module I: Report Generator"]
    K --> L
    L --> M["Downloads: PDF Report, CSV Report, Cleaned CSV/XLSX"]
```

---

### 4. Mathematical Formulations & Analytical Methodology

#### 4.1. Data Quality Scoring Engine (Module G)

The overall Data Quality Score is a weighted heuristic index ($0 \le S_{\text{overall}} \le 100$) combining four structural dimensions:

$$S_{\text{overall}} = 0.35 \cdot S_{\text{comp}} + 0.25 \cdot S_{\text{uniq}} + 0.20 \cdot S_{\text{valid}} + 0.20 \cdot S_{\text{cons}}$$

1. **Completeness Score ($S_{\text{comp}}$)**:
   Measures the proportion of populated cells across all rows $N$ and columns $M$:
   $$S_{\text{comp}} = \max\left(0, \; 1 - \frac{\sum_{i=1}^{N}\sum_{j=1}^{M} \mathbb{I}(x_{ij} = \text{NaN})}{N \times M}\right) \times 100$$

2. **Uniqueness Score ($S_{\text{uniq}}$)**:
   Penalizes redundant observations beyond the primary instance:
   $$S_{\text{uniq}} = \max\left(0, \; 1 - \frac{N_{\text{duplicate rows}}}{N}\right) \times 100$$

3. **Validity Score ($S_{\text{valid}}$)**:
   Measures freedom from invalid values across numeric and text fields:
   $$S_{\text{valid}} = \max\left(0, \; 1 - \frac{N_{\text{invalid cells}}}{N_{\text{populated cells}}}\right) \times 100$$
   *where invalid cells include $\pm\infty$, extreme numeric outliers exceeding $3.0 \times \text{IQR}$, and whitespace-only strings.*

4. **Consistency Score ($S_{\text{cons}}$)**:
   Evaluates structural homogeneity per column $j$:
   $$S_{\text{cons}} = \frac{1}{M}\sum_{j=1}^{M} \max(0, \; 100 - P_{\text{type}} - P_{\text{case}} - P_{\text{ws}} - P_{\text{var}})$$
   - $P_{\text{type}} = 30$: Applied if mixed Python primitive types exist within an object column.
   - $P_{\text{case}} \le 30$: Applied if casing collisions exist (e.g. `"Male"` vs `"male"`).
   - $P_{\text{ws}} \le 25$: Applied proportionally if non-trimmed whitespace is detected.
   - $P_{\text{var}} = 25$: Applied if a column has zero variance ($N > 1$ and $\text{cardinality} \le 1$).

---

#### 4.2. Outlier Detection (Module D)

1. **Interquartile Range (IQR) Method**:
   Let $Q_1$ and $Q_3$ be the 25th and 75th percentiles of numeric feature $X$:
   $$\text{IQR} = Q_3 - Q_1$$
   $$\text{Lower Bound} = Q_1 - k \cdot \text{IQR}, \quad \text{Upper Bound} = Q_3 + k \cdot \text{IQR} \quad (\text{default } k = 1.5)$$
   An observation $x$ is flagged if $x < \text{Lower Bound}$ or $x > \text{Upper Bound}$.

2. **Z-Score Method**:
   With sample mean $\mu$ and standard deviation $\sigma$:
   $$Z_i = \frac{x_i - \mu}{\sigma}, \quad \text{flagged when } |Z_i| > \theta \quad (\text{default } \theta = 3.0)$$
   *Guardrail*: When $\sigma = 0$ (constant feature), $Z$-score calculation gracefully defaults to 0 without division by zero.

---

#### 4.3. Class Imbalance Analysis (Module E)

For a discrete target variable $Y$ with classes $\{c_1, \dots, c_K\}$ and frequencies $\{n_1, \dots, n_K\}$:

$$\text{Imbalance Ratio} = \frac{\max(n_1, \dots, n_K)}{\min(n_1, \dots, n_K)}$$

- **Severity Tiers**:
  - $\text{Ratio} < 1.25$: Balanced
  - $1.25 \le \text{Ratio} < 1.5$: Mild Imbalance
  - $1.5 \le \text{Ratio} < 3.0$: Moderate Imbalance
  - $\text{Ratio} \ge 3.0$: Severe Imbalance
- **Balanced Class Weights**:
  Calculated via Scikit-learn's formulation:
  $$w_k = \frac{N_{\text{valid}}}{K \times n_k}$$

---

#### 4.4. Preliminary Bias Screening (Module F)

Given sensitive attribute $A \in \{g_1, \dots, g_G\}$ and binary outcome $Y \in \{0, 1\}$ ($1 = \text{favorable}$):

1. **Group Favorable Outcome Rate**:
   $$r_g = P(Y = 1 \mid A = g) = \frac{\sum_{i \in g} \mathbb{I}(y_i = 1)}{n_g}$$

2. **Demographic Parity Difference (DPD)**:
   Measures absolute outcome rate disparity between the highest and lowest privileged groups:
   $$\text{DPD} = \max_{g \in G}(r_g) - \min_{g \in G}(r_g)$$

3. **Disparate Impact Ratio (DIR)**:
   Evaluates relative outcome rates (the standard 80% four-fifths rule screening heuristic):
   $$\text{DIR} = \frac{\min_{g \in G}(r_g)}{\max_{g \in G}(r_g)} \quad (\text{flagged when } \text{DIR} < 0.80)$$

4. **Statistical Significance Testing**:
   - **Kruskal-Wallis $H$-Test**: Non-parametric evaluation of numeric feature differences across $\ge 2$ groups:
     $$H = \frac{12}{N(N+1)} \sum_{g=1}^{G} \frac{R_g^2}{n_g} - 3(N+1)$$
   - **Chi-Square Contingency Test**: Assesses independence between group membership and binary outcome:
     $$\chi^2 = \sum \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$

---

### 5. Codebase Structure & Module Map

```text
data_quality_dashboard/
├── app.py                     # Streamlit entrypoint, CSS injection, UI views
├── requirements.txt           # Version-pinned dependencies
├── README.md                  # Installation and operational overview
├── DOCUMENTATION.md           # In-depth technical & academic manual
├── .streamlit/
│   └── config.toml            # UI theme parameters (navy/cyan palette)
├── data/
│   ├── sample_dataset.csv     # 312x11 benchmark CSV with anomalies
│   └── sample_dataset.xlsx    # 312x11 benchmark Excel workbook
├── modules/
│   ├── __init__.py
│   ├── data_loader.py         # Ingestion, encodings, logical type inference
│   ├── missing_values.py      # Missing cell counts, severity, heatmaps
│   ├── duplicates.py          # Exact/subset duplication, non-mutating drop
│   ├── outliers.py            # IQR & Z-score bounds, distribution stats
│   ├── class_imbalance.py     # Class proportions, ratios, Sklearn weights
│   ├── bias_detection.py      # DPD, DIR, Kruskal-Wallis, Chi-square
│   ├── quality_score.py       # 4-dimension weighted heuristic scorer
│   ├── data_cleaning.py       # Non-destructive cleaning pipeline & exports
│   └── report_generator.py    # Multi-section CSV & FPDF2 PDF generators
├── utils/
│   ├── __init__.py
│   └── visualizations.py      # Plotly factory functions with dark styling
└── tests/
    ├── test_app_smoke.py      # Streamlit AppTest verifying all 9 sections
    ├── test_data_loader.py    # Encodings, headers, corrupted files
    ├── test_missing_values.py # Missing matrix counts and edge cases
    ├── test_duplicates.py     # Hash matching and original preservation
    ├── test_outliers.py       # IQR/Z-score math, constant series, +/-inf
    ├── test_bias_detection.py # DPD/DIR verification, infinity immunity
    ├── test_quality_score.py  # Dimension weights and perfect score tests
    └── test_cleaning_and_reports.py # End-to-end cleaning & report builds
```

---

### 6. Verification & Automated Test Suite

The test suite contains **27 tests** spanning unit logic, mathematical invariants, corrupted inputs, and full Streamlit reactive UI execution.

```powershell
# Execute complete test suite
.venv\Scripts\python.exe -m pytest -v
```

#### Test Execution Summary
- **Total Test Cases**: 27
- **Passed**: 27 (100%)
- **Failed**: 0
- **Execution Time**: ~13 seconds

---

### 7. Methodological & Legal Disclaimers

- **Data Quality Score**: The 0–100 score is an internal heuristic health indicator based on documented weights. It does not represent an industry audit or regulatory data compliance certification.
- **Outlier Interpretation**: Statistical outliers are mathematical anomalies relative to feature variance. They are not necessarily erroneous records and often represent genuine real-world extremes (e.g. executive compensation, rare disease phenotypes, or transaction bursts).
- **Bias & Fairness Screening**: Demographic Parity Difference (DPD), Disparate Impact Ratio (DIR), and statistical hypothesis tests ($\chi^2$, Kruskal-Wallis) are preliminary exploratory screening tools. They do not constitute legal proof of unlawful discrimination, causal bias, or regulatory compliance under laws such as GDPR, EEOC, or the EU AI Act. Sensitive attributes must never be inferred automatically.

---

### 8. Installation & Execution Instructions

#### 8.1. Environment Setup
```powershell
# Navigate to project directory
cd "p:\projects\python project\data_quality_dashboard"

# Create virtual environment with Python 3.12
python -m venv .venv

# Activate environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Install required dependencies
pip install -r requirements.txt
```

#### 8.2. Launching the Application
```powershell
streamlit run app.py
```
Open your browser to: **`http://localhost:8501`**

