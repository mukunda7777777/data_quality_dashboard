"""Dataset loading, validation, and metadata extraction utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {"csv", "xlsx", "xls"}


def format_bytes(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if num_bytes < 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.2f} GB"


def _extract_extension(filename: str) -> str:
    """Extract lowercase file extension without leading dot."""
    return Path(filename).suffix.lower().lstrip(".")


def _read_csv_with_fallback(raw_bytes: bytes) -> pd.DataFrame:
    """Attempt to read CSV bytes with common encodings."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_error: Exception | None = None
    for enc in encodings:
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file contains no parseable data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV file: {exc}") from exc

    raise ValueError(f"Unable to decode CSV file with supported encodings: {last_error}")


def _read_excel_bytes(raw_bytes: bytes, ext: str) -> pd.DataFrame:
    """Read XLSX or XLS bytes into a DataFrame."""
    if not raw_bytes:
        raise ValueError("The uploaded Excel file is empty.")
    engine = "openpyxl" if ext == "xlsx" else "xlrd"
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine=engine)
        return df
    except ValueError as exc:
        raise ValueError(f"Unable to read Excel file: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to parse .{ext} file: {exc}") from exc


def load_dataset(source: Any, file_name: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load a CSV, XLSX, or XLS dataset from an uploaded file-like object or file path.

    Args:
        source: Streamlit UploadedFile, file-like object, or str/Path to a file.
        file_name: Optional explicit file name when source is a raw stream.

    Returns:
        Tuple of (DataFrame copy, metadata dict).

    Raises:
        ValueError: If file format is unsupported, file is empty, or parsing fails.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"File not found: {path}")
        resolved_name = file_name or path.name
        raw_bytes = path.read_bytes()
        size_bytes = len(raw_bytes)
    else:
        resolved_name = file_name or getattr(source, "name", "")
        if not resolved_name:
            raise ValueError("Could not determine file name for the uploaded dataset.")
        if hasattr(source, "seek"):
            source.seek(0)
        raw_bytes = source.read()
        size_bytes = getattr(source, "size", None)
        if size_bytes is None:
            size_bytes = len(raw_bytes)

    ext = _extract_extension(resolved_name)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '.{ext or 'unknown'}'. "
            f"Supported formats are: CSV, XLSX, XLS."
        )

    if ext == "csv":
        df = _read_csv_with_fallback(raw_bytes)
    else:
        df = _read_excel_bytes(raw_bytes, ext)

    if df.shape[1] == 0:
        raise ValueError("The dataset has no columns.")
    if df.shape[0] == 0:
        raise ValueError("The dataset contains headers only and has 0 rows.")

    # Ensure column names are clean strings to prevent mixed-type column label crashes
    df.columns = [str(col) for col in df.columns]

    metadata = get_dataset_metadata(df, name=resolved_name, size_bytes=int(size_bytes))
    return df, metadata


def infer_logical_type(series: pd.Series) -> str:
    """Classify a pandas Series into a clean analytical type label."""
    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "Numeric"
    return "Categorical / Text"


def get_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Categorize columns into numeric, categorical, datetime, and boolean lists."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    boolean_cols: list[str] = []

    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            boolean_cols.append(col)
            categorical_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
        "all": list(df.columns),
    }


def get_dataset_metadata(df: pd.DataFrame, name: str = "dataset", size_bytes: int = 0) -> dict[str, Any]:
    """Compute structural overview and column-level schema metadata for a DataFrame."""
    rows, cols = df.shape
    memory_bytes = int(df.memory_usage(deep=True).sum())
    col_types = get_column_types(df)

    column_rows = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        non_null_count = int(rows - null_count)
        # Safely compute unique count even if unhashable objects appear in mixed columns
        try:
            unique_count = int(series.nunique(dropna=True))
        except TypeError:
            unique_count = int(series.dropna().astype(str).nunique())

        column_rows.append(
            {
                "Column": col,
                "Pandas Dtype": str(series.dtype),
                "Logical Type": infer_logical_type(series),
                "Non-Null Count": non_null_count,
                "Missing Count": null_count,
                "Missing (%)": round((null_count / rows) * 100, 2) if rows > 0 else 0.0,
                "Unique Values": unique_count,
            }
        )

    schema_df = pd.DataFrame(column_rows)

    return {
        "name": name,
        "size_bytes": size_bytes,
        "size_formatted": format_bytes(size_bytes),
        "rows": int(rows),
        "columns": int(cols),
        "shape": (int(rows), int(cols)),
        "memory_bytes": memory_bytes,
        "memory_formatted": format_bytes(memory_bytes),
        "column_types": col_types,
        "schema_df": schema_df,
        "numeric_count": len(col_types["numeric"]),
        "categorical_count": len(col_types["categorical"]),
    }


def safe_preview_dataframe(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return a display-safe head of the DataFrame avoiding PyArrow mixed-type serialization issues."""
    preview = df.head(n).copy()
    for col in preview.columns:
        if preview[col].dtype == object:
            preview[col] = preview[col].where(preview[col].isna(), preview[col].astype(str))
    return preview

