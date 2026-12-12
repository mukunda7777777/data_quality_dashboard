"""Tests for dataset loading, validation, and metadata extraction."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from modules.data_loader import load_dataset, safe_preview_dataframe

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
SAMPLE_XLSX = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.xlsx"


def test_load_sample_csv_and_xlsx():
    df_csv, meta_csv = load_dataset(SAMPLE_CSV)
    assert df_csv.shape == (312, 11)
    assert meta_csv["rows"] == 312
    assert meta_csv["columns"] == 11
    assert meta_csv["name"] == "sample_dataset.csv"

    df_xlsx, meta_xlsx = load_dataset(SAMPLE_XLSX)
    assert df_xlsx.shape == (312, 11)
    assert meta_xlsx["name"] == "sample_dataset.xlsx"


def test_unsupported_extension_raises():
    fake_file = io.BytesIO(b"hello")
    fake_file.name = "notes.txt"
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(fake_file)


def test_empty_csv_raises():
    empty_file = io.BytesIO(b"")
    empty_file.name = "empty.csv"
    with pytest.raises(ValueError, match="empty"):
        load_dataset(empty_file)


def test_headers_only_csv_raises():
    headers_only = io.BytesIO(b"col_a,col_b\n")
    headers_only.name = "headers_only.csv"
    with pytest.raises(ValueError, match="0 rows"):
        load_dataset(headers_only)


def test_mixed_types_and_latin1_csv():
    content = "id,val,notes\n1,10,café\n2,abc,ok\n".encode("latin-1")
    buf = io.BytesIO(content)
    buf.name = "mixed.csv"
    df, meta = load_dataset(buf)
    assert meta["rows"] == 2
    preview = safe_preview_dataframe(df)
    assert len(preview) == 2


def test_corrupted_excel_files_raise():
    for ext in ("xlsx", "xls"):
        buf = io.BytesIO(b"corrupted binary payload")
        buf.name = f"broken.{ext}"
        with pytest.raises(ValueError):
            load_dataset(buf)


def test_headers_only_xlsx_raises():
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.append(["col1", "col2"])
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    buf.name = "headers_only.xlsx"
    with pytest.raises(ValueError, match="0 rows"):
        load_dataset(buf)

