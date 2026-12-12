"""Streamlit AppTest smoke tests verifying all 9 dashboard sections render without error."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import NAV_SECTIONS
from modules.data_loader import get_dataset_metadata

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_loads_sample_and_renders_all_sections():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Click "Load Sample Dataset" in sidebar
    load_btns = [b for b in at.sidebar.button if "Load Sample Dataset" in b.label]
    assert len(load_btns) == 1
    load_btns[0].click().run()
    assert not at.exception
    assert at.session_state["original_df"] is not None

    # Navigate through all 9 sidebar sections
    for section in NAV_SECTIONS:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, f"Exception raised in section '{section}': {at.exception}"

    # Verify explicit target selection in Class Imbalance
    at.sidebar.radio[0].set_value("Class Imbalance").run()
    at.selectbox[0].set_value("loan_approved").run()
    assert not at.exception
    assert at.session_state["target_col"] == "loan_approved"

    # Verify explicit group + binary target selection in Bias Detection
    at.sidebar.radio[0].set_value("Bias Detection").run()
    at.selectbox[0].set_value("gender").run()
    assert not at.exception
    at.selectbox[1].set_value("loan_approved").run()
    assert not at.exception
    assert at.session_state["bias_group_col"] == "gender"
    assert at.session_state["bias_target_col"] == "loan_approved"

    # Verify Data Cleaning form execution preserves original_df
    at.sidebar.radio[0].set_value("Data Cleaning").run()
    submit_btns = [b for b in at.button if "Run Cleaning Pipeline" in b.label]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()
    assert not at.exception
    assert at.session_state["cleaned_df"] is not None
    assert len(at.session_state["original_df"]) == 312


def test_app_renders_cleanly_on_tiny_mixed_dataset():
    tiny_df = pd.DataFrame(
        {
            "grp": ["A", "B", "A"],
            "num": [10, 20, None],
            "target": ["Yes", "No", "Yes"],
        }
    )
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.session_state["original_df"] = tiny_df
    at.session_state["dataset_meta"] = get_dataset_metadata(tiny_df, name="tiny.csv", size_bytes=64)
    at.session_state["dataset_source_id"] = "tiny"

    for section in NAV_SECTIONS:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception, f"Exception on tiny dataset in '{section}': {at.exception}"
