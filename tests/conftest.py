"""Shared fixtures. Adds ``src`` to the path so tests run without installing."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import pytest

from ticket_nlp.config import CLEAN_PATH, RAW_PATH
from ticket_nlp.model import build_pipeline, split_data


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(RAW_PATH)


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    return pd.read_csv(CLEAN_PATH)


@pytest.fixture(scope="session")
def fitted(clean_df):
    """One fit shared by the read-only model tests (keeps the suite fast)."""
    train, test = split_data(clean_df)
    pipeline = build_pipeline()
    pipeline.fit(train["description"], train["label"])
    return pipeline, train, test
