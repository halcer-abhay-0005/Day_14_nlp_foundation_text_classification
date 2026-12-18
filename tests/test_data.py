"""Task A invariants: label spellings, blanks, duplicates, cleaning behaviour."""

from __future__ import annotations

import pandas as pd
import pytest

from ticket_nlp.config import LABELS
from ticket_nlp.data import audit, clean, is_blank, normalise_label, text_key


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("billing", "billing"),
        ("Billing ", "billing"),
        ("BILLING", "billing"),
        (" billing", "billing"),
        ("Account Access", "account_access"),
        ("account_access", "account_access"),
        ("account access", "account_access"),
        ("Shipping", "shipping_delivery"),
        ("Shipping & Delivery", "shipping_delivery"),
        ("Cancellations", "cancellation"),
        (" technical ", "technical"),
    ],
)
def test_label_spelling_variants(raw, expected):
    assert normalise_label(raw) == expected


def test_unknown_label_returns_none():
    assert normalise_label("billingg") is None
    assert normalise_label("") is None
    assert normalise_label(None) is None


@pytest.mark.parametrize("value", ["", "   ", "n/a", "N/A", "None", "null", "-", None, float("nan")])
def test_blank_detection(value):
    assert is_blank(value)


@pytest.mark.parametrize("value", ["n/a but the invoice is wrong", "asdfasdf", "Ok"])
def test_non_blank_detection(value):
    assert not is_blank(value)


def test_text_key_ignores_case_and_whitespace():
    assert text_key("  Charged  TWICE ") == text_key("charged twice")


def test_audit_finds_the_three_problems():
    frame = pd.DataFrame(
        [
            {"ticket_id": "T1", "description": "Charged twice for order 1234.", "label": "Billing"},
            {"ticket_id": "T2", "description": "   ", "label": "billing"},
            {"ticket_id": "T3", "description": "Charged twice for order 1234.", "label": "Billing"},
            {"ticket_id": "T4", "description": "Charged twice for order 1234.", "label": "cancellation"},
        ]
    )
    found = audit(frame)

    assert found["n_rows"] == 4
    assert found["n_blank"] == 1
    assert found["n_exact_duplicate_rows"] == 1
    assert len(found["conflicts"]) == 1
    assert found["conflicts"][0]["tickets"] == ["T1", "T3", "T4"]
    assert found["canonical_label_counts"] == {"billing": 3, "cancellation": 1}


def test_clean_drops_blanks_duplicates_and_ties():
    frame = pd.DataFrame(
        [
            {"ticket_id": "T1", "description": "Charged twice.", "label": "Billing"},
            {"ticket_id": "T2", "description": "  ", "label": "billing"},
            {"ticket_id": "T3", "description": "Charged twice.", "label": "Billing "},
            {"ticket_id": "T4", "description": "Charged twice.", "label": "cancellation"},
            {"ticket_id": "T5", "description": "My login is broken.", "label": "Account Access"},
            {"ticket_id": "T6", "description": "Unknown thing.", "label": "mystery"},
        ]
    )
    cleaned, log = clean(frame)

    # T2 blank, T3 exact duplicate, T4 conflicts with T1 and the pair is a 1:1
    # tie -> both members of the conflict are dropped; T6 has an unknown label.
    assert cleaned["ticket_id"].tolist() == ["T5"]
    assert set(cleaned["label"]) <= set(LABELS)
    assert any("tie" in line for line in log)
    assert any("unrecognised label" in line for line in log)


def test_clean_is_idempotent(clean_df):
    cleaned, _ = clean(clean_df)
    assert cleaned.equals(clean_df.reset_index(drop=True))


def test_clean_dataset_has_no_blanks(clean_df):
    assert not clean_df["description"].map(is_blank).any()


def test_clean_dataset_has_no_duplicate_pairs(clean_df):
    assert not clean_df.duplicated(subset=["description", "label"]).any()


def test_clean_labels_are_canonical(clean_df):
    assert set(clean_df["label"].unique()) == set(LABELS)


def test_clean_classes_are_usable(clean_df):
    counts = clean_df["label"].value_counts()
    assert len(counts) == len(LABELS)
    assert counts.min() >= 100, "a class with under 100 tickets cannot support a stratified split"


def test_raw_dataset_keeps_its_mess(raw_df):
    """Guard against someone 'fixing' the raw file and hiding the audit work."""
    assert raw_df["label"].nunique() > len(LABELS)
    assert raw_df["description"].isna().any() or (raw_df["description"] == "   ").any()
    assert raw_df.duplicated(subset=["description", "label"]).any()
