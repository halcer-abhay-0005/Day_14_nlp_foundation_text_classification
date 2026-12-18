"""Shared paths, labels and constants for the ticket classifier."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

RAW_PATH = DATA_DIR / "tickets_raw.csv"
CLEAN_PATH = DATA_DIR / "tickets_clean.csv"

SEED = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

LABELS = (
    "account_access",
    "billing",
    "cancellation",
    "shipping_delivery",
    "technical",
)

DISPLAY_NAME = {
    "account_access": "Account Access",
    "billing": "Billing",
    "cancellation": "Cancellation",
    "shipping_delivery": "Shipping & Delivery",
    "technical": "Technical",
}

# Spellings seen in the raw export -> canonical label.
LABEL_ALIASES = {
    "billing": "billing",
    "account_access": "account_access",
    "account access": "account_access",
    "technical": "technical",
    "shipping_delivery": "shipping_delivery",
    "shipping": "shipping_delivery",
    "shipping & delivery": "shipping_delivery",
    "shipping and delivery": "shipping_delivery",
    "cancellation": "cancellation",
    "cancellations": "cancellation",
}

# Values that carry no information even though they are not NaN.
BLANK_PLACEHOLDERS = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "nil",
    "-",
    "--",
    "no description",
    "(no description)",
    "no description provided",
}
