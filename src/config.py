"""Shared paths, constants and feature definitions."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = RESULTS / "models"
PREDICTIONS = RESULTS / "predictions"
REPORT_DIR = ROOT / "report"

SEED = 42

# Strict chronological 64 / 16 / 20 split (dev / calibration / test).
DEV_FRAC = 0.64
CAL_FRAC = 0.80

# Business-cost assumption used for the illustrative profit analysis.
# These are *assumed* scenario parameters, not values provided by the dataset.
REWARD_EUR = 100.0
CALL_COST_EUR = 20.0

TARGET = "y"

RAW_CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_TO_NUM = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}


def ensure_dirs() -> None:
    for d in (DATA_RAW, TABLES, FIGURES, MODELS, PREDICTIONS, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
