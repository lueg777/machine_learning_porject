"""Unit tests for feature engineering and temporal splitting."""

import unittest

import numpy as np
import pandas as pd

from src.config import MONTH_ORDER, TARGET
from src.data import engineer_features, feature_columns, temporal_splits


def _toy_df(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "job": rng.choice(["admin.", "technician", "unknown"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["primary", "secondary", "unknown"], n),
            "default": rng.choice(["yes", "no"], n),
            "balance": rng.normal(1000, 2500, n).round().astype(int),
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "unknown"], n),
            "day": rng.integers(1, 32, n),
            "month": rng.choice(MONTH_ORDER[:8], n),
            "duration": rng.integers(0, 400, n),
            "campaign": rng.integers(1, 10, n),
            "pdays": rng.choice([-1, 5, 20, 100], n),
            "previous": rng.integers(0, 5, n),
            "poutcome": rng.choice(["success", "failure", "unknown"], n),
            TARGET: rng.choice([0, 1], n, p=[0.9, 0.1]),
        }
    )


class TestData(unittest.TestCase):
    def test_duration_is_excluded_by_default(self):
        df = engineer_features(_toy_df(), include_duration=False, engineered=True)
        self.assertNotIn("duration", df.columns)

    def test_engineered_features_present(self):
        df = engineer_features(_toy_df(), include_duration=False, engineered=True)
        for col in ("month_num", "month_sin", "month_cos", "unknown_count", "prev_success"):
            self.assertIn(col, df.columns)

    def test_temporal_split_sizes_sum_to_total(self):
        df = _toy_df(1000)
        splits = temporal_splits(df)
        self.assertEqual(sum(len(v) for v in splits.values()), len(df))
        self.assertEqual(len(splits["dev"]), 640)
        self.assertEqual(len(splits["cal"]), 160)
        self.assertEqual(len(splits["test"]), 200)

    def test_feature_columns_are_disjoint(self):
        df = engineer_features(_toy_df(), include_duration=False, engineered=True)
        num, cat = feature_columns(df)
        self.assertFalse(set(num) & set(cat))
        self.assertNotIn(TARGET, num + cat)


if __name__ == "__main__":
    unittest.main()
