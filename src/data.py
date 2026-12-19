"""Data loading, feature engineering, splitting and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CAL_FRAC, DATA_RAW, DEV_FRAC, MONTH_TO_NUM, RAW_CATEGORICAL, SEED, TARGET


def load_raw() -> pd.DataFrame:
    """Load the UCI Bank Marketing data (bank-full.csv)."""
    path = DATA_RAW / "bank-full.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(path, sep=";")
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    return df


def engineer_features(df: pd.DataFrame, include_duration: bool = True, engineered: bool = True) -> pd.DataFrame:
    """Create row-wise engineered features.

    Parameters
    ----------
    include_duration:
        If False, the post-call ``duration`` feature (a known source of
        target leakage for pre-call targeting) is removed.
    engineered:
        If False, only the original raw features are kept (used in ablations).
    """
    out = df.copy()

    if engineered:
        month_num = out["month"].map(MONTH_TO_NUM).astype(float)
        out["month_num"] = month_num
        out["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
        out["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)
        out["day_sin"] = np.sin(2 * np.pi * out["day"] / 31.0)
        out["day_cos"] = np.cos(2 * np.pi * out["day"] / 31.0)

        out["balance_negative"] = (out["balance"] < 0).astype(int)
        out["balance_log"] = np.sign(out["balance"]) * np.log1p(out["balance"].abs())
        out["campaign_log"] = np.log1p(out["campaign"])
        out["previous_log"] = np.log1p(out["previous"])
        out["total_contacts"] = out["campaign"] + out["previous"]

        out["pdays_was_contacted"] = (out["pdays"] >= 0).astype(int)
        out["pdays_clean"] = out["pdays"].where(out["pdays"] >= 0, 0).astype(float)
        out["pdays_log"] = np.log1p(out["pdays_clean"])

        unknown_cols = ["job", "education", "contact", "poutcome"]
        out["unknown_count"] = sum((out[c] == "unknown").astype(int) for c in unknown_cols)
        out["prev_success"] = (out["poutcome"] == "success").astype(int)

    if not include_duration:
        out = out.drop(columns=[c for c in ["duration"] if c in out.columns])

    return out


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) columns for a prepared dataframe."""
    cat_cols = [c for c in RAW_CATEGORICAL if c in df.columns]
    num_cols = [
        c
        for c in df.columns
        if c not in cat_cols and c != TARGET and df[c].dtype.kind in "fiub"
    ]
    return num_cols, cat_cols


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_pipeline(model, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("pre", make_preprocessor(num_cols, cat_cols)),
            ("clf", model),
        ]
    )


def temporal_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chronological 64/16/20 split (rows are ordered by date in the raw data)."""
    n = len(df)
    dev_end = int(DEV_FRAC * n)
    cal_end = int(CAL_FRAC * n)
    return {
        "dev": df.iloc[:dev_end].reset_index(drop=True),
        "cal": df.iloc[dev_end:cal_end].reset_index(drop=True),
        "test": df.iloc[cal_end:].reset_index(drop=True),
    }


def random_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Stratified random split used only as a diagnostic comparison."""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df[TARGET]
    )
    return {"train": train.reset_index(drop=True), "test": test.reset_index(drop=True)}
