"""Model specifications and hyper-parameter grids."""

from __future__ import annotations

import warnings

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import SEED

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional dependency
    LGBMClassifier = None


def model_specs(seed: int = SEED) -> dict[str, dict]:
    """Return model factories, parameter grids and display names."""
    specs = {
        "LogisticRegression": {
            "label": "Logistic Regression",
            "factory": lambda: LogisticRegression(
                max_iter=2000, solver="lbfgs", random_state=seed
            ),
            "grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        "RandomForest": {
            "label": "Random Forest",
            "factory": lambda: RandomForestClassifier(
                n_estimators=200, random_state=seed, n_jobs=1
            ),
            "grid": {
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": [5, 20],
                "clf__class_weight": [None],
            },
        },
        "HistGradientBoosting": {
            "label": "HistGradientBoosting",
            "factory": lambda: HistGradientBoostingClassifier(
                max_iter=300, random_state=seed, early_stopping=False
            ),
            "grid": {
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_leaf_nodes": [15, 31],
                "clf__l2_regularization": [0.0, 1.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
    }
    if XGBClassifier is not None:
        specs["XGBoost"] = {
            "label": "XGBoost",
            "factory": lambda: XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                eval_metric="logloss",
                random_state=seed,
                n_jobs=1,
                verbosity=0,
            ),
            "grid": {
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.03, 0.1],
                "clf__scale_pos_weight": [1.0, 4.0],
            },
        }
    if LGBMClassifier is not None:
        specs["LightGBM"] = {
            "label": "LightGBM",
            "factory": lambda: LGBMClassifier(
                n_estimators=400,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=20,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            ),
            "grid": {
                "clf__num_leaves": [15, 31],
                "clf__learning_rate": [0.05, 0.1],
                "clf__scale_pos_weight": [1.0, 4.0],
            },
        }
    return specs
