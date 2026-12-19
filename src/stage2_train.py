"""Stage 2: hyper-parameter search, model fitting and prediction export.

Protocol
--------
Strict chronological split:
    dev (first 64%)  -> 3-fold stratified CV for hyper-parameter selection
    cal (next 16%)   -> untouched model evaluation / calibration / conformal
    test (last 20%)  -> final evaluation only

Each model is a scikit-learn Pipeline (preprocessor + classifier).  The fitted
pipelines and their calibration/test predictions are written to results/.
"""

from __future__ import annotations

import os

# The execution sandbox blocks the named pipes used by joblib's loky/threading
# pools.  Single-threaded BLAS/OpenMP and n_jobs=1 keep training reproducible
# and runnable in this environment.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import MODELS, PREDICTIONS, SEED, TABLES, TARGET, ensure_dirs
from .data import (
    engineer_features,
    feature_columns,
    load_raw,
    make_pipeline,
    temporal_splits,
)
from .models import model_specs

SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "neg_log_loss": "neg_log_loss",
}


def main() -> None:
    ensure_dirs()
    raw = load_raw()
    df = engineer_features(raw, include_duration=False, engineered=True)
    splits = temporal_splits(df)

    feature_df = splits["dev"].drop(columns=[TARGET])
    num_cols, cat_cols = feature_columns(pd.concat([feature_df, splits["cal"].drop(columns=[TARGET]), splits["test"].drop(columns=[TARGET])]))
    print(f"Numeric ({len(num_cols)}): {num_cols}")
    print(f"Categorical ({len(cat_cols)}): {cat_cols}")

    X_dev, y_dev = splits["dev"][num_cols + cat_cols], splits["dev"][TARGET].to_numpy()
    X_cal, y_cal = splits["cal"][num_cols + cat_cols], splits["cal"][TARGET].to_numpy()
    X_test, y_test = splits["test"][num_cols + cat_cols], splits["test"][TARGET].to_numpy()

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    specs = model_specs()
    summary_rows = []
    for name, spec in specs.items():
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        pipe = make_pipeline(spec["factory"](), num_cols, cat_cols)
        gs = GridSearchCV(
            pipe,
            param_grid=spec["grid"],
            scoring=SCORING,
            refit="roc_auc",
            cv=cv,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        gs.fit(X_dev, y_dev)
        fit_time = time.time() - t0
        best = gs.best_estimator_
        best_idx = gs.best_index_
        cv_res = gs.cv_results_

        # Save all configurations for auditability.
        rows = []
        for i in range(len(cv_res["params"])):
            row = {k.replace("clf__", ""): v for k, v in cv_res["params"][i].items()}
            row.update(
                {
                    "mean_roc_auc": cv_res["mean_test_roc_auc"][i],
                    "std_roc_auc": cv_res["std_test_roc_auc"][i],
                    "mean_pr_auc": cv_res["mean_test_pr_auc"][i],
                    "std_pr_auc": cv_res["std_test_pr_auc"][i],
                    "mean_neg_log_loss": cv_res["mean_test_neg_log_loss"][i],
                    "std_neg_log_loss": cv_res["std_test_neg_log_loss"][i],
                }
            )
            rows.append(row)
        pd.DataFrame(rows).sort_values("mean_roc_auc", ascending=False).to_csv(
            TABLES / f"cv_results_{name}.csv", index=False
        )

        cal_p = best.predict_proba(X_cal)[:, 1]
        test_p = best.predict_proba(X_test)[:, 1]
        joblib.dump(best, MODELS / f"{name}.joblib")
        pd.DataFrame({"y": y_cal, "p": cal_p}).to_csv(
            PREDICTIONS / f"{name}_cal.csv", index=False
        )
        pd.DataFrame({"y": y_test, "p": test_p}).to_csv(
            PREDICTIONS / f"{name}_test.csv", index=False
        )

        summary_rows.append(
            {
                "model": name,
                "label": spec["label"],
                "best_params": json.dumps(
                    {k.replace("clf__", ""): (v if not isinstance(v, np.generic) else v.item()) for k, v in gs.best_params_.items()},
                    ensure_ascii=False,
                ),
                "cv_roc_auc_mean": float(cv_res["mean_test_roc_auc"][best_idx]),
                "cv_roc_auc_std": float(cv_res["std_test_roc_auc"][best_idx]),
                "cv_pr_auc_mean": float(cv_res["mean_test_pr_auc"][best_idx]),
                "cv_pr_auc_std": float(cv_res["std_test_pr_auc"][best_idx]),
                "cv_neg_log_loss_mean": float(cv_res["mean_test_neg_log_loss"][best_idx]),
                "cv_neg_log_loss_std": float(cv_res["std_test_neg_log_loss"][best_idx]),
                "fit_seconds": round(fit_time, 1),
                "n_configs": int(len(rows)),
            }
        )
        print(
            f"best={gs.best_params_} cv_auc={cv_res['mean_test_roc_auc'][best_idx]:.4f} "
            f"cv_pr_auc={cv_res['mean_test_pr_auc'][best_idx]:.4f} time={fit_time:.1f}s",
            flush=True,
        )

    summary = pd.DataFrame(summary_rows).sort_values("cv_roc_auc_mean", ascending=False)
    summary.to_csv(TABLES / "model_cv_summary.csv", index=False)
    pd.DataFrame({"n_features": [len(num_cols) + 0], "n_numeric": [len(num_cols)], "n_categorical": [len(cat_cols)]}).to_csv(
        TABLES / "feature_config.csv", index=False
    )
    print("\nSaved model summary:")
    print(summary[["model", "cv_roc_auc_mean", "cv_pr_auc_mean", "fit_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
