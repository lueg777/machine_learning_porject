"""Evaluation metrics, calibration, bootstrap inference and conformal helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-6


def clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def binary_metrics(y_true, p, threshold: float = 0.5) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    p = clip_prob(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def ece_mce(y_true, p, n_bins: int = 10, strategy: str = "uniform") -> tuple[float, float]:
    """Expected / maximum calibration error with equal-width or equal-count bins."""
    y = np.asarray(y_true).astype(float)
    p = clip_prob(p)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.digitize(p, edges[1:-1], right=False)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        bins = np.digitize(p, edges[1:-1], right=False)
    else:
        raise ValueError(strategy)
    ece = 0.0
    mce = 0.0
    for b in np.unique(bins):
        mask = bins == b
        if mask.sum() == 0:
            continue
        avg_p = p[mask].mean()
        avg_y = y[mask].mean()
        gap = abs(avg_y - avg_p)
        ece += mask.mean() * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def reliability_table(y_true, p, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y_true).astype(float)
    p = clip_prob(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.digitize(p, edges[1:-1], right=False)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        rows.append(
            {
                "bin": b,
                "low": float(edges[b]),
                "high": float(edges[b + 1]),
                "n": int(mask.sum()),
                "mean_pred": float(p[mask].mean()) if mask.any() else np.nan,
                "mean_true": float(y[mask].mean()) if mask.any() else np.nan,
            }
        )
    return rows


def bootstrap_ci(y_true, p, metric_fn, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Percentile bootstrap CI for a scalar metric."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            vals[b] = np.nan
            continue
        vals[b] = metric_fn(y[idx], p[idx])
    vals = vals[~np.isnan(vals)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(vals)), float(lo), float(hi)


def paired_bootstrap_diff(y_true, p_a, p_b, metric_fn, n_boot: int = 500, seed: int = 42, alpha: float = 0.05):
    """Percentile CI for metric(a) - metric(b) with paired resampling."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(p_a, dtype=float)
    b = np.asarray(p_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            diffs[i] = np.nan
            continue
        diffs[i] = metric_fn(y[idx], a[idx]) - metric_fn(y[idx], b[idx])
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(diffs)), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Conformal prediction helpers (split conformal, binary classification)
# ---------------------------------------------------------------------------
def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample split-conformal quantile with a mild conservative n+1 fix."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return 1.0
    return float(s[k - 1])


def lac_prediction_sets(p: np.ndarray, q: float) -> np.ndarray:
    """Binary LAC prediction sets, encoded as booleans [include_0, include_1]."""
    p = clip_prob(p)
    include_1 = (1.0 - p) <= q  # score for class 1
    include_0 = p <= q         # score for class 0 = 1 - p(0) = p(1)
    return np.column_stack([include_0, include_1])


def mondrian_quantiles(y_cal, p_cal, alpha: float) -> dict[int, float]:
    y = np.asarray(y_cal).astype(int)
    p = clip_prob(p_cal)
    scores = 1.0 - np.where(y == 1, p, 1.0 - p)
    return {c: conformal_quantile(scores[y == c], alpha) for c in (0, 1)}


def weighted_conformal_quantiles(scores_cal, weights_cal, weights_test, alpha: float) -> np.ndarray:
    """Weighted split-conformal quantile for each test point (Tibshirani et al., 2019).

    The test point contributes an extra point mass at +infinity with weight
    ``weights_test[j]``.  Returns one quantile per test point.
    """
    s = np.asarray(scores_cal, dtype=float)
    w = np.asarray(weights_cal, dtype=float)
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    w = w[order]
    w = np.clip(w, 1e-9, None)
    total = w.sum()
    cum = np.cumsum(w)
    level = (1.0 - alpha) * (total + np.asarray(weights_test, dtype=float))
    idx = np.searchsorted(cum, level, side="left")
    q = np.where(idx >= len(s), 1.0, s[np.clip(idx, 0, len(s) - 1)])
    return q


def crc_fnr_threshold(p_pos_cal: np.ndarray, alpha: float) -> float:
    """Largest threshold lambda with calibrated FNR risk <= alpha (CRC-style).

    Calls are made when p >= lambda.  Among calibration positives, the
    empirical false-negative rate is P(p < lambda | y=1).  We apply the finite
    sample correction n/(n+1) * R_hat + 1/(n+1) and return the largest lambda
    satisfying it.  This is the conservative CRC threshold for FNR.
    """
    p = np.sort(clip_prob(p_pos_cal))
    n = len(p)
    if n == 0:
        return 0.0
    # R_hat(lambda)=#(p < lambda)/n.  Require n/(n+1)*R_hat + 1/(n+1) <= alpha.
    allowed = np.floor(alpha * (n + 1) - 1.0)  # max number of missed positives
    allowed = int(max(0, min(n, allowed)))
    if allowed >= n:
        return 1.0
    # Threshold just above the largest value among the first (allowed+1) smallest
    # positives?  We want at most `allowed` calibration positives below lambda.
    # Values equal to lambda are NOT below (p < lambda), so lambda = p[allowed]
    # gives exactly `allowed` positives strictly below it.
    return float(p[allowed])
