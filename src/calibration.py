"""Probability calibration and label/prior-shift adaptation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .metrics import clip_prob


def logit(p: np.ndarray) -> np.ndarray:
    p = clip_prob(p)
    return np.log(p / (1.0 - p))


def fit_calibrators(p_cal: np.ndarray, y_cal: np.ndarray) -> dict:
    """Fit Platt (logistic) and isotonic calibrators on held-out predictions."""
    logit_p = logit(p_cal).reshape(-1, 1)
    platt = LogisticRegression(C=1.0, max_iter=2000)
    platt.fit(logit_p, y_cal)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(clip_prob(p_cal), y_cal)
    return {"platt": platt, "isotonic": isotonic}


def apply_calibrator(calibrators: dict, name: str, p: np.ndarray) -> np.ndarray:
    if name == "platt":
        return calibrators["platt"].predict_proba(logit(p).reshape(-1, 1))[:, 1]
    if name == "isotonic":
        return calibrators["isotonic"].predict(clip_prob(p))
    if name == "raw":
        return clip_prob(p)
    raise KeyError(name)


def prior_adjust(p: np.ndarray, source_prior: float, target_prior: float) -> np.ndarray:
    """Shift a calibrated posterior from one class prior to another."""
    p = clip_prob(p)
    source_prior = float(np.clip(source_prior, 1e-6, 1 - 1e-6))
    target_prior = float(np.clip(target_prior, 1e-6, 1 - 1e-6))
    ratio = target_prior / source_prior
    num = ratio * p
    den = num + ((1.0 - target_prior) / (1.0 - source_prior)) * (1.0 - p)
    return clip_prob(num / den)


def em_label_shift(
    p: np.ndarray,
    source_prior: float,
    max_iter: int = 10_000,
    tol: float = 1e-12,
) -> dict:
    """EM estimate of the target prior under the label-shift assumption.

    The returned ``posterior`` is the source posterior adjusted to the
    estimated target prior.  ``history`` records the prior at each iteration
    so that instability/convergence to a boundary can be audited.
    """
    p = clip_prob(p)
    source_prior = float(np.clip(source_prior, 1e-6, 1 - 1e-6))
    prior = source_prior
    history = []
    for _ in range(max_iter):
        ratio = prior / source_prior
        num = ratio * p
        posterior = num / (num + ((1.0 - prior) / (1.0 - source_prior)) * (1.0 - p))
        new_prior = float(np.clip(posterior.mean(), 1e-6, 1 - 1e-6))
        history.append(new_prior)
        if abs(new_prior - prior) < tol:
            prior = new_prior
            break
        prior = new_prior
    posterior = prior_adjust(p, source_prior, prior)
    return {
        "source_prior": source_prior,
        "estimated_prior": prior,
        "iterations": len(history),
        "converged": len(history) < max_iter,
        "history": history,
        "posterior": posterior,
    }


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit y ~ a + b * logit(p); ideal calibration has a=0, b=1."""
    model = LogisticRegression(C=1e12, max_iter=2000)
    model.fit(logit(p).reshape(-1, 1), y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])
