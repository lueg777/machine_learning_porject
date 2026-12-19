"""Unit tests for metric/conformal helper functions."""

import unittest

import numpy as np

from src.calibration import em_label_shift, prior_adjust
from src.metrics import (
    conformal_quantile,
    crc_fnr_threshold,
    ece_mce,
    lac_prediction_sets,
    mondrian_quantiles,
)


class TestMetrics(unittest.TestCase):
    def test_ece_perfect_calibration_is_zero(self):
        p = np.full(100, 0.3)
        y = np.array([1] * 30 + [0] * 70)
        ece, mce = ece_mce(y, p, n_bins=10)
        self.assertAlmostEqual(ece, 0.0, places=8)
        self.assertAlmostEqual(mce, 0.0, places=8)

    def test_conformal_quantile_finite_sample(self):
        scores = np.arange(1, 10) / 10.0
        q = conformal_quantile(scores, alpha=0.1)
        self.assertEqual(q, 0.9)

    def test_lac_sets_include_high_probability_label(self):
        p = np.array([0.05, 0.95])
        sets = lac_prediction_sets(p, q=0.2)
        self.assertTrue(sets[0, 0])
        self.assertTrue(sets[1, 1])

    def test_mondrian_quantiles_have_both_classes(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        qs = mondrian_quantiles(y, p, alpha=0.5)
        self.assertEqual(set(qs), {0, 1})

    def test_prior_adjust_matches_bayes(self):
        p = np.array([0.2, 0.8])
        out = prior_adjust(p, source_prior=0.5, target_prior=0.5)
        np.testing.assert_allclose(out, p)

    def test_em_label_shift_recovers_prior_on_synthetic_data(self):
        rng = np.random.default_rng(0)
        source_prior = 0.2
        target_prior = 0.5
        n = 100_000
        # Target sample: class-conditional x distributions are unchanged, only
        # the class prior moves from 0.2 to 0.5.  Scores are the source
        # posterior, which is what EM is given at deployment.
        y_target = rng.random(n) < target_prior
        x = rng.normal(loc=y_target.astype(float), scale=0.5)
        f1 = np.exp(-0.5 * ((x - 1.0) / 0.5) ** 2)
        f0 = np.exp(-0.5 * (x / 0.5) ** 2)
        p_source = (source_prior * f1) / (source_prior * f1 + (1 - source_prior) * f0)
        res = em_label_shift(p_source, source_prior)
        self.assertAlmostEqual(res["estimated_prior"], target_prior, delta=0.03)

    def test_crc_threshold_controls_empirical_fnr(self):
        rng = np.random.default_rng(1)
        p_pos = rng.random(500)
        alpha = 0.1
        lam = crc_fnr_threshold(p_pos, alpha)
        # By construction at most floor(alpha*(n+1)-1) calibration positives are
        # strictly below lambda.
        self.assertLessEqual(int((p_pos < lam).sum()), int(np.floor(alpha * 501 - 1)))


if __name__ == "__main__":
    unittest.main()
