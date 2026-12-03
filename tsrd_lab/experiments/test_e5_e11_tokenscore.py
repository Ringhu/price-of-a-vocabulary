#!/usr/bin/env python3
"""Focused semantic tests for the E-5/E-11 runner."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from tsrd_lab.experiments import run_e5_e11_tokenscore as runner
from tsrd_lab.tsrd import metrics


class E5E11ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = runner.DEFAULT_CONFIG
        cls.config = runner.read_yaml(cls.config_path)

    def test_frozen_threshold_and_fractions_validate(self) -> None:
        runner.validate_config(self.config_path, self.config)
        self.assertEqual(self.config["E5"]["numeric_threshold"], 0.05)
        self.assertEqual(self.config["E11"]["fractions_percent"], [1, 3, 10, 30, 100])

    def test_linear_time_crps_matches_reference_energy_form(self) -> None:
        centers = np.array([-2.0, -0.5, 1.0, 3.0])
        probabilities = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
        targets = np.array([0.25, -1.0])
        observed = runner.crps_per_point(centers, probabilities, targets)
        expected = np.array(
            [
                metrics.crps_discrete(centers, probability, target)
                for probability, target in zip(probabilities, targets)
            ]
        )
        np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1.0e-12)

    def test_n0_fit_recovers_exact_curve(self) -> None:
        n = np.array([100.0, 300.0, 1000.0, 3000.0, 10000.0])
        exponent = 1.0 / 3.0
        expected_n0 = 500.0
        B = 2.0 * (n + expected_n0) ** exponent
        frame = pd.DataFrame({"n_train": n, "oracle_B": B})
        fit = runner.fit_n0(frame, exponent)
        self.assertTrue(fit["optimizer_success"])
        self.assertAlmostEqual(fit["n0"], expected_n0, places=5)
        self.assertLess(fit["rmse_log_B"], 1.0e-10)

    def test_small_grid_produces_finite_tokenscore_terms(self) -> None:
        rng = np.random.default_rng(731)
        values = np.empty(700)
        values[0] = rng.normal()
        for index in range(1, len(values)):
            values[index] = 0.6 * values[index - 1] + rng.normal()
        result = runner.evaluate_B(values[:500], values[500:], 8, self.config)
        for key in ("raw_CRPS", "D_hat_out", "R_raw", "Psi_hat_n", "R_times_Psi"):
            self.assertTrue(np.isfinite(result[key]), key)
        self.assertGreater(result["raw_CRPS"], 0.0)
        self.assertGreaterEqual(result["Psi_hat_n"], 0.0)
        self.assertLessEqual(result["Psi_hat_n"], 1.0)


if __name__ == "__main__":
    unittest.main()
