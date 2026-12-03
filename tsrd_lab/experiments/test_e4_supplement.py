#!/usr/bin/env python3
"""Semantic tests for the E-4 supplement runner."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from tsrd_lab.experiments import run_e4_supplement as runner


class E4SupplementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = runner.DEFAULT_CONFIG
        cls.config = runner.read_yaml(cls.config_path)

    def test_frozen_protocol_and_basis_rank(self) -> None:
        runner.validate_config(self.config_path, self.config)
        for family in ("fourier", "cubic_bspline"):
            for B in self.config["common"]["B_out"]:
                basis = runner.basis_matrix(family, int(B), 4)
                self.assertEqual(basis.shape, (4, int(B)))
                self.assertEqual(np.linalg.matrix_rank(basis.T), 4)

    def test_realizable_class_c_has_exact_declared_floor(self) -> None:
        pi, truth, centers = runner.class_c_truth(12, 16, "fourier", 4)
        self.assertAlmostEqual(float(pi.sum()), 1.0)
        np.testing.assert_allclose(truth.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-12)
        self.assertAlmostEqual(runner.weighted_w1(pi, truth, truth, centers), 0.0)

    def test_ar_oracles_have_registered_shapes_and_normalized_rows(self) -> None:
        for spec in self.config["misspecification"]["processes"]:
            if spec["name"] == "AR1":
                pi, truth, centers, diagnostics = runner.ar1_truth(spec, 8, 4.0)
                self.assertLess(diagnostics["raw_max_joint_row_error"], 1.0e-10)
            else:
                pi, truth, centers, diagnostics = runner.ar2_truth(spec, 8, 4.0)
                self.assertLess(diagnostics["raw_max_joint_row_error"], 5.0e-4)
            self.assertEqual(truth.shape, (len(pi), len(centers)))
            np.testing.assert_allclose(truth.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-10)
            self.assertAlmostEqual(float(pi.sum()), 1.0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch (envs/neural.txt)")
    def test_structured_fit_is_finite_for_both_legal_losses(self) -> None:
        pi, truth, centers = runner.class_c_truth(8, 8, "fourier", 4)
        for loss in self.config["common"]["losses"]:
            fitted, diagnostics = runner.fit_head(
                "C_fourier", loss, truth, pi, centers, self.config, population=True
            )
            self.assertTrue(np.all(np.isfinite(fitted)))
            np.testing.assert_allclose(fitted.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-10)
            self.assertTrue(np.isfinite(diagnostics["objective"]))
            self.assertLess(runner.weighted_w1(pi, fitted, truth, centers), 1.0e-4)


if __name__ == "__main__":
    unittest.main()
