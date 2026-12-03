#!/usr/bin/env python3
"""Semantic tests for the frozen E-9 completion postprocessor."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from tsrd_lab.experiments import summarize_e9_gift_eval as summary


class E9SummaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.arms = {
            "scratch": 1024,
            "original_checkpoint": 4096,
            "surgery_finetune": 1024,
            "reset_finetune": 256,
        }
        rows = []
        values = {
            "original_checkpoint": [1.0, 2.0, 4.0],
            "scratch": [1.1, 1.8, 5.0],
            "surgery_finetune": [0.9, 2.2, 4.4],
            "reset_finetune": [1.5, 3.0, 4.0],
        }
        for arm, arm_values in values.items():
            for index, value in enumerate(arm_values):
                rows.append(
                    {
                        "dataset_config": f"task-{index}",
                        "arm": arm,
                        "V": self.arms[arm],
                        summary.PRIMARY_METRIC: value,
                    }
                )
        self.metrics = pd.DataFrame(rows)

    def test_paired_relative_deltas_preserve_configuration_pairing(self) -> None:
        paired = summary.paired_relative_deltas(self.metrics, self.arms, 3)
        np.testing.assert_allclose(
            paired["scratch_relative_delta_vs_original"],
            np.array([0.1, -0.1, 0.25]),
            rtol=0.0,
            atol=1.0e-12,
        )

    def test_bootstrap_is_deterministic_and_uses_shared_task_draws(self) -> None:
        paired = summary.paired_relative_deltas(self.metrics, self.arms, 3)
        arms = ["scratch", "surgery_finetune", "reset_finetune"]
        left = summary.paired_task_bootstrap(paired, arms, 100, 96281)
        right = summary.paired_task_bootstrap(paired, arms, 100, 96281)
        pd.testing.assert_frame_equal(left, right)
        self.assertEqual(list(left.columns)[0], "replicate")
        self.assertEqual(len(left), 100)

    def test_incomplete_cartesian_product_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "row count is incomplete"):
            summary.paired_relative_deltas(self.metrics.iloc[:-1], self.arms, 3)

    def test_runner_all_nan_index_alignment_bug_is_strictly_classified(self) -> None:
        observed = summary.paired_relative_deltas(self.metrics, self.arms, 3)
        arms = ["scratch", "surgery_finetune", "reset_finetune"]
        runner = observed.copy()
        for arm in arms:
            runner[f"{arm}_relative_delta_vs_original"] = np.nan
        completion = {
            "median_relative_delta_vs_original": {arm: float("nan") for arm in arms}
        }

        result = summary.validate_runner_paired_summary(
            runner, observed, arms, completion
        )
        self.assertTrue(result["repair_applied"])
        self.assertIn("INDEX_ALIGNMENT_BUG", result["status"])

    def test_runner_partial_nan_summary_is_rejected(self) -> None:
        observed = summary.paired_relative_deltas(self.metrics, self.arms, 3)
        arms = ["scratch", "surgery_finetune", "reset_finetune"]
        runner = observed.copy()
        runner.loc[0, "scratch_relative_delta_vs_original"] = np.nan
        completion = {
            "median_relative_delta_vs_original": {arm: float("nan") for arm in arms}
        }
        with self.assertRaisesRegex(RuntimeError, "partially nonfinite"):
            summary.validate_runner_paired_summary(runner, observed, arms, completion)

    def test_nan_runner_artifacts_compare_by_structure(self) -> None:
        left = {"result": {"delta": float("nan")}, "jobs": 388}
        right = {"jobs": 388, "result": {"delta": float("nan")}}
        self.assertTrue(summary.json_equivalent_allowing_nan(left, right))

    def test_frozen_config_requests_paired_bootstrap(self) -> None:
        cfg = summary.read_yaml(summary.DEFAULT_CONFIG)
        self.assertTrue(cfg["inference"]["paired_task_bootstrap"])
        self.assertEqual(cfg["inference"]["bootstrap_replicates"], 10000)
        self.assertEqual(cfg["inference"]["bootstrap_seed"], 96281)

    def test_report_preserves_descriptive_classification_and_intervals(self) -> None:
        result = {
            "coverage": {"completed_jobs": 388, "expected_jobs": 388, "configurations": 97, "error_jobs": 0},
            "provenance": {
                "source_git_hashes": ["abc"],
                "gift_eval_code_revision": "code",
                "gift_eval_dataset_revision": "data",
            },
            "arm_summary": {
                arm: {"V": vocab, "median": 1.0, "mean": 1.1}
                for arm, vocab in self.arms.items()
            },
            "inference": {
                "relative_deltas_vs_original": {
                    arm: {
                        "median_relative_delta_vs_original": 0.1,
                        "mean_relative_delta_vs_original": 0.2,
                        "ci95_median_relative_delta_vs_original": [-0.1, 0.3],
                        "configurations_better_than_original": 10,
                        "configurations": 97,
                    }
                    for arm in ("scratch", "surgery_finetune", "reset_finetune")
                }
            },
            "H1_theory_aligned_subset": {"status": "AVAILABLE", "configurations": 2},
            "runner_summary_validation": {"repair_applied": False},
        }

        report = summary.render_report(result)
        self.assertIn("completed 388/388", report)
        self.assertIn("95% paired-task bootstrap CI `[-0.100000, +0.300000]`", report)
        self.assertIn("cannot reverse the frozen e8 transfer verdict", report)


if __name__ == "__main__":
    unittest.main()
