#!/usr/bin/env python3
"""Focused tests for E-9 integration in the paper tables."""
from __future__ import annotations

import unittest

from tsrd_lab.experiments import rebuild_supplement_tables as rebuild


class Phase4BPaperTableE9Test(unittest.TestCase):
    def test_e9_rows_preserve_frozen_arm_order_and_intervals(self) -> None:
        e9 = {
            "inference": {
                "relative_deltas_vs_original": {
                    "scratch": {
                        "median_relative_delta_vs_original": 0.1,
                        "ci95_median_relative_delta_vs_original": [0.01, 0.2],
                    },
                    "surgery_finetune": {
                        "median_relative_delta_vs_original": -0.2,
                        "ci95_median_relative_delta_vs_original": [-0.3, -0.1],
                    },
                    "reset_finetune": {
                        "median_relative_delta_vs_original": 0.3,
                        "ci95_median_relative_delta_vs_original": [0.2, 0.4],
                    },
                }
            }
        }

        self.assertEqual(
            rebuild.e9_rows(e9),
            [
                ("External benchmark, scratch", 0.1, 0.01, 0.2),
                ("External benchmark, surgery", -0.2, -0.3, -0.1),
                ("External benchmark, reset", 0.3, 0.2, 0.4),
            ],
        )


if __name__ == "__main__":
    unittest.main()
