#!/usr/bin/env python3
"""Tests for the fixed E-9 GIFT-Eval protocol."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from chronos_integration import run_e9_gift_eval as e9


class E9ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = e9.DEFAULT_CONFIG
        cls.config = e9.read_yaml(cls.config_path)

    def test_frozen_protocol_validates(self) -> None:
        e9.validate_config(self.config_path, self.config)
        self.assertEqual(self.config["data"]["expected_full_test_configurations"], 97)
        self.assertEqual(self.config["configuration"]["expected_full_test_jobs"], 388)
        self.assertTrue(self.config["inference"]["cannot_reverse_e8_transfer_verdict"])

    def test_job_sets_are_mechanical_cartesian_products(self) -> None:
        configs = pd.DataFrame(
            {
                "configuration_index": np.arange(97),
                "dataset_config": [
                    *self.config["data"]["development_configurations"],
                    *[f"extra_{index}/H/short" for index in range(87)],
                ],
                "domain": ["test"] * 97,
                "num_variates": [1] * 97,
            }
        )
        with mock.patch.object(e9, "frozen_configurations", return_value=configs):
            validation = e9.enumerate_jobs(self.config, "validation")
            test = e9.enumerate_jobs(self.config, "test")
        self.assertEqual(len(validation), 40)
        self.assertEqual(len(test), 388)
        self.assertEqual(len({job["job_id"] for job in test}), 388)
        self.assertEqual(
            {(job["arm"], job["V"]) for job in test},
            {(arm, int(V)) for arm, V in self.config["configuration"]["arms"].items()},
        )

    def test_pretty_name_mapping_prefers_frequency_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "LOOP_SEATTLE" / "5T").mkdir(parents=True)
            name, term = e9.resolve_dataset_name("loop_seattle/5T/medium", root)
            self.assertEqual(name, "LOOP_SEATTLE/5T")
            self.assertEqual(term, "medium")

    def test_training_reservoir_is_deterministic_and_left_padded(self) -> None:
        class Dataset:
            training_dataset = [
                {"target": np.arange(20, dtype=np.float32)},
                {"target": np.arange(15, dtype=np.float32) + 100},
            ]

        config = {
            "training": {
                "context_length": 8,
                "train_fraction": 0.5,
                "maximum_window_reservoir_per_configuration": 100,
            }
        }
        left = e9.training_window_reservoir(Dataset(), config, seed=17)
        right = e9.training_window_reservoir(Dataset(), config, seed=17)
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])
        self.assertEqual(left[0].shape[1], 8)
        self.assertEqual(left[1].shape[1], 1)
        self.assertEqual(left[2]["n_sliding_windows"], 16)
        self.assertTrue(np.isnan(left[0]).any())


if __name__ == "__main__":
    unittest.main()
