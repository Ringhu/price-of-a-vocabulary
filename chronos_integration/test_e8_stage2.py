#!/usr/bin/env python3
"""Focused tests for the E-8 Stage-2 amendment and verdict."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from chronos_integration import run_e8_chronos as e8


class Stage2ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_path = e8.HERE / "e8_preregistered.yaml"
        cls.amendment_path = e8.HERE / "e8_stage2_amendment.yaml"
        cls.cfg = e8.read_yaml(cls.cfg_path)
        cls.amendment = e8.read_yaml(cls.amendment_path)

    def test_job_set_and_synthetic_confirmed_verdict(self) -> None:
        e8.validate_stage2_amendment(self.cfg_path, self.cfg, self.amendment)
        jobs = e8.all_stage2_jobs(self.amendment)
        self.assertEqual(len(jobs), 27)
        self.assertEqual(len({job["job_id"] for job in jobs}), 27)

        domains = {f"ETTh1/domain{i}": object() for i in range(7)}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            pd.DataFrame(jobs).to_csv(output / "stage2_jobs.csv", index=False)
            for job in jobs:
                job_output = output / "jobs" / job["job_id"]
                job_output.mkdir(parents=True)
                rows = []
                for cluster_id in domains:
                    crps = 0.9 if job["arm"] == "surgery_finetune" and job["V"] == 256 else 1.0
                    rows.append(
                        {
                            "job_id": job["job_id"],
                            "stage": 2,
                            "arm": job["arm"],
                            "V": job["V"],
                            "B": job["V"] - 3,
                            "seed": job["seed"],
                            "cluster_id": cluster_id,
                            "dataset": "ETTh1",
                            "domain": cluster_id.split("/", 1)[1],
                            "split": "dev",
                            "horizon": 1,
                            "n_eval_windows": 128,
                            "normalized_CRPS": crps,
                        }
                    )
                pd.DataFrame(rows).to_csv(job_output / "metrics.csv", index=False)
                (job_output / "DONE").write_text("COMPLETE\n", encoding="ascii")

            with mock.patch.object(e8, "load_domains", return_value=domains):
                verdict = e8.adjudicate_stage2(self.cfg, self.amendment, output)

            self.assertTrue(verdict["passed"])
            self.assertAlmostEqual(verdict["median_delta"], -0.1)
            self.assertEqual(verdict["n_clusters"], 7)
            self.assertEqual(len(pd.read_csv(output / "stage2_bootstrap_median_delta.csv")), 10000)


if __name__ == "__main__":
    unittest.main()
