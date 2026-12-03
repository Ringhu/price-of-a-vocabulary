#!/usr/bin/env python3
"""Tests for the fixed E-8 Stage-3 supplement protocol."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from chronos_integration import run_e8_chronos as e8


class Stage3ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg_path = e8.HERE / "e8_preregistered.yaml"
        cls.amendment_path = e8.HERE / "e8_stage2_amendment.yaml"
        cls.stage3_path = e8.HERE / "e8_stage3.yaml"
        cls.cfg = e8.read_yaml(cls.cfg_path)
        cls.amendment = e8.read_yaml(cls.amendment_path)
        cls.stage3 = e8.read_yaml(cls.stage3_path)

    @staticmethod
    def _metric_rows(job: dict, domains: dict[str, np.ndarray], split: str, crps: float) -> list[dict]:
        rows = []
        for cluster_id, values in domains.items():
            rows.append(
                {
                    "job_id": job["job_id"],
                    "stage": job["stage"],
                    "arm": job["arm"],
                    "V": job["V"],
                    "B": job["V"] - 3,
                    "seed": job["seed"],
                    "cluster_id": cluster_id,
                    "dataset": "ETTh1",
                    "domain": cluster_id.split("/", 1)[1],
                    "split": split,
                    "horizon": 1,
                    "n_eval_windows": 20 if split == "test" else 128,
                    "normalized_CRPS": crps,
                }
            )
        return rows

    def test_authorization_is_mechanical_and_precedes_test_results(self) -> None:
        e8.validate_stage3_spec(
            self.cfg_path,
            self.cfg,
            self.amendment_path,
            self.amendment,
            self.stage3_path,
            self.stage3,
        )
        jobs = e8.all_stage3_jobs(self.stage3)
        self.assertEqual(len(jobs), 20)
        self.assertEqual(len({job["job_id"] for job in jobs}), 20)

        domains = {f"ETTh1/domain{i}": np.arange(100, dtype=np.float32) for i in range(2)}
        stage2_jobs = e8.all_stage2_jobs(self.amendment)
        preferred = self.stage3["selection"]["winners"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            pd.DataFrame(stage2_jobs).to_csv(output / "stage2_jobs.csv", index=False)
            for job in stage2_jobs:
                job_output = output / "jobs" / job["job_id"]
                job_output.mkdir(parents=True)
                crps = 0.8 if int(preferred[job["arm"]]) == int(job["V"]) else 1.0
                pd.DataFrame(self._metric_rows(job, domains, "dev", crps)).to_csv(
                    job_output / "metrics.csv", index=False
                )
                (job_output / "DONE").write_text("COMPLETE\n", encoding="ascii")

            e8.authorize_stage3(
                self.cfg_path,
                self.cfg,
                self.amendment_path,
                self.amendment,
                self.stage3_path,
                self.stage3,
                output,
            )
            authorized = pd.read_csv(output / "stage3_jobs.csv")
            self.assertEqual(len(authorized), 20)
            self.assertEqual(
                dict(authorized.groupby("arm")["V"].first()),
                {arm: int(V) for arm, V in preferred.items()},
            )
            manifest = yaml.safe_load((output / "stage3_preregistration_manifest.yaml").read_text())
            self.assertEqual(manifest["status"], "PREREGISTERED_BEFORE_STAGE3_TEST_RESULTS")
            self.assertFalse(manifest["judgment_eligible"])

    def test_summary_is_descriptive_and_requires_full_test_coverage(self) -> None:
        domains = {f"ETTh1/domain{i}": np.arange(100, dtype=np.float32) for i in range(2)}
        jobs = e8.all_stage3_jobs(self.stage3)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            pd.DataFrame(jobs).to_csv(output / "stage3_jobs.csv", index=False)
            manifest = {"schema_version": 1, "status": "PREREGISTERED_BEFORE_STAGE3_TEST_RESULTS"}
            (output / "stage3_preregistration_manifest.yaml").write_text(
                yaml.safe_dump(manifest), encoding="utf-8"
            )
            for job in jobs:
                job_output = output / "jobs" / job["job_id"]
                job_output.mkdir(parents=True)
                crps = 0.9 if job["arm"] == "surgery_finetune" else 1.0
                pd.DataFrame(self._metric_rows(job, domains, "test", crps)).to_csv(
                    job_output / "metrics.csv", index=False
                )
                (job_output / "DONE").write_text("COMPLETE\n", encoding="ascii")

            def endpoints(values: np.ndarray, cfg: dict, split: str, limit: str) -> np.ndarray:
                self.assertEqual((split, limit), ("test", "all"))
                return np.arange(20)

            with mock.patch.object(e8, "load_domains", return_value=domains), mock.patch.object(
                e8, "evaluation_endpoints", side_effect=endpoints
            ):
                result = e8.summarize_stage3(self.cfg, self.stage3, output)

            self.assertEqual(result["status"], "COMPLETED_DESCRIPTIVE")
            self.assertFalse(result["judgment_eligible"])
            self.assertTrue(result["cannot_reverse_stage2_verdict"])
            self.assertAlmostEqual(result["surgery_vs_original_median_delta"], -0.1)


if __name__ == "__main__":
    unittest.main()
