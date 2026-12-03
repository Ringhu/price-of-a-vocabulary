#!/usr/bin/env python3
"""Unit tests for the P12 runner (no torch, no chronos, no GPU required)."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_e8_ext_family as p12

DOMAINS = [f"ETTh1/{c}" for c in ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]]


def load() -> tuple[dict, dict]:
    proto = p12.load_protocol(p12.PROTOCOL_PATH)
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    return proto, base_cfg


def test_protocol_validates():
    proto, base_cfg = load()
    p12.validate_protocol(proto, base_cfg)


def test_job_grid():
    proto, _ = load()
    jobs = p12.all_jobs(proto)
    assert len(jobs) == 50
    ids = [job["job_id"] for job in jobs]
    assert len(set(ids)) == 50
    families = {job["family"] for job in jobs}
    assert families == {"scratch", "surgery_finetune"}
    seeds = {job["seed"] for job in jobs}
    assert seeds == set(range(6201, 6206))


def test_bootstrap_ci_deterministic():
    values = np.array([-0.1, -0.12, -0.09, -0.11, -0.08, -0.13, -0.1])
    a = p12.bootstrap_ci(values, 10000, 918275, 0.95)
    b = p12.bootstrap_ci(values, 10000, 918275, 0.95)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[1] < 0.0


def test_eta_formula():
    assert math.ceil(50 / 7) * 100 + 600 == 1400


def build_synthetic_output(tmp: Path, scratch_pass: bool) -> tuple[dict, dict]:
    proto, base_cfg = load()
    jobs = p12.all_jobs(proto)
    pd.DataFrame(jobs).to_csv(tmp / "p12_jobs.csv", index=False)
    for job in jobs:
        family, V, seed = job["family"], int(job["V"]), int(job["seed"])
        if family == "scratch":
            base = (0.45 if scratch_pass else 0.55) if V == 1024 else 0.50
        else:
            base = 0.55 if V == 1024 else 0.50
        rows = []
        for i, domain in enumerate(DOMAINS):
            value = base * (1.0 + 0.002 * i) + (seed - 6201) * 1e-4
            rows.append(
                {
                    "job_id": job["job_id"], "family": family, "V": V, "B": V - 3,
                    "seed": seed, "cluster_id": domain,
                    "dataset": domain.split("/")[0], "domain": domain.split("/")[1],
                    "split": "test", "horizon": 1, "n_eval_windows": 3484,
                    "normalized_CRPS": value,
                }
            )
        job_dir = tmp / "jobs" / job["job_id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(job_dir / "metrics.csv", index=False)
        (job_dir / "DONE_PHASE2").write_text("COMPLETE\n", encoding="ascii")
    return proto, base_cfg


def test_adjudicate_primary_pass():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto, base_cfg = build_synthetic_output(tmp, scratch_pass=True)
        verdict = p12.adjudicate(proto, base_cfg, tmp)
    assert verdict["primary"]["family"] == "scratch"
    assert verdict["primary"]["status"] == "CONFIRMED"
    assert verdict["primary"]["ci95_median_delta"][1] < 0.0
    assert verdict["secondary"]["judgment_eligible"] is True
    assert verdict["secondary"]["status"] == "NOT_CONFIRMED"


def test_adjudicate_primary_fail_gates_secondary():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto, base_cfg = build_synthetic_output(tmp, scratch_pass=False)
        verdict = p12.adjudicate(proto, base_cfg, tmp)
    assert verdict["primary"]["status"] == "NOT_CONFIRMED"
    assert verdict["secondary"]["judgment_eligible"] is False
    assert verdict["secondary"]["status"] == "DESCRIPTIVE_ONLY"


def main() -> None:
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED {test.__name__}")
    print(f"ALL {len(tests)} P12 TESTS PASSED")


if __name__ == "__main__":
    main()
