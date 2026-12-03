#!/usr/bin/env python3
"""Local unit tests for the P15 runner (no torch, no chronos, no GPU)."""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_p15_replication as p15


def load() -> tuple[dict, dict]:
    proto = p15.load_protocol(p15.PROTOCOL_PATH)
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    return proto, base_cfg


def test_protocol_validates():
    proto, base_cfg = load()
    p15.validate_protocol(proto, base_cfg)


def test_channel_sort_determinism():
    cols = ["col_10", "col_2", "col_1", "col_11", "HUFL", "OT"]
    ordered = p15._channel_sort(cols)
    # numeric col_* come first sorted numerically, then non-numeric lex.
    assert ordered == ["col_1", "col_2", "col_10", "col_11", "HUFL", "OT"]


def test_dataset_sort_key_small_first():
    proto, _ = load()
    datasets = list(proto["datasets"]["target_full"])
    ordered = sorted(datasets, key=p15._dataset_sort_key)
    # exchange_rate is smallest; ETTh2 second; ETTm* last.
    assert ordered[0] == "exchange_rate"
    assert ordered[1] == "ETTh2"
    assert ordered[-1] == "ETTm2"
    assert ordered[-2] == "ETTm1"


def test_all_jobs_full_grid_when_all_present():
    proto, _ = load()
    jobs = p15.all_jobs(proto, proto["datasets"]["target_full"])
    # 7 datasets x 2 V x 5 seeds = 70
    assert len(jobs) == 70
    ids = [job["job_id"] for job in jobs]
    assert len(set(ids)) == 70
    datasets = {job["dataset"] for job in jobs}
    assert datasets == set(proto["datasets"]["target_full"])
    seeds = {job["seed"] for job in jobs}
    assert seeds == set(range(6301, 6306))
    Vs = {job["V"] for job in jobs}
    assert Vs == {1024, 4096}


def test_all_jobs_available_subset():
    proto, _ = load()
    jobs = p15.all_jobs(proto, ["ETTh2", "exchange_rate"])
    assert len(jobs) == 2 * 2 * 5  # 20
    # smallest-first ordering: exchange_rate first
    assert jobs[0]["dataset"] == "exchange_rate"
    assert jobs[-1]["dataset"] == "ETTh2"


def test_bootstrap_ci_deterministic_and_seed_locked():
    values = np.array([-0.1, -0.12, -0.09, -0.11, -0.08, -0.13, -0.10])
    a = p15.bootstrap_ci(values, 10000, 918278, 0.95)
    b = p15.bootstrap_ci(values, 10000, 918278, 0.95)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[1] < 0.0
    # different seed shifts the sampled indices, so the bootstrap
    # distribution should differ (compare full trajectories, not just the two
    # tail quantiles which can collide on this small discrete value set).
    c = p15.bootstrap_ci(values, 10000, 918275, 0.95)
    assert not np.array_equal(a[2], c[2])


def test_bootstrap_ci_ambiguous_case_upper_gt_zero():
    values = np.array([-0.02, +0.05, -0.03, +0.04, -0.01, +0.06, -0.02])
    _, upper, _ = p15.bootstrap_ci(values, 10000, 918278, 0.95)
    assert upper > 0.0


def test_subsample_channels_stable_across_calls():
    proto, _ = load()
    with tempfile.TemporaryDirectory() as raw:
        tmp_path = Path(raw)
        header = [f"col_{i}" for i in range(320)]
        fake_csv = tmp_path / "fake_electricity.csv"
        pd.DataFrame({c: [0.0] for c in header}).to_csv(fake_csv, index=False)
        p = copy.deepcopy(proto)
        p["dataset_spec"]["per_dataset"]["electricity"]["file"] = fake_csv.name
        p["dataset_spec"]["authoritative_root"] = str(tmp_path)
        a = p15.resolve_domain_columns(p, "electricity", fake_csv)
        b = p15.resolve_domain_columns(p, "electricity", fake_csv)
        assert a == b
        assert len(a) == 32
        # each entry is a valid header column
        assert set(a).issubset(header)
        # deterministic against a locked RNG seed: recompute independently
        rng = np.random.default_rng(424242)
        candidate = p15._channel_sort(header)
        expected_idx = rng.choice(len(candidate), size=32, replace=False)
        expected = p15._channel_sort([candidate[int(i)] for i in expected_idx])
        assert a == expected


def test_subsample_all_channels_for_ett_style():
    proto, _ = load()
    with tempfile.TemporaryDirectory() as raw:
        tmp_path = Path(raw)
        ett_cols = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
        fake_csv = tmp_path / "fake_ETTh2.csv"
        pd.DataFrame({c: [0.0] for c in ett_cols}).to_csv(fake_csv, index=False)
        cols = p15.resolve_domain_columns(proto, "ETTh2", fake_csv)
        assert cols == ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def test_build_dataset_cfg_sets_windows_cap():
    proto, base_cfg = load()
    # ETTh2 -> all
    p = copy.deepcopy(proto)
    # Point at a location on disk that does exist during unit-test (only used
    # to verify structure; we do not read CSV content in this test).
    p["dataset_spec"]["authoritative_root"] = str(HERE)
    p["dataset_spec"]["per_dataset"]["ETTh2"]["file"] = "run_e8_chronos.py"
    cfg = p15.build_dataset_cfg(p, base_cfg, "ETTh2")
    assert cfg["evaluation"]["stage3_test_windows_per_domain"] == "all"
    assert cfg["data"]["datasets"][0]["name"] == "ETTh2"
    assert cfg["data"]["datasets"][0]["domain_columns"] == [
        "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT",
    ]
    # electricity -> 1000. Because subsampling reads header from disk, use a
    # temporary CSV.
    import tempfile as _tf
    with _tf.TemporaryDirectory() as raw:
        tmp = Path(raw)
        header = [f"col_{i}" for i in range(320)]
        (tmp / "electricity.csv").write_text(",".join(header) + "\n0.0" + ",0.0" * (len(header) - 1) + "\n")
        q = copy.deepcopy(proto)
        q["dataset_spec"]["authoritative_root"] = str(tmp)
        cfg = p15.build_dataset_cfg(q, base_cfg, "electricity")
        assert cfg["evaluation"]["stage3_test_windows_per_domain"] == 1000
        assert len(cfg["data"]["datasets"][0]["domain_columns"]) == 32


def build_synthetic_output(tmp: Path, dataset_pass: dict[str, bool]) -> tuple[dict, dict]:
    """Populate a fake output tree with 10 jobs per dataset. If dataset_pass[d]
    is True, V=1024 is systematically better than V=4096 for that dataset;
    otherwise V=1024 is systematically worse."""
    proto, base_cfg = load()
    datasets = list(dataset_pass.keys())
    jobs = p15.all_jobs(proto, datasets)
    pd.DataFrame(jobs).to_csv(tmp / "p15_jobs.csv", index=False)
    for job in jobs:
        dataset, V, seed = job["dataset"], int(job["V"]), int(job["seed"])
        spec = proto["dataset_spec"]["per_dataset"][dataset]
        cols = spec.get("domain_columns_all") or [f"ch{i}" for i in range(int(spec["n_channels_used"]))]
        rows = []
        for i, ch in enumerate(cols):
            if dataset_pass[dataset]:
                base = 0.45 if V == 1024 else 0.50
            else:
                base = 0.55 if V == 1024 else 0.50
            value = base * (1.0 + 0.002 * i) + (seed - 6301) * 1e-4
            rows.append(
                {
                    "job_id": job["job_id"], "dataset": dataset, "family": "scratch",
                    "V": V, "B": V - 3, "seed": seed,
                    "cluster_id": f"{dataset}/{ch}",
                    "dataset_": dataset,
                    "domain": ch, "split": "test", "horizon": 1,
                    "n_eval_windows": 100, "normalized_CRPS": value,
                }
            )
        # collect_metrics checks column named "dataset" (from CSV) — the
        # existing frame already carries dataset, so we drop the helper.
        frame = pd.DataFrame(rows).drop(columns=["dataset_"])
        job_dir = tmp / "jobs" / job["job_id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(job_dir / "metrics.csv", index=False)
        (job_dir / "DONE_PHASE2").write_text("COMPLETE\n", encoding="ascii")
    return proto, base_cfg


def test_adjudicate_confirms_when_signal_present():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto, base_cfg = build_synthetic_output(tmp, {"ETTh2": True, "exchange_rate": True})
        verdict = p15.adjudicate(proto, base_cfg, tmp)
    for d in ["ETTh2", "exchange_rate"]:
        r = verdict["per_dataset"][d]
        assert r["status"] == "CONFIRMED", r
        assert r["ci95_median_delta"][1] < 0.0
    assert verdict["n_datasets_confirmed"] == 2
    assert verdict["n_datasets_not_confirmed"] == 0


def test_adjudicate_not_confirms_when_signal_reversed():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto, base_cfg = build_synthetic_output(tmp, {"ETTh2": False, "exchange_rate": True})
        verdict = p15.adjudicate(proto, base_cfg, tmp)
    assert verdict["per_dataset"]["ETTh2"]["status"] == "NOT_CONFIRMED"
    assert verdict["per_dataset"]["exchange_rate"]["status"] == "CONFIRMED"


def test_adjudicate_skips_incomplete_dataset():
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        # Build 10 jobs for ETTh2, 10 for exchange_rate, then delete one done
        # marker to simulate incompleteness.
        proto, base_cfg = build_synthetic_output(tmp, {"ETTh2": True, "exchange_rate": True})
        (tmp / "jobs" / "p15__ETTh2__scratch__V1024__seed6301" / "DONE_PHASE2").unlink()
        verdict = p15.adjudicate(proto, base_cfg, tmp)
    assert verdict["per_dataset"]["ETTh2"]["status"] == "SKIPPED_INCOMPLETE"
    assert verdict["per_dataset"]["exchange_rate"]["status"] == "CONFIRMED"


def main() -> None:
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED {test.__name__}")
    print(f"ALL {len(tests)} P15 TESTS PASSED")


if __name__ == "__main__":
    main()
