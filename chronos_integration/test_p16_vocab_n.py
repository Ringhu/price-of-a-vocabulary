#!/usr/bin/env python3
"""Unit tests for the P16 runner (no torch, no chronos, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p16_vocab_n as p16


def test_protocol_validates():
    p16.validate_protocol(p16.load_protocol(p16.PROTOCOL_PATH))


def test_task_count_is_300_before_dataset_skips():
    proto = p16.load_protocol(p16.PROTOCOL_PATH)
    frame = p16.all_tasks(proto)
    assert len(frame) == 300, f"expected 300, got {len(frame)}"
    # 2 descriptive datasets * 90 + 6 judgment-only datasets * 20 = 300
    per_dataset = frame.groupby("dataset").size().to_dict()
    for name in ["ETTh1", "ETTm1"]:
        assert per_dataset[name] == 90, per_dataset
    for name in ["ETTh2", "ETTm2", "exchange_rate", "electricity", "weather", "traffic"]:
        assert per_dataset[name] == 20, per_dataset
    # judgment_unit column: on descriptive datasets exactly 20 rows are judgment
    # (V in {64,1024} x n_frac in {n1_16, n1_1} x 5 seeds = 20); on judgment-only
    # datasets every row is judgment.
    per_layer = frame.groupby(["layer", "judgment_unit"]).size().to_dict()
    assert per_layer[("descriptive_surface", True)] == 40
    assert per_layer[("descriptive_surface", False)] == 140
    assert per_layer[("judgment_only", True)] == 120
    assert ("judgment_only", False) not in per_layer


def test_queue_puts_judgment_first_then_descriptive():
    proto = p16.load_protocol(p16.PROTOCOL_PATH)
    queue = p16.queue_ordered_tasks(proto, p16.all_tasks(proto))
    # judgment_unit==True rows must all appear before any judgment_unit==False row
    first_false = queue.index[~queue["judgment_unit"]][0]
    last_true = queue.index[queue["judgment_unit"]][-1]
    assert last_true < first_false, (last_true, first_false)
    # first 160 rows are judgment (40 descriptive-dataset judgment + 120 judgment-only)
    assert int(queue["judgment_unit"].iloc[:160].sum()) == 160
    assert int(queue["judgment_unit"].iloc[160:].sum()) == 0


def test_subsample_is_deterministic_and_shared_across_V_and_seed():
    proto = p16.load_protocol(p16.PROTOCOL_PATH)
    pool_size = 7000
    for dataset_index in [0, 1, 4]:
        for n_code in [16, 4]:
            a = p16.subsample_train_pool_indices(proto, dataset_index, n_code, pool_size)
            b = p16.subsample_train_pool_indices(proto, dataset_index, n_code, pool_size)
            assert np.array_equal(a, b), "subsampling not deterministic"
            assert len(np.unique(a)) == len(a), "subsample has duplicates"
            assert np.all(np.diff(a) > 0), "subsample not sorted ascending"
            expected = max(1, pool_size // n_code)
            assert len(a) == expected, (len(a), expected)
    # Different dataset_index or n_code MUST produce different subsamples
    a = p16.subsample_train_pool_indices(proto, 0, 16, pool_size)
    b = p16.subsample_train_pool_indices(proto, 1, 16, pool_size)
    c = p16.subsample_train_pool_indices(proto, 0, 4, pool_size)
    assert not np.array_equal(a, b)
    # for n_code=4 vs n_code=16 the sizes differ so equality is trivially false;
    # confirm the prefix intersection is not identical to a
    common = np.intersect1d(a, c)
    # For any well-behaved RNG the two subsamples share nowhere near 100%
    assert len(common) < len(a) or len(common) < len(c)
    # n_code=1 must give the full sorted pool independent of dataset_index
    full_a = p16.subsample_train_pool_indices(proto, 0, 1, pool_size)
    full_b = p16.subsample_train_pool_indices(proto, 7, 1, pool_size)
    assert np.array_equal(full_a, np.arange(pool_size))
    assert np.array_equal(full_a, full_b)


def test_judgment_statistic_confirmed_branch():
    """Synthetic case where small-V advantage SHRINKS with more data.

    Delta at n_full ~ -0.02 (small-V still slightly better at large n) and
    delta at n_small ~ -0.20 (small-V much better at small n). Shrink =
    delta_full - delta_small ~ +0.18 with tight per-channel noise, so the
    bootstrap CI lower endpoint must strictly exceed zero.
    """
    rng = np.random.default_rng(11)
    delta_full = -0.02 + rng.normal(scale=0.005, size=32)
    delta_small = -0.20 + rng.normal(scale=0.005, size=32)
    stat = p16._judgment_statistic_from_channel_deltas(delta_full, delta_small)
    boot = p16._bootstrap_judgment_stat(delta_full, delta_small, replicates=10000, seed=918279)
    lower, upper = np.quantile(boot, [0.025, 0.975])
    assert stat > 0, stat
    assert lower > 0.0, (lower, upper)


def test_judgment_statistic_not_confirmed_branch():
    """Synthetic case where the shrink direction is absent (delta ~ same)."""
    rng = np.random.default_rng(11)
    # small-V advantage is *the same* at both n; shrink ~= 0 with wide noise
    delta_full = -0.10 + rng.normal(scale=0.02, size=32)
    delta_small = -0.10 + rng.normal(scale=0.02, size=32)
    stat = p16._judgment_statistic_from_channel_deltas(delta_full, delta_small)
    boot = p16._bootstrap_judgment_stat(delta_full, delta_small, replicates=10000, seed=918279)
    lower, upper = np.quantile(boot, [0.025, 0.975])
    # exact sign of stat is noise; the required behaviour is that the CI
    # spans zero.
    assert lower <= 0.0 <= upper, (lower, upper, stat)


def test_bootstrap_seed_reproducibility():
    rng = np.random.default_rng(0)
    delta_full = rng.normal(size=25)
    delta_small = rng.normal(size=25)
    a = p16._bootstrap_judgment_stat(delta_full, delta_small, replicates=5000, seed=918279)
    b = p16._bootstrap_judgment_stat(delta_full, delta_small, replicates=5000, seed=918279)
    assert np.array_equal(a, b)


def test_evaluation_endpoints_limit_and_all():
    values = np.arange(2000, dtype=np.float32)
    eps_all = p16.evaluation_endpoints_for_channel(values, 128, 0.6, 0.2, "all")
    assert len(eps_all) == 2000 - int(2000 * 0.8)
    eps_limited = p16.evaluation_endpoints_for_channel(values, 128, 0.6, 0.2, 1000)
    assert 0 < len(eps_limited) <= 1000
    # limited must be a subset of all, evenly spaced
    assert eps_limited[0] == eps_all[0]
    assert eps_limited[-1] == eps_all[-1]
    if len(eps_limited) == 1000:
        gaps = np.diff(eps_limited)
        assert gaps.max() - gaps.min() <= 1, gaps


def test_is_judgment_unit_only_at_V64_V1024_and_n_ends():
    assert p16.is_judgment_unit(64, 1)
    assert p16.is_judgment_unit(64, 16)
    assert p16.is_judgment_unit(1024, 1)
    assert p16.is_judgment_unit(1024, 16)
    assert not p16.is_judgment_unit(64, 4)
    assert not p16.is_judgment_unit(32, 1)
    assert not p16.is_judgment_unit(128, 16)
    assert not p16.is_judgment_unit(256, 1)
    assert not p16.is_judgment_unit(512, 16)


def test_job_id_uniqueness_and_naming():
    proto = p16.load_protocol(p16.PROTOCOL_PATH)
    frame = p16.all_tasks(proto)
    assert frame["job_id"].is_unique
    for job_id, V, label, seed, dataset in zip(
        frame["job_id"], frame["V"], frame["n_frac_label"], frame["seed"], frame["dataset"]
    ):
        assert job_id == f"p16__{dataset}__V{int(V)}__{label}__seed{int(seed)}", job_id


if __name__ == "__main__":
    import traceback
    tests = [
        test_protocol_validates,
        test_task_count_is_300_before_dataset_skips,
        test_queue_puts_judgment_first_then_descriptive,
        test_subsample_is_deterministic_and_shared_across_V_and_seed,
        test_judgment_statistic_confirmed_branch,
        test_judgment_statistic_not_confirmed_branch,
        test_bootstrap_seed_reproducibility,
        test_evaluation_endpoints_limit_and_all,
        test_is_judgment_unit_only_at_V64_V1024_and_n_ends,
        test_job_id_uniqueness_and_naming,
    ]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:
            print(f"FAIL  {t.__name__}: {exc}")
            traceback.print_exc()
            failures.append(t.__name__)
    if failures:
        sys.exit(f"{len(failures)} test(s) failed: {failures}")
    print(f"all {len(tests)} tests passed")
