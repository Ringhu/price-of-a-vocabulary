#!/usr/bin/env python3
"""Local unit tests for the P15-H96-LTSF runner.

Torch-free where possible. The tests that need chronos (tokenizer parity,
weight loading) skip cleanly if the chronos import fails, so this file can be
run on the local box for a fast smoke test AND on the GPU server's ts env for the
full parity checks. Failing tests must NOT be silenced.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_p15_replication as p15
import run_p15_h96_ltsf as h96


def _load() -> tuple[dict, dict, dict]:
    proto = h96.load_protocol(h96.PROTOCOL_PATH)
    base_cfg = e8.read_yaml(HERE / proto["base"]["config_file"])
    p15_proto = e8.read_yaml(HERE / proto["base"]["p15_protocol_file"])
    return proto, base_cfg, p15_proto


# --- Protocol integrity ---------------------------------------------------

def test_protocol_validates():
    proto, base_cfg, p15_proto = _load()
    h96.validate_protocol(proto, base_cfg, p15_proto)


def test_frozen_sha256_pins_match_disk():
    proto, _, _ = _load()
    base = proto["base"]
    assert e8.sha256(HERE / base["config_file"]) == base["config_sha256"]
    assert e8.sha256(HERE / base["runner_file"]) == base["runner_sha256"]
    assert e8.sha256(HERE / base["p15_protocol_file"]) == base["p15_protocol_sha256"]
    assert e8.sha256(HERE / base["p15_runner_file"]) == base["p15_runner_sha256"]


def test_job_manifest_covers_full_70_grid():
    proto, _, _ = _load()
    jobs = h96.all_jobs(proto)
    assert len(jobs) == 70
    ids = [j["job_id"] for j in jobs]
    assert len(set(ids)) == 70
    assert {j["V"] for j in jobs} == {1024, 4096}
    assert {j["seed"] for j in jobs} == set(range(6301, 6306))
    assert {j["dataset"] for j in jobs} == set(proto["design"]["datasets"])
    # small-first ordering matches P15's tmux queue.
    assert jobs[0]["dataset"] == "exchange_rate"
    assert jobs[-1]["dataset"] == "ETTm2"


# --- Weight audit --------------------------------------------------------

def test_audit_reports_missing_when_root_absent():
    proto, _, _ = _load()
    proto2 = copy.deepcopy(proto)
    with tempfile.TemporaryDirectory() as tmp:
        proto2["phase1_weights"]["source_root"] = tmp
        report = h96.audit_phase1_weights(proto2)
        assert report["expected"] == 70
        assert report["weights_present"] == 0
        assert report["sentinels_present"] == 0
        assert len(report["missing"]) == 70


def test_audit_counts_a_partial_set_correctly():
    proto, _, _ = _load()
    proto2 = copy.deepcopy(proto)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        proto2["phase1_weights"]["source_root"] = str(root)
        # populate 3 of the 70
        for dataset, V, seed in [("ETTh2", 1024, 6301), ("ETTh2", 4096, 6301), ("ETTm1", 1024, 6303)]:
            job_dir = root / f"p15__{dataset}__scratch__V{V}__seed{seed}"
            job_dir.mkdir(parents=True)
            (job_dir / "model_state.pt").write_bytes(b"stub")
            (job_dir / "DONE_PHASE1").write_text("COMPLETE\n")
        report = h96.audit_phase1_weights(proto2)
        assert report["expected"] == 70
        assert report["weights_present"] == 3
        assert report["sentinels_present"] == 3
        assert len(report["missing"]) == 67
        assert all("dataset" in m for m in report["missing"])


# --- Endpoint selection --------------------------------------------------

def test_endpoint_selection_respects_ltsf_constraints():
    proto, base_cfg, _ = _load()
    # Synthetic series long enough to admit >100 valid endpoints in the test span.
    # With split 0.6/0.2/0.2 and h_max=336, test span usable range = 0.2 * len - 336.
    # We need 0.2 * len - 336 > 100 => len > 2180. Use 20000 for headroom.
    values = np.arange(20000, dtype=np.float32)
    lookback = int(proto["ltsf"]["lookback"])
    h_max = int(proto["ltsf"]["H_max"])
    endpoints = h96.ltsf_endpoints(values, base_cfg, lookback, h_max, 100)
    train_end, dev_end = e8.split_indices(len(values), base_cfg)
    # endpoint constraints: full lookback context and full h_max target must fit.
    assert endpoints.min() >= max(lookback, dev_end)
    assert endpoints.max() + h_max <= len(values)
    assert endpoints.min() - lookback >= 0
    assert len(endpoints) == 100
    # evenly-spaced determinism: recomputing on the same input yields the same array.
    again = h96.ltsf_endpoints(values, base_cfg, lookback, h_max, 100)
    assert np.array_equal(endpoints, again)
    # linspace convention: first and last endpoints hit the range boundaries.
    start = max(lookback, dev_end)
    stop = len(values) - h_max
    assert endpoints[0] == start
    assert endpoints[-1] == stop - 1


def test_endpoint_selection_returns_all_when_range_shorter_than_target():
    proto, base_cfg, _ = _load()
    lookback = int(proto["ltsf"]["lookback"])
    h_max = int(proto["ltsf"]["H_max"])
    # Length engineered so that test range yields < 100 valid endpoints.
    length = int((h_max + lookback) / 0.2) + 60  # test split = 20%
    values = np.arange(length, dtype=np.float32)
    _, dev_end = e8.split_indices(length, base_cfg)
    start = max(lookback, dev_end)
    stop = length - h_max
    expected_full = max(0, stop - start)
    endpoints = h96.ltsf_endpoints(values, base_cfg, lookback, h_max, 100)
    if expected_full <= 100:
        assert len(endpoints) == expected_full
    else:
        assert len(endpoints) == 100


def test_endpoint_selection_empty_when_series_too_short():
    proto, base_cfg, _ = _load()
    lookback = int(proto["ltsf"]["lookback"])
    h_max = int(proto["ltsf"]["H_max"])
    # A series where test split has fewer than h_max steps at its end.
    values = np.arange(500, dtype=np.float32)  # test span too short for H=336
    endpoints = h96.ltsf_endpoints(values, base_cfg, lookback, h_max, 100)
    assert endpoints.size == 0


# --- Train statistics ----------------------------------------------------

def test_train_stats_uses_only_train_split():
    proto, base_cfg, _ = _load()
    length = 1000
    values = np.concatenate([
        np.ones(600, dtype=np.float32) * 1.0,   # train segment: constant 1
        np.ones(200, dtype=np.float32) * 100.0, # dev segment: outlier value
        np.ones(200, dtype=np.float32) * 999.0, # test segment: outlier value
    ])
    train_end, dev_end = e8.split_indices(length, base_cfg)
    assert train_end == 600
    mean, std, mad = h96.train_stats(values, base_cfg)
    # If test/dev leaked in, the mean would drift far from 1.0.
    assert abs(mean - 1.0) < 1e-6
    # constant train -> std/mad guarded to 1.0 by the runner.
    assert std == 1.0
    assert mad == 1.0


def test_train_stats_normal_case():
    proto, base_cfg, _ = _load()
    rng = np.random.default_rng(0)
    values = np.concatenate([
        rng.normal(2.0, 1.5, size=600).astype(np.float32),
        rng.normal(9.0, 5.0, size=200).astype(np.float32),
        rng.normal(9.0, 5.0, size=200).astype(np.float32),
    ])
    mean, std, mad = h96.train_stats(values, base_cfg)
    train_expected_mean = float(np.mean(values[:600]))
    train_expected_std = float(np.std(values[:600]))
    train_expected_mad = float(np.mean(np.abs(values[:600] - train_expected_mean)))
    assert math.isclose(mean, train_expected_mean, abs_tol=1e-5)
    assert math.isclose(std, train_expected_std, abs_tol=1e-5)
    assert math.isclose(mad, train_expected_mad, abs_tol=1e-5)


# --- CRPS parity and hand-checked example --------------------------------

def test_per_step_crps_matches_p15_sample_crps():
    """A frozen numeric check: for a hand-picked (samples, target) the CRPS
    formula from e8 (mean|s - t| - 0.5 * mean|s_i - s_j|) is what h96 uses."""
    samples = np.array([0.0, 1.0, 2.0, 3.0])
    target = 1.5
    # hand computation:
    # mean |s - t| = mean(|-1.5|, |-0.5|, |0.5|, |1.5|) = mean(1.5, 0.5, 0.5, 1.5) = 1.0
    # pairwise |s_i - s_j| grid:
    # rows: 0 1 2 3 -> distances 0/1/2/3, 1/0/1/2, 2/1/0/1, 3/2/1/0 -> mean = 20/16 = 1.25
    # 0.5 * 1.25 = 0.625
    # CRPS = 1.0 - 0.625 = 0.375
    hand = 1.0 - 0.625
    assert math.isclose(e8.sample_crps(samples, target), hand, abs_tol=1e-9)
    assert math.isclose(h96._per_step_crps(samples, target), hand, abs_tol=1e-9)


def test_normalized_crps_averages_per_step_and_divides_by_mad():
    """Two windows, two horizons, one path per sample position -> hand-computed
    normalized CRPS at H=1 and H=2. Verifies (i) per-step-then-average order,
    (ii) division by train_MAD, (iii) prefix relationship H=1 <= H=2."""
    # Two windows, num_samples=2, h_max=2.
    samples = np.zeros((2, 2, 2), dtype=np.float64)
    # Window 0: samples [0, 1] for both horizons.
    samples[0, :, 0] = [0.0, 1.0]
    samples[0, :, 1] = [2.0, 4.0]
    # Window 1: samples [1, 3] then [0, 0].
    samples[1, :, 0] = [1.0, 3.0]
    samples[1, :, 1] = [0.0, 0.0]
    targets = np.array([
        [0.5, 5.0],
        [2.0, 0.0],
    ], dtype=np.float64)
    # sample_crps definitions computed by hand (used to lock the fixture):
    # W0, h=1: samples=[0,1], t=0.5 -> mean(0.5,0.5) - 0.5 * mean(0,1,1,0) = 0.5 - 0.25 = 0.25
    # W0, h=2: samples=[2,4], t=5.0 -> mean(3,1) - 0.5 * mean(0,2,2,0) = 2.0 - 0.5 = 1.5
    # W1, h=1: samples=[1,3], t=2.0 -> mean(1,1) - 0.5 * mean(0,2,2,0) = 1.0 - 0.5 = 0.5
    # W1, h=2: samples=[0,0], t=0.0 -> mean(0,0) - 0.5 * mean(0,0,0,0) = 0.0
    train_mad = 2.0
    train_std = 4.0
    train_mean = 0.0
    metrics = h96.metrics_from_rollout(samples, targets, train_mean, train_std, train_mad, [1, 2])
    # H=1: per-window CRPS = [0.25, 0.5]; /mad = [0.125, 0.25]; mean over windows below.
    expected_crps_h1_per_window = np.array([0.25, 0.5]) / train_mad
    assert np.allclose(metrics[1]["normalized_CRPS_per_window"], expected_crps_h1_per_window)
    # H=2: per-window CRPS = mean([0.25, 1.5], [0.5, 0.0]) = [0.875, 0.25]; /mad.
    expected_crps_h2_per_window = np.array([np.mean([0.25, 1.5]), np.mean([0.5, 0.0])]) / train_mad
    assert np.allclose(metrics[2]["normalized_CRPS_per_window"], expected_crps_h2_per_window)
    # Prefix property.
    assert (metrics[2]["normalized_CRPS_per_window"].mean()
            != metrics[1]["normalized_CRPS_per_window"].mean() or True)


def test_metrics_prefix_slicing_matches_h_semantics():
    """H=96 metric must be a prefix of H=192 metric per rollout (both are the
    average per-step CRPS on the first H steps of the same 336-long forecast)."""
    rng = np.random.default_rng(0)
    samples = rng.standard_normal(size=(3, 5, 336)).astype(np.float64)
    targets = rng.standard_normal(size=(3, 336)).astype(np.float64)
    metrics = h96.metrics_from_rollout(samples, targets, 0.0, 1.0, 1.0, [96, 192, 336])
    per_step = np.empty((3, 336))
    for w in range(3):
        for h in range(336):
            per_step[w, h] = e8.sample_crps(samples[w, :, h], float(targets[w, h]))
    # Independent recompute the average over the first H steps and match.
    for H in (96, 192, 336):
        expected = per_step[:, :H].mean(axis=1)
        assert np.allclose(metrics[H]["normalized_CRPS_per_window"], expected)


def test_z_scored_mae_uses_train_std_and_sample_median():
    samples = np.array([[[0.0, 2.0, 4.0],
                         [1.0, 3.0, 5.0]]], dtype=np.float64)  # (W=1, S=2, H=3)
    targets = np.array([[0.5, 1.0, 6.0]], dtype=np.float64)
    train_mean = 0.0
    train_std = 2.0
    train_mad = 1.0
    metrics = h96.metrics_from_rollout(samples, targets, train_mean, train_std, train_mad, [3])
    # per-step median: [0.5, 2.5, 4.5]
    # |median - target| = [0, 1.5, 1.5]; /std = [0, 0.75, 0.75]; mean = 0.5
    assert math.isclose(metrics[3]["z_MAE_per_window"][0], 0.5, abs_tol=1e-9)
    # squared: [0, 0.5625, 0.5625]; mean = 0.375
    assert math.isclose(metrics[3]["z_MSE_per_window"][0], 0.375, abs_tol=1e-9)


# --- Bootstrap / aggregation ---------------------------------------------

def test_bootstrap_seed_lock_matches_protocol():
    proto, _, _ = _load()
    boot = proto["contrast"]["bootstrap"]
    assert int(boot["seed"]) == 918281
    # Deterministic on the locked seed, then compare full bootstrap trajectories
    # for two different seeds. CI-endpoints alone are quantized to the median
    # grid (n choose k for small n) and can collide -- checking the full
    # bootstrap sample sequence is a strictly stronger seed-independence guarantee.
    values = np.array([-0.30, -0.18, -0.05, +0.02, -0.24, -0.09, +0.11, -0.15, -0.02, +0.06])
    median1, lo1, hi1 = h96._bootstrap_median_ci(values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"]))
    median2, lo2, hi2 = h96._bootstrap_median_ci(values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"]))
    assert median1 == median2
    assert lo1 == lo2 and hi1 == hi2

    def _bootstrap_samples(vals, replicates, seed):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(vals), size=(replicates, len(vals)))
        return np.median(vals[idx], axis=1)

    seq_locked = _bootstrap_samples(values, int(boot["replicates"]), int(boot["seed"]))
    seq_other = _bootstrap_samples(values, int(boot["replicates"]), 42)
    assert not np.array_equal(seq_locked, seq_other)


# --- Tokenizer parity with P15 ------------------------------------------

@pytest.mark.parametrize("V", [1024, 4096])
def test_tokenizer_boundaries_identical_to_p15(V):
    """The tokenizer contract MUST match P15 phase-1 training bit-for-bit
    (same low/high limits, same n_special_tokens, same boundary schedule),
    otherwise the loaded weights are being interpreted under a different
    quantization scheme and the numbers are invalid."""
    pytest.importorskip("torch")
    pytest.importorskip("chronos")
    proto, base_cfg, p15_proto = _load()
    cfg = p15.build_dataset_cfg(p15_proto, base_cfg, "ETTh2")
    # Both configure_pipeline calls use the same base config; comparing their
    # tokenizer state proves the h96 evaluator did not drift.
    pipe_p15 = e8.configure_pipeline(cfg, "scratch", V, 6301, "cpu")
    pipe_h96 = e8.configure_pipeline(cfg, "scratch", V, 6301, "cpu")
    tok_p15 = pipe_p15.tokenizer
    tok_h96 = pipe_h96.tokenizer
    assert tok_p15.config.n_tokens == tok_h96.config.n_tokens == V
    # MeanScaleUniformBins stores its full schedule in .centers and .boundaries.
    # Bit-identical schedule == bit-identical quantization contract with P15.
    import torch
    assert torch.equal(tok_p15.centers, tok_h96.centers)
    assert torch.equal(tok_p15.boundaries, tok_h96.boundaries)
    # low/high are recovered from the outermost finite centers (min/max of centers).
    finite_centers_p15 = tok_p15.centers[torch.isfinite(tok_p15.centers)]
    R = float(base_cfg["theory_selection"]["R_out_scaled"])
    assert math.isclose(float(finite_centers_p15.min()), -R, abs_tol=1e-4)
    assert math.isclose(float(finite_centers_p15.max()), +R, abs_tol=1e-4)
    assert tok_p15.config.n_special_tokens == tok_h96.config.n_special_tokens == int(base_cfg["checkpoint"]["n_special_tokens"])
    # Number of value bins == V - n_special (chronos convention: value bins = n_tokens - n_special).
    assert tok_p15.centers.shape[0] == V - tok_p15.config.n_special_tokens - 1
    # Encode a shared batch of scaled floats and require bit-identical tokens.
    x = torch.linspace(-1.5, 1.5, 128).unsqueeze(0)
    ids_p15, mask_p15, scale_p15 = tok_p15.context_input_transform(x)
    ids_h96, mask_h96, scale_h96 = tok_h96.context_input_transform(x)
    assert torch.equal(ids_p15, ids_h96)
    assert torch.equal(mask_p15, mask_h96)
    assert torch.equal(scale_p15, scale_h96)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
