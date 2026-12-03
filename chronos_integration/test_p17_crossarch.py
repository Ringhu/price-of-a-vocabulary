#!/usr/bin/env python3
"""Unit tests for the P17 runner (no GPU, no chronos import).

Covers:
  1. Protocol validates (frozen SHAs match).
  2. quantize_dequantize / bin_boundaries / bin_centers / bin_index /
     clip_fraction are per-value identical to the frozen e12 implementations.
  3. split_indices reimplementation is per-value identical to the frozen
     e8 split_indices for every dataset length that appears in the P17
     protocol.
  4. Test-window endpoint selection is deterministic given identical inputs.
  5. pinball_loss matches a straightforward alternate implementation on
     hand-worked and random cases.
  6. compute_per_dataset_curve produces the expected median-across-channels
     rollup and relative worsening on a synthetic frame.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p17_crossarch as p17
import run_e12_readout as e12
import run_e8_chronos as e8


def test_protocol_validates():
    proto = p17.load_protocol(p17.PROTOCOL_PATH)
    p17.validate_protocol(proto)


def test_binning_matches_frozen_e12():
    for B in [8, 16, 32, 64, 128, 256, 512, 1024]:
        assert np.array_equal(p17.bin_boundaries(B), e12.bin_boundaries(B))
        assert np.array_equal(p17.bin_centers(B), e12.bin_centers(B))
    rng = np.random.default_rng(17)
    x = rng.uniform(-30.0, 30.0, size=5000)
    for B in [8, 32, 128, 512, 1024]:
        assert np.array_equal(p17.bin_index(x, B), e12.bin_index(x, B))
        assert np.array_equal(p17.quantize_dequantize(x, B), e12.quantize_dequantize(x, B))
    # boundary and out-of-range cases
    edge = np.array([-100.0, -15.0, -14.9, 0.0, 14.9, 15.0, 100.0])
    for B in [8, 128, 1024]:
        assert np.array_equal(p17.bin_index(edge, B), e12.bin_index(edge, B))
    # clip_fraction: p17 vs e12 on random arrays
    for _ in range(20):
        y = rng.normal(scale=8.0, size=1024)
        assert p17.clip_fraction(y) == e12.clip_fraction(y)


def test_split_indices_matches_frozen_e8():
    lengths = [17420, 17544, 26304, 52696, 69680, 7588]
    cfg = {"data": {"split": {"train": 0.6, "dev": 0.2, "test": 0.2}}}
    for length in lengths:
        want = e8.split_indices(length, cfg)
        got = p17.split_indices(length, 0.6, 0.2)
        assert want == got, (length, want, got)


def test_endpoint_selection_deterministic():
    values = np.arange(1000, dtype=np.float32)
    a, _ = p17.build_test_windows_for_channel(values, 128, 0.6, 0.2, cap=50)
    b, _ = p17.build_test_windows_for_channel(values, 128, 0.6, 0.2, cap=50)
    assert np.array_equal(a, b)
    assert len(a) == 50
    # first endpoint must be >= max(context_length, dev_end)
    train_end = int(math.floor(len(values) * 0.6))
    dev_end = train_end + int(math.floor(len(values) * 0.2))
    assert a[0] >= max(128, dev_end)
    assert a[-1] < len(values)


def test_apply_input_coarsening_native_identity_and_clip():
    rng = np.random.default_rng(3)
    ctx = rng.normal(scale=2.0, size=128).astype(np.float32)
    out, clip = p17.apply_input_coarsening(ctx, "native")
    assert np.array_equal(out.astype(np.float32), ctx)
    assert clip == 0.0
    # B_in=8: output should be quantize(scale) * scale
    out8, clip8 = p17.apply_input_coarsening(ctx, "8")
    scale = float(np.mean(np.abs(ctx.astype(np.float64))))
    if scale <= 0:
        scale = 1.0
    scaled = ctx.astype(np.float64) / scale
    expected = p17.quantize_dequantize(scaled, 8) * scale
    assert np.allclose(out8, expected)
    assert 0.0 <= clip8 <= 1.0


def test_pinball_loss_hand_worked_example():
    # median forecast; q=0.5 must have loss 0.5*|y - yhat|
    q_levels = np.array([0.5])
    preds = np.array([1.0])
    for tgt in [-2.0, 0.0, 3.0]:
        loss = p17.pinball_loss(q_levels, preds, tgt)
        assert abs(loss - 0.5 * abs(tgt - 1.0)) < 1e-12
    # asymmetric quantile: q=0.9, under-prediction penalized 0.9*(y - yhat) when y>yhat
    q_levels = np.array([0.9])
    preds = np.array([0.0])
    loss_up = p17.pinball_loss(q_levels, preds, 1.0)
    assert abs(loss_up - 0.9 * 1.0) < 1e-12
    loss_down = p17.pinball_loss(q_levels, preds, -1.0)
    # over-prediction penalized (1 - 0.9) * (yhat - y) = 0.1
    assert abs(loss_down - 0.1 * 1.0) < 1e-12


def test_pinball_loss_matches_naive_loop():
    rng = np.random.default_rng(11)
    Q = 21
    q_levels = np.sort(rng.uniform(0.01, 0.99, size=Q))
    preds = np.sort(rng.normal(scale=2.0, size=Q))
    tgt = float(rng.normal(scale=3.0))
    fast = p17.pinball_loss(q_levels, preds, tgt)
    losses = []
    for q, p in zip(q_levels, preds):
        diff = tgt - p
        losses.append(max(q * diff, (q - 1.0) * diff))
    slow = float(np.mean(losses))
    assert abs(fast - slow) < 1e-12


def test_pinball_loss_shape_check_raises():
    q_levels = np.array([0.1, 0.5, 0.9])
    preds = np.array([0.0, 1.0])  # wrong length
    try:
        p17.pinball_loss(q_levels, preds, 0.0)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_compute_per_dataset_curve():
    rows = []
    for model in ["chronos_bolt_small", "chronos_2"]:
        for dataset in ["ETTh1", "ETTh2"]:
            for channel in ["c0", "c1", "c2"]:
                for B_in in ["8", "64", "native"]:
                    mu = {"8": 0.6, "64": 0.4, "native": 0.3}[B_in]
                    for w in range(3):
                        rows.append({
                            "model_id": model, "dataset": dataset, "channel": channel,
                            "B_in": B_in, "endpoint": w, "normalized_pinball_loss": mu + 0.001 * w,
                            "clip_fraction_of_scaled_context": 0.0,
                        })
    per_window = pd.DataFrame(rows)
    curve = p17.compute_per_dataset_curve(per_window)
    for (model, dataset), block in curve.groupby(["model_id", "dataset"]):
        block = block.set_index("B_in")
        # median of channel means (channel means are each mu + 0.001 average)
        # relative worsening should agree
        native = block.loc["native", "median_normalized_pinball_across_channels"]
        assert abs(block.loc["native", "relative_worsening_vs_native_median"]) < 1e-12
        for B in ["8", "64"]:
            expected = (block.loc[B, "median_normalized_pinball_across_channels"] - native) / native
            assert abs(block.loc[B, "relative_worsening_vs_native_median"] - expected) < 1e-12
    # ensure curve has rows for both models, both datasets, all three B_in values
    assert len(curve) == 2 * 2 * 3


def main() -> None:
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED {test.__name__}")
    print(f"ALL {len(tests)} P17 TESTS PASSED")


if __name__ == "__main__":
    main()
