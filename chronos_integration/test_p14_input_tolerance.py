"""CPU unit tests for run_p14_input_tolerance.

Covers only the deterministic building blocks that do not need a GPU or a
Chronos checkpoint: protocol validation, quantize/dequantize behaviour,
exact CRPS agreement with the O(NB) reference, deterministic channel
sampling (electricity/traffic), test-window cap subsampling, and
adjudication logic given synthesized metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e12_readout as e12
import run_p14_input_tolerance as p14


def _load_proto():
    proto = p14.load_protocol(p14.PROTOCOL_PATH)
    p14.validate_protocol(proto)
    return proto


def test_protocol_validates_and_covers_expected_grids():
    proto = _load_proto()
    assert proto["status"] == "preregistered_frozen_before_any_result"
    grid = [str(v) for v in proto["design"]["B_in_grid"]]
    assert grid == ["8", "16", "32", "64", "128", "256", "512", "1024", "native"]
    names = [d["name"] for d in proto["data"]["datasets"]]
    assert names == [
        "ETTh1", "ETTh2", "ETTm1", "ETTm2",
        "exchange_rate", "weather", "electricity", "traffic",
    ]


def test_quantize_dequantize_maps_to_bin_centers():
    B = 8
    x = np.linspace(-15.0, 15.0, 41)
    q = e12.quantize_dequantize(x, B)
    centers = e12.bin_centers(B)
    assert set(np.unique(q).tolist()).issubset(set(centers.tolist()))
    # out-of-range values are clipped to extreme centers
    assert q[0] == centers[0]
    assert q[-1] == centers[-1]


def test_crps_pmf_rows_matches_pairwise_reference():
    rng = np.random.default_rng(0)
    B = 32
    support = np.linspace(-2.0, 2.0, B)
    for _ in range(5):
        logits = rng.standard_normal(B)
        pmf = np.exp(logits - logits.max())
        pmf /= pmf.sum()
        target = float(rng.standard_normal())
        fast = float(e12.crps_pmf_rows(support, pmf[None, :], np.array([target]))[0])
        reference = e12.crps_pairwise_reference(support, pmf, target)
        assert abs(fast - reference) < 1e-8


def test_channel_sampling_deterministic_for_electricity_and_traffic():
    proto = _load_proto()
    elec_spec = next(d for d in proto["data"]["datasets"] if d["name"] == "electricity")
    traffic_spec = next(d for d in proto["data"]["datasets"] if d["name"] == "traffic")
    elec_channels = p14.resolve_channel_columns(proto, elec_spec)
    traffic_channels = p14.resolve_channel_columns(proto, traffic_spec)
    assert len(elec_channels) == 32
    assert len(traffic_channels) == 32
    # deterministic (call twice -> same output)
    assert elec_channels == p14.resolve_channel_columns(proto, elec_spec)
    assert traffic_channels == p14.resolve_channel_columns(proto, traffic_spec)
    # electricity uses 'col_<idx>' prefix from the CSV; traffic uses bare '<idx>'
    for name in elec_channels:
        assert name.startswith("col_")
    for name in traffic_channels:
        assert not name.startswith("col_")
    # indices must be sorted (as required by the protocol)
    elec_idx = [int(name[len("col_"):]) for name in elec_channels]
    traffic_idx = [int(name) for name in traffic_channels]
    assert elec_idx == sorted(elec_idx)
    assert traffic_idx == sorted(traffic_idx)


def test_channel_windows_cap_and_deterministic_indices():
    proto = _load_proto()
    proto_cap = int(proto["data"]["test_windows_per_channel_cap"])
    ctx = int(proto["data"]["context_length"])
    # fake series: long enough that test range exceeds cap
    values = np.arange(0, 50_000, dtype=np.float32)
    base_cfg = p14.base_e8_config(proto)
    windows = p14.channel_windows(proto, base_cfg, values)
    assert windows["n_windows_used"] == proto_cap
    assert windows["contexts"].shape == (proto_cap, ctx)
    # short series: fewer than cap windows -> use all
    short = values[:2000]
    windows_short = p14.channel_windows(proto, base_cfg, short)
    assert windows_short["n_windows_used"] == windows_short["n_windows_available"]
    # determinism: re-run gives identical endpoints
    windows2 = p14.channel_windows(proto, base_cfg, values)
    assert np.array_equal(windows["endpoint"], windows2["endpoint"])


def test_adjudication_uses_channel_bootstrap_and_correct_gates(tmp_path):
    proto = _load_proto()
    output = tmp_path
    tiny_short = p14._model_short("amazon/chronos-t5-tiny")
    # Build a synthetic tiny metrics table:
    # - ETTh1: plateau clearly < +5%, cliff clearly > +100% -> both CONFIRMED
    # - ETTh2: plateau ~ +20% (should FAIL), cliff clearly > +100% (CONFIRMED)
    rng = np.random.default_rng(0)
    rows = []
    b_in_grid = [str(v) for v in proto["design"]["B_in_grid"]]
    dataset_specs = [
        ("ETTh1", 7, 0.03, 1.20),   # plateau_worsen, cliff_worsen relative to native
        ("ETTh2", 7, 0.20, 1.20),
    ]
    for dataset, n_channels, plateau_worsen, cliff_worsen in dataset_specs:
        channels = [f"ch_{i}" for i in range(n_channels)]
        base_crps = 0.20 + 0.02 * rng.standard_normal(n_channels)
        for i, ch in enumerate(channels):
            for b_in in b_in_grid:
                if b_in == "native":
                    val = float(base_crps[i])
                elif b_in == "256":
                    val = float(base_crps[i] * (1.0 + plateau_worsen))
                elif b_in == "8":
                    val = float(base_crps[i] * (1.0 + cliff_worsen))
                else:
                    val = float(base_crps[i] * (1.0 + 0.05))  # filler
                rows.append({
                    "model": "amazon/chronos-t5-tiny",
                    "model_short": tiny_short,
                    "dataset": dataset,
                    "channel": ch,
                    "b_in": b_in,
                    "n_windows_available": 100,
                    "n_windows_used": 100,
                    "mean_CRPS_raw": val,
                    "train_channel_MAD": 1.0,
                    "normalized_CRPS": val,
                    "context_clip_fraction_after_quantization": 0.0,
                    "max_pmf_rowsum_abs_deviation": 0.0,
                    "wallclock_seconds": 0.0,
                    "device": "cpu",
                    "started_at_utc": "-",
                    "completed_at_utc": "-",
                    "source_git_hash": "-",
                    "protocol_sha256": "-",
                })
        d_dir = output / tiny_short / dataset
        d_dir.mkdir(parents=True, exist_ok=True)
        (pd.DataFrame([r for r in rows if r["dataset"] == dataset])
         .to_csv(d_dir / "metrics.csv", index=False))
    # Monkey-patch protocol to only include the two datasets we synthesized,
    # since adjudicate iterates all preregistered datasets.
    reduced = json.loads(json.dumps(proto))
    reduced["data"]["datasets"] = [
        d for d in reduced["data"]["datasets"] if d["name"] in {"ETTh1", "ETTh2"}
    ]
    verdict = p14.adjudicate(reduced, output)
    per = verdict["per_dataset"]
    assert per["ETTh1"]["plateau"]["status"] == "CONFIRMED"
    assert per["ETTh1"]["cliff"]["status"] == "CONFIRMED"
    assert per["ETTh2"]["plateau"]["status"] == "NOT_CONFIRMED"
    assert per["ETTh2"]["cliff"]["status"] == "CONFIRMED"


def test_prepare_context_native_is_identity():
    proto = _load_proto()  # ensures import path OK
    rng = np.random.default_rng(1)
    ctx = rng.standard_normal((4, 128)).astype(np.float32)
    scale = np.abs(ctx).mean(axis=1).astype(np.float64)
    scale[scale == 0] = 1.0
    out = p14._prepare_context(ctx, scale, "native")
    assert out.dtype == np.float32
    assert np.allclose(out, ctx)


def test_prepare_context_quantized_stays_within_range():
    proto = _load_proto()
    rng = np.random.default_rng(2)
    ctx = rng.standard_normal((4, 128)).astype(np.float32) * 3.0
    scale = np.abs(ctx).mean(axis=1).astype(np.float64)
    scale[scale == 0] = 1.0
    # for finite b_in, output scaled representation must fall on bucket centers
    out = p14._prepare_context(ctx, scale, "16")
    scaled_out = out.astype(np.float64) / scale[:, None]
    centers = e12.bin_centers(16)
    unique = np.unique(scaled_out)
    # tolerance accounts for float32 quantize->float64 divide-by-scale round-trip;
    # centers are exact in float64, the observed error is float32 rounding only.
    for u in unique:
        assert np.min(np.abs(centers - u)) < 1e-6
