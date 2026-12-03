#!/usr/bin/env python3
"""Unit tests for the P18 dual-vocab runner (no GPU, no chronos generation)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p18_factorial as p18
import run_e8_chronos as e8


# ---------------------------------------------------------------------------
# protocol + manifest
# ---------------------------------------------------------------------------


def test_protocol_validates():
    p18.validate_protocol(p18.load_protocol(p18.PROTOCOL_PATH))


def test_frozen_shas_are_pinned():
    proto = p18.load_protocol(p18.PROTOCOL_PATH)
    base = proto["base"]
    assert e8.sha256(p18.HERE / base["config_file"]) == base["config_sha256"]
    assert e8.sha256(p18.HERE / base["runner_file"]) == base["runner_sha256"]


def test_all_tasks_is_45():
    proto = p18.load_protocol(p18.PROTOCOL_PATH)
    frame = p18.all_tasks(proto)
    assert len(frame) == 45, f"expected 45, got {len(frame)}"
    assert frame["job_id"].is_unique
    by_pair = frame.groupby(["V_in", "V_out"]).size().to_dict()
    for V_in in [256, 1024, 4096]:
        for V_out in [256, 1024, 4096]:
            assert by_pair[(V_in, V_out)] == 5, by_pair
    seed_set = set(frame["seed"].unique().tolist())
    assert seed_set == {6501, 6502, 6503, 6504, 6505}, seed_set


def test_queue_ordering_frozen():
    proto = p18.load_protocol(p18.PROTOCOL_PATH)
    queue = p18.queue_ordered_tasks(p18.all_tasks(proto))
    triples = list(zip(queue["V_in"], queue["V_out"], queue["seed"]))
    for a, b in zip(triples, triples[1:]):
        assert a < b, f"queue not strictly increasing: {a} then {b}"
    assert triples[0] == (256, 256, 6501)
    assert triples[-1] == (4096, 4096, 6505)


def test_V_to_B_and_V_total_arithmetic():
    for V in [256, 1024, 4096]:
        assert p18.V_to_B(V) == V - p18.N_SPECIAL_TOKENS - 1
    # V_total = 2 + B_in + B_out
    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + B_in + B_out
    # Preflight cell (Vin=256, Vout=4096)
    B_in = p18.V_to_B(256)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + 253 + 4093


# ---------------------------------------------------------------------------
# segment id ranges + bidirectional mapping
# ---------------------------------------------------------------------------


def test_segment_ranges_disjoint_and_cover_v_total():
    for V_in in [256, 1024, 4096]:
        for V_out in [256, 1024, 4096]:
            B_in = p18.V_to_B(V_in)
            B_out = p18.V_to_B(V_out)
            in_start, in_end = p18.input_segment_range(B_in)
            out_start, out_end = p18.output_segment_range(B_in, B_out)
            V_total = p18.total_vocab_size(B_in, B_out)
            # PAD=0, EOS=1 sit below the input segment.
            assert in_start == 2
            assert in_end == 2 + B_in
            # Output segment starts right after input segment, no gap.
            assert out_start == in_end
            assert out_end == V_total
            # Ranges are disjoint (half-open).
            assert in_end == out_start
            assert out_end - in_start == B_in + B_out


def test_id_to_bin_bidirectional_input_segment():
    import torch

    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(256)
    tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
    # For every valid bin center on the input side, tokenize -> id -> decode.
    # The tokenizer's context_input_transform expects a shape (batch, length).
    centers = p18.bin_centers(B_in).numpy()
    values = torch.as_tensor(centers.reshape(1, -1), dtype=torch.float32)
    # Force scale = 1 by passing already-scaled data whose mean-abs equals 1.
    # We do this by making all centers unit-magnitude average, i.e. multiply so
    # that mean(|x|) = 1. Then the tokenizer's internal scale will divide by 1.
    unit_scale_factor = float(np.mean(np.abs(centers)))
    if unit_scale_factor <= 0:
        unit_scale_factor = 1.0
    values = values / unit_scale_factor
    token_ids, mask, scale = tok.context_input_transform(values)
    # scale should equal 1 up to float roundoff.
    assert abs(float(scale.item()) - 1.0) < 1e-4, float(scale.item())
    ids = token_ids.numpy().reshape(-1)
    # All must land in the input segment.
    assert np.all(ids >= tok.in_start) and np.all(ids < tok.in_end), ids
    # And the induced center indices must match the bucketize-then-clamp
    # semantics: for x < first midpoint -> index 0; for x >= last midpoint ->
    # index B-1; otherwise index i where midpoint[i-1] <= x < midpoint[i].
    recovered = ids - tok.in_start  # in [0, B_in)
    # Assemble reference via searchsorted with midpoints (open-right).
    centers_t = p18.bin_centers(B_in).numpy()
    midpoints = (centers_t[:-1] + centers_t[1:]) / 2.0
    scaled_flat = (centers / unit_scale_factor).reshape(-1)
    expected = np.searchsorted(midpoints, scaled_flat, side="right").astype(int)
    expected = np.clip(expected, 0, B_in - 1)
    assert np.array_equal(recovered, expected), (recovered[:5], expected[:5])


def test_input_quantization_ids_always_in_input_segment():
    import torch

    rng = np.random.default_rng(0)
    for V_in, V_out in [(256, 256), (256, 4096), (4096, 256), (1024, 1024)]:
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        # Big batch of random contexts (batch=4, length=128).
        raw = rng.normal(loc=0.0, scale=3.0, size=(4, 128)).astype(np.float32)
        ctx = torch.as_tensor(raw)
        token_ids, mask, scale = tok.context_input_transform(ctx)
        ids = token_ids.numpy().reshape(-1)
        assert np.all(ids >= tok.in_start), (V_in, V_out, ids.min())
        assert np.all(ids < tok.in_end), (V_in, V_out, ids.max())
        # And every id is strictly outside the output segment.
        assert np.all((ids < tok.out_start) | (ids >= tok.out_end)), (V_in, V_out, ids)


def test_label_ids_always_in_output_segment():
    import torch

    rng = np.random.default_rng(1)
    for V_in, V_out in [(256, 256), (256, 4096), (4096, 256), (1024, 1024)]:
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        raw_ctx = rng.normal(loc=0.0, scale=3.0, size=(4, 128)).astype(np.float32)
        raw_lbl = rng.normal(loc=0.0, scale=3.0, size=(4, 1)).astype(np.float32)
        ctx = torch.as_tensor(raw_ctx)
        lbl = torch.as_tensor(raw_lbl)
        _, _, scale = tok.context_input_transform(ctx)
        label_ids, label_mask = tok.label_input_transform(lbl, scale)
        ids = label_ids.numpy().reshape(-1)
        assert np.all(ids >= tok.out_start), (V_in, V_out, ids.min())
        assert np.all(ids < tok.out_end), (V_in, V_out, ids.max())
        # And every label id is strictly outside the input segment.
        assert np.all((ids < tok.in_start) | (ids >= tok.in_end)), (V_in, V_out, ids)


# ---------------------------------------------------------------------------
# bin-edge formula equivalence with chronos.MeanScaleUniformBins
# ---------------------------------------------------------------------------


def test_p18_bin_centers_and_boundaries_match_chronos_meanscaleuniformbins():
    """Per-value equality: for any single-segment B, p18.bin_centers / bin_boundaries
    must equal chronos.MeanScaleUniformBins(low=-15, high=15, config with n_tokens=B+n_special+1).
    """
    try:
        from chronos.chronos import MeanScaleUniformBins, ChronosConfig
    except Exception as exc:
        pytest.skip(f"chronos not importable in this environment: {exc}")

    for B in [253, 1021, 4093]:
        config = ChronosConfig(
            tokenizer_class="MeanScaleUniformBins",
            tokenizer_kwargs={"low_limit": -15.0, "high_limit": 15.0},
            context_length=128,
            prediction_length=1,
            n_tokens=int(B + p18.N_SPECIAL_TOKENS + 1),
            n_special_tokens=int(p18.N_SPECIAL_TOKENS),
            pad_token_id=int(p18.PAD_ID),
            eos_token_id=int(p18.EOS_ID),
            use_eos_token=True,
            model_type="seq2seq",
            num_samples=20,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
        )
        chronos_tok = MeanScaleUniformBins(-15.0, 15.0, config)
        p18_centers = p18.bin_centers(B).numpy()
        p18_boundaries = p18.bin_boundaries(B).numpy()
        # Chronos centers are torch tensors; convert.
        chronos_centers = chronos_tok.centers.numpy()
        chronos_boundaries = chronos_tok.boundaries.numpy()
        assert p18_centers.shape == chronos_centers.shape
        assert np.allclose(p18_centers, chronos_centers, atol=0, rtol=0), (
            p18_centers[:3], chronos_centers[:3]
        )
        assert p18_boundaries.shape == chronos_boundaries.shape
        assert np.allclose(p18_boundaries, chronos_boundaries, atol=0, rtol=0), (
            p18_boundaries[:3], chronos_boundaries[:3]
        )


# ---------------------------------------------------------------------------
# split_indices equivalence
# ---------------------------------------------------------------------------


def test_split_indices_match_frozen_e8_across_lengths():
    proto = p18.load_protocol(p18.PROTOCOL_PATH)
    base_cfg = p18.build_e8_compatible_base_cfg(proto)
    for length in [17420, 8760, 12345, 100, 3000]:
        train_end, dev_end = e8.split_indices(length, base_cfg)
        expected_train = math.floor(length * 0.6)
        expected_dev = expected_train + math.floor(length * 0.2)
        assert train_end == expected_train, (length, train_end, expected_train)
        assert dev_end == expected_dev, (length, dev_end, expected_dev)


# ---------------------------------------------------------------------------
# logits mask + softmax normalization on output segment only
# ---------------------------------------------------------------------------


def test_output_only_logits_processor_masks_correctly_and_softmax_normalizes():
    import torch

    try:
        import transformers  # noqa: F401
    except Exception as exc:
        pytest.skip(f"transformers not importable in this environment: {exc}")

    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(256)
    tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
    V_total = p18.total_vocab_size(B_in, B_out)
    processor = p18._output_only_logits_processor(tok.out_start, tok.out_end, p18.EOS_ID)
    # Random logits over V_total.
    torch.manual_seed(0)
    scores = torch.randn(4, V_total)
    masked = processor(input_ids=None, scores=scores.clone())
    # Positions outside [out_start, out_end) and != EOS must be -inf.
    for i in range(V_total):
        allowed = (tok.out_start <= i < tok.out_end) or (i == p18.EOS_ID)
        if allowed:
            assert torch.all(torch.isfinite(masked[:, i])), (i, masked[:, i])
        else:
            assert torch.all(torch.isinf(masked[:, i])), (i, masked[:, i])
    # Softmax of masked scores must sum to 1 over the vocab.
    probs = torch.softmax(masked, dim=-1)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), row_sums
    # And the probability mass must sit strictly on the output segment or EOS.
    out_mass = probs[:, tok.out_start:tok.out_end].sum(dim=-1) + probs[:, p18.EOS_ID]
    assert torch.allclose(out_mass, torch.ones_like(out_mass), atol=1e-6), out_mass


# ---------------------------------------------------------------------------
# diagonal cell: input and output segments are separate slots in the same table
# ---------------------------------------------------------------------------


def test_diagonal_cell_input_and_output_segments_are_disjoint():
    for V in [256, 1024, 4096]:
        B_in = p18.V_to_B(V)
        B_out = p18.V_to_B(V)
        in_start, in_end = p18.input_segment_range(B_in)
        out_start, out_end = p18.output_segment_range(B_in, B_out)
        assert in_end == out_start, (V, in_end, out_start)
        # Half-open ranges abut: in_end == out_start, and both ranges are non-empty.
        assert in_start < in_end <= out_start < out_end
        # Half-open ranges: no id belongs to both segments.
        assert not set(range(in_start, in_end)).intersection(set(range(out_start, out_end)))
        # Total size = n_special + B_in + B_out
        assert out_end == 2 + B_in + B_out


def test_diagonal_cell_center_arrays_are_independent_objects():
    """Even when V_in == V_out and B_in == B_out, the two center arrays are
    separate torch tensors; if either is modified, the other is not affected.
    """
    import torch

    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(1024)
    tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
    assert tok.centers_in.data_ptr() != tok.centers_out.data_ptr(), (
        "diagonal cell should still keep two independent center tensors"
    )
    assert tok.boundaries_in.data_ptr() != tok.boundaries_out.data_ptr()


# ---------------------------------------------------------------------------
# smoke: adjudicate with synthetic per-cell metrics matches the frozen bootstrap
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_reproducible():
    rng = np.random.default_rng(0)
    values = rng.uniform(size=32)
    lo_a, hi_a, boot_a = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    lo_b, hi_b, boot_b = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    assert np.array_equal(boot_a, boot_b)
    assert lo_a == lo_b and hi_a == hi_b


if __name__ == "__main__":
    import traceback

    tests = [
        test_protocol_validates,
        test_frozen_shas_are_pinned,
        test_all_tasks_is_45,
        test_queue_ordering_frozen,
        test_V_to_B_and_V_total_arithmetic,
        test_segment_ranges_disjoint_and_cover_v_total,
        test_id_to_bin_bidirectional_input_segment,
        test_input_quantization_ids_always_in_input_segment,
        test_label_ids_always_in_output_segment,
        test_p18_bin_centers_and_boundaries_match_chronos_meanscaleuniformbins,
        test_split_indices_match_frozen_e8_across_lengths,
        test_output_only_logits_processor_masks_correctly_and_softmax_normalizes,
        test_diagonal_cell_input_and_output_segments_are_disjoint,
        test_diagonal_cell_center_arrays_are_independent_objects,
        test_cluster_bootstrap_reproducible,
    ]
    failures = []
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except pytest.skip.Exception as exc:
            print(f"SKIP  {t.__name__}: {exc}")
        except Exception as exc:
            print(f"FAIL  {t.__name__}: {exc}")
            traceback.print_exc()
            failures.append(t.__name__)
    if failures:
        sys.exit(f"{len(failures)} test(s) failed: {failures}")
    print(f"all {len(tests)} tests processed")
