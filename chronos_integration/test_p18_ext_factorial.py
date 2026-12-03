#!/usr/bin/env python3
"""Unit tests for the P18-ext dual-vocab runner (no GPU, no chronos generation).

All P18 semantic invariants are re-checked through the shared code path
(``run_p18_factorial``), plus P18-ext-specific tests that pin the ETTm1
seven-channel and traffic 32-channel selections and the 90-task manifest.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p18_ext_factorial as p18ext
import run_p18_factorial as p18
import run_e8_chronos as e8


# ---------------------------------------------------------------------------
# protocol + upstream SHA pinning
# ---------------------------------------------------------------------------


def test_protocol_validates():
    p18ext.validate_protocol(p18ext.load_protocol(p18ext.PROTOCOL_PATH))


def test_frozen_shas_are_pinned():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    base = proto["base"]
    assert e8.sha256(p18ext.HERE / base["config_file"]) == base["config_sha256"]
    assert e8.sha256(p18ext.HERE / base["runner_file"]) == base["runner_sha256"]
    assert e8.sha256(p18ext.HERE / base["p18_runner_file"]) == base["p18_runner_sha256"]
    assert e8.sha256(p18ext.HERE / base["p18_protocol_file"]) == base["p18_protocol_sha256"]
    assert e8.sha256(p18ext.HERE / base["p15_runner_file"]) == base["p15_runner_sha256"]


# ---------------------------------------------------------------------------
# manifest: 90 jobs = 2 datasets x 3 x 3 x 5
# ---------------------------------------------------------------------------


def test_all_tasks_is_90():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    frame = p18ext.all_tasks(proto)
    assert len(frame) == 90, f"expected 90, got {len(frame)}"
    assert frame["job_id"].is_unique
    for dataset in ["ETTm1", "traffic"]:
        sub = frame[frame["dataset"] == dataset]
        assert len(sub) == 45, (dataset, len(sub))
        by_pair = sub.groupby(["V_in", "V_out"]).size().to_dict()
        for V_in in [256, 1024, 4096]:
            for V_out in [256, 1024, 4096]:
                assert by_pair[(V_in, V_out)] == 5, (dataset, by_pair)
        seed_set = set(sub["seed"].unique().tolist())
        assert seed_set == {6501, 6502, 6503, 6504, 6505}, (dataset, seed_set)


def test_queue_ordering_frozen():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    queue = p18ext.queue_ordered_tasks(p18ext.all_tasks(proto))
    # ETTm1 block, then traffic block, each strictly increasing on (V_in, V_out, seed).
    first_traffic_idx = queue.index[queue["dataset"] == "traffic"].min()
    for i in range(first_traffic_idx):
        assert queue.loc[i, "dataset"] == "ETTm1", i
    for i in range(first_traffic_idx, len(queue)):
        assert queue.loc[i, "dataset"] == "traffic", i
    for offset in [0, first_traffic_idx]:
        block = queue.iloc[offset:offset + 45]
        triples = list(zip(block["V_in"], block["V_out"], block["seed"]))
        for a, b in zip(triples, triples[1:]):
            assert a < b, f"queue not strictly increasing within block: {a} then {b}"
        assert triples[0] == (256, 256, 6501)
        assert triples[-1] == (4096, 4096, 6505)


def test_V_to_B_and_V_total_arithmetic():
    # Shared with P18 -- values must be identical.
    for V in [256, 1024, 4096]:
        assert p18ext.p18.V_to_B(V) == V - p18.N_SPECIAL_TOKENS - 1
    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + B_in + B_out
    B_in = p18.V_to_B(256)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + 253 + 4093


# ---------------------------------------------------------------------------
# segment id ranges + bidirectional tokenizer mapping (delegated to P18 shared code)
# ---------------------------------------------------------------------------


def test_segment_ranges_disjoint_and_cover_v_total():
    for V_in in [256, 1024, 4096]:
        for V_out in [256, 1024, 4096]:
            B_in = p18.V_to_B(V_in)
            B_out = p18.V_to_B(V_out)
            in_start, in_end = p18.input_segment_range(B_in)
            out_start, out_end = p18.output_segment_range(B_in, B_out)
            V_total = p18.total_vocab_size(B_in, B_out)
            assert in_start == 2
            assert in_end == 2 + B_in
            assert out_start == in_end
            assert out_end == V_total
            assert in_end == out_start
            assert out_end - in_start == B_in + B_out


def test_input_quantization_ids_always_in_input_segment():
    import torch

    rng = np.random.default_rng(0)
    for V_in, V_out in [(256, 256), (256, 4096), (4096, 256), (1024, 1024)]:
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        raw = rng.normal(loc=0.0, scale=3.0, size=(4, 128)).astype(np.float32)
        ctx = torch.as_tensor(raw)
        token_ids, mask, scale = tok.context_input_transform(ctx)
        ids = token_ids.numpy().reshape(-1)
        assert np.all(ids >= tok.in_start), (V_in, V_out, ids.min())
        assert np.all(ids < tok.in_end), (V_in, V_out, ids.max())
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
        assert np.all((ids < tok.in_start) | (ids >= tok.in_end)), (V_in, V_out, ids)


# ---------------------------------------------------------------------------
# bin edges -- identical to Chronos MeanScaleUniformBins (shared P18 test)
# ---------------------------------------------------------------------------


def test_p18ext_bin_centers_and_boundaries_match_chronos():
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
        chronos_centers = chronos_tok.centers.numpy()
        chronos_boundaries = chronos_tok.boundaries.numpy()
        assert p18_centers.shape == chronos_centers.shape
        assert np.allclose(p18_centers, chronos_centers, atol=0, rtol=0)
        assert p18_boundaries.shape == chronos_boundaries.shape
        assert np.allclose(p18_boundaries, chronos_boundaries, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# split_indices equivalence (same as P18) -- runs on both datasets' cfgs
# ---------------------------------------------------------------------------


def test_split_indices_match_frozen_e8_across_lengths():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    for dataset_name in ["ETTm1", "traffic"]:
        base_cfg = p18ext.build_e8_compatible_base_cfg(proto, dataset_name)
        for length in [17420, 8760, 12345, 100, 3000]:
            train_end, dev_end = e8.split_indices(length, base_cfg)
            expected_train = math.floor(length * 0.6)
            expected_dev = expected_train + math.floor(length * 0.2)
            assert train_end == expected_train, (dataset_name, length, train_end, expected_train)
            assert dev_end == expected_dev, (dataset_name, length, dev_end, expected_dev)


# ---------------------------------------------------------------------------
# output-only logits processor (shared)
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
    torch.manual_seed(0)
    scores = torch.randn(4, V_total)
    masked = processor(input_ids=None, scores=scores.clone())
    for i in range(V_total):
        allowed = (tok.out_start <= i < tok.out_end) or (i == p18.EOS_ID)
        if allowed:
            assert torch.all(torch.isfinite(masked[:, i])), (i, masked[:, i])
        else:
            assert torch.all(torch.isinf(masked[:, i])), (i, masked[:, i])
    probs = torch.softmax(masked, dim=-1)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), row_sums
    out_mass = probs[:, tok.out_start:tok.out_end].sum(dim=-1) + probs[:, p18.EOS_ID]
    assert torch.allclose(out_mass, torch.ones_like(out_mass), atol=1e-6), out_mass


# ---------------------------------------------------------------------------
# diagonal cells (shared)
# ---------------------------------------------------------------------------


def test_diagonal_cell_input_and_output_segments_are_disjoint():
    for V in [256, 1024, 4096]:
        B_in = p18.V_to_B(V)
        B_out = p18.V_to_B(V)
        in_start, in_end = p18.input_segment_range(B_in)
        out_start, out_end = p18.output_segment_range(B_in, B_out)
        assert in_end == out_start, (V, in_end, out_start)
        assert in_start < in_end <= out_start < out_end
        assert not set(range(in_start, in_end)).intersection(set(range(out_start, out_end)))
        assert out_end == 2 + B_in + B_out


def test_diagonal_cell_center_arrays_are_independent_objects():
    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(1024)
    tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
    assert tok.centers_in.data_ptr() != tok.centers_out.data_ptr()
    assert tok.boundaries_in.data_ptr() != tok.boundaries_out.data_ptr()


# ---------------------------------------------------------------------------
# cluster bootstrap reproducibility (shared)
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_reproducible():
    rng = np.random.default_rng(0)
    values = rng.uniform(size=32)
    lo_a, hi_a, boot_a = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    lo_b, hi_b, boot_b = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    assert np.array_equal(boot_a, boot_b)
    assert lo_a == lo_b and hi_a == hi_b


# ---------------------------------------------------------------------------
# P18-ext specific: channel resolution
# ---------------------------------------------------------------------------


def test_ETTm1_channel_resolution_matches_preregistered_seven_channels():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    cols = p18ext.resolve_channels(proto, "ETTm1")
    assert cols == ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"], cols


def test_traffic_channel_resolution_matches_p15_golden_sample():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    cols = p18ext.resolve_channels(proto, "traffic")
    expected = [
        "12", "37", "55", "57", "70", "87", "93", "104", "107", "115",
        "201", "240", "257", "264", "275", "375", "394", "406", "449", "493",
        "560", "598", "608", "620", "622", "689", "721", "760", "765", "778",
        "812", "818",
    ]
    assert cols == expected, cols
    # And the length: 32 (frozen).
    assert len(cols) == 32
    # And the ordering: numeric-ascending as strings (the sort key).
    ints = [int(c) for c in cols]
    assert ints == sorted(ints), ints


def test_traffic_channel_selection_is_identical_to_direct_p15_call():
    """Belt-and-braces: even without the golden list, calling the P15 function
    directly must produce the same set (bit-identical, order-included)."""
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    from pathlib import Path as _Path
    csv_path = _Path(proto["data"]["authoritative_root"]) / "traffic.csv"
    if not csv_path.exists():
        pytest.skip(f"traffic CSV not present at {csv_path}")
    p15_proto = p18ext._p15_style_proto(proto, "traffic")
    p15_cols = p18ext.p15.resolve_domain_columns(p15_proto, "traffic", csv_path)
    ext_cols = p18ext.resolve_channels(proto, "traffic")
    assert p15_cols == ext_cols, (p15_cols[:5], ext_cols[:5])


# ---------------------------------------------------------------------------
# static GPU pinning + tmux name
# ---------------------------------------------------------------------------


def test_execution_static_pinning_ETTm1_gpu6_traffic_gpu7():
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    assign = dict(proto["execution"]["gpu_assignment_static"])
    assert assign == {"ETTm1": 6, "traffic": 7}, assign
    assert sorted(map(int, proto["execution"]["gpu_pool"])) == [6, 7]
    assert proto["execution"]["tmux_session"] == "p18-ext"


# ---------------------------------------------------------------------------
# smoke: preregister + list-queue produces 90 unique jobs on disk
# ---------------------------------------------------------------------------


def test_preregister_creates_manifest(tmp_path):
    proto = p18ext.load_protocol(p18ext.PROTOCOL_PATH)
    p18ext.preregister(proto, tmp_path)
    tasks = pd.read_csv(tmp_path / "p18ext_tasks.csv")
    queue = pd.read_csv(tmp_path / "p18ext_queue.csv")
    assert len(tasks) == 90
    assert len(queue) == 90
    assert set(tasks["dataset"]) == {"ETTm1", "traffic"}
    assert set(map(int, tasks["seed"])) == {6501, 6502, 6503, 6504, 6505}
    # Queue puts ETTm1 first (matches dataset_order).
    assert queue.iloc[0]["dataset"] == "ETTm1"
    assert queue.iloc[-1]["dataset"] == "traffic"
    # And every job_id is unique.
    assert tasks["job_id"].is_unique
    assert queue["job_id"].is_unique


if __name__ == "__main__":
    import traceback

    tests = [
        test_protocol_validates,
        test_frozen_shas_are_pinned,
        test_all_tasks_is_90,
        test_queue_ordering_frozen,
        test_V_to_B_and_V_total_arithmetic,
        test_segment_ranges_disjoint_and_cover_v_total,
        test_input_quantization_ids_always_in_input_segment,
        test_label_ids_always_in_output_segment,
        test_p18ext_bin_centers_and_boundaries_match_chronos,
        test_split_indices_match_frozen_e8_across_lengths,
        test_output_only_logits_processor_masks_correctly_and_softmax_normalizes,
        test_diagonal_cell_input_and_output_segments_are_disjoint,
        test_diagonal_cell_center_arrays_are_independent_objects,
        test_cluster_bootstrap_reproducible,
        test_ETTm1_channel_resolution_matches_preregistered_seven_channels,
        test_traffic_channel_resolution_matches_p15_golden_sample,
        test_traffic_channel_selection_is_identical_to_direct_p15_call,
        test_execution_static_pinning_ETTm1_gpu6_traffic_gpu7,
        test_preregister_creates_manifest,
    ]

    class _TmpPath:
        def __init__(self, root: Path):
            self.root = root
        def __truediv__(self, other):
            (self.root / other).parent.mkdir(parents=True, exist_ok=True)
            return self.root / other

    failures = []
    for t in tests:
        try:
            import tempfile
            if t is test_preregister_creates_manifest:
                with tempfile.TemporaryDirectory() as tmp:
                    t(Path(tmp))
            else:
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
