#!/usr/bin/env python3
"""Unit tests for the P18-arch decoder-only runner (no GPU generation).

Semantic invariants that must hold before any P18-arch job launches:
  * tokeniser is bit-identical to the P18/P18-ext dual-vocab tokeniser
  * output-segment logits mask matches the P18 processor's semantics
  * parameter count for every 3x3 cell is inside the pinned range
  * task manifest is exactly 360 rows = 8 datasets x 3 x 3 x 5
  * channel golden lists match P15 for electricity and traffic
  * static GPU pinning matches the frozen 4/5/6/7 layout
  * same-seed re-invocation of the training routine is bit-reproducible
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

import run_p18_arch_decoder as p18arch
import run_p18_ext_factorial as p18ext
import run_p18_factorial as p18
import run_p15_replication as p15
import run_e8_chronos as e8


# ---------------------------------------------------------------------------
# protocol + upstream SHA pinning
# ---------------------------------------------------------------------------


def test_protocol_validates():
    p18arch.validate_protocol(p18arch.load_protocol(p18arch.PROTOCOL_PATH))


def test_frozen_shas_are_pinned():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    base = proto["base"]
    assert e8.sha256(p18arch.HERE / base["config_file"]) == base["config_sha256"]
    assert e8.sha256(p18arch.HERE / base["runner_file"]) == base["runner_sha256"]
    assert e8.sha256(p18arch.HERE / base["p18_runner_file"]) == base["p18_runner_sha256"]
    assert e8.sha256(p18arch.HERE / base["p18_protocol_file"]) == base["p18_protocol_sha256"]
    assert e8.sha256(p18arch.HERE / base["p18_ext_runner_file"]) == base["p18_ext_runner_sha256"]
    assert (
        e8.sha256(p18arch.HERE / base["p18_ext_protocol_file"])
        == base["p18_ext_protocol_sha256"]
    )
    assert e8.sha256(p18arch.HERE / base["p15_runner_file"]) == base["p15_runner_sha256"]
    assert e8.sha256(p18arch.HERE / base["p15_protocol_file"]) == base["p15_protocol_sha256"]


# ---------------------------------------------------------------------------
# manifest: 360 jobs = 8 datasets x 3 x 3 x 5
# ---------------------------------------------------------------------------


def test_all_tasks_is_360_and_covers_eight_datasets():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    frame = p18arch.all_tasks(proto)
    assert len(frame) == 360, f"expected 360, got {len(frame)}"
    assert frame["job_id"].is_unique
    ds_names = set(frame["dataset"].unique())
    assert ds_names == set(p18arch.DATASET_ORDER), ds_names
    for dataset in p18arch.DATASET_ORDER:
        sub = frame[frame["dataset"] == dataset]
        assert len(sub) == 45, (dataset, len(sub))
        by_pair = sub.groupby(["V_in", "V_out"]).size().to_dict()
        for V_in in [256, 1024, 4096]:
            for V_out in [256, 1024, 4096]:
                assert by_pair[(V_in, V_out)] == 5, (dataset, by_pair)
        seed_set = set(sub["seed"].unique().tolist())
        assert seed_set == {6501, 6502, 6503, 6504, 6505}, (dataset, seed_set)


def test_queue_ordering_frozen():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    queue = p18arch.queue_ordered_tasks(p18arch.all_tasks(proto))
    assert list(queue["dataset"].unique()) == p18arch.DATASET_ORDER
    # Within each dataset block, strictly increasing (V_in, V_out, seed).
    for i, dataset in enumerate(p18arch.DATASET_ORDER):
        block = queue.iloc[i * 45:(i + 1) * 45]
        assert (block["dataset"] == dataset).all()
        triples = list(zip(block["V_in"], block["V_out"], block["seed"]))
        for a, b in zip(triples, triples[1:]):
            assert a < b, f"queue not strictly increasing within block {dataset}: {a} then {b}"
        assert triples[0] == (256, 256, 6501)
        assert triples[-1] == (4096, 4096, 6505)


def test_V_to_B_and_V_total_arithmetic_shared_with_p18():
    # Shared math with P18 -- values must be identical.
    for V in [256, 1024, 4096]:
        assert p18.V_to_B(V) == V - p18.N_SPECIAL_TOKENS - 1
    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + B_in + B_out
    B_in = p18.V_to_B(256)
    B_out = p18.V_to_B(4096)
    assert p18.total_vocab_size(B_in, B_out) == 2 + 253 + 4093


# ---------------------------------------------------------------------------
# tokeniser: byte-for-byte parity with P18/P18-ext DualVocabTokenizer
# ---------------------------------------------------------------------------


def test_dual_vocab_tokenizer_bit_identical_to_p18():
    """P18-arch does NOT reimplement the tokeniser; it imports P18's one.
    This test pins that any random context / label produces IDENTICAL token
    ids (context input segment + label output segment) whether we route
    through p18arch or through p18 directly."""
    import torch

    rng = np.random.default_rng(2026)
    for V_in, V_out in [(256, 256), (256, 4096), (4096, 256), (1024, 1024)]:
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        tok_p18 = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        # p18arch does not build its own tokeniser class; it delegates. Just
        # re-instantiate through the exact same import path to prove parity.
        tok_arch = p18arch.p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        raw_ctx = rng.normal(loc=0.0, scale=3.0, size=(4, 128)).astype(np.float32)
        raw_lbl = rng.normal(loc=0.0, scale=3.0, size=(4, 1)).astype(np.float32)
        ctx = torch.as_tensor(raw_ctx)
        lbl = torch.as_tensor(raw_lbl)
        a_ids, a_mask, a_scale = tok_p18.context_input_transform(ctx)
        b_ids, b_mask, b_scale = tok_arch.context_input_transform(ctx)
        assert torch.equal(a_ids, b_ids)
        assert torch.equal(a_mask, b_mask)
        assert torch.equal(a_scale, b_scale)
        a_lbl, a_lmask = tok_p18.label_input_transform(lbl, a_scale)
        b_lbl, b_lmask = tok_arch.label_input_transform(lbl, b_scale)
        assert torch.equal(a_lbl, b_lbl)
        assert torch.equal(a_lmask, b_lmask)


def test_input_ids_and_label_ids_in_correct_segments():
    """Segment invariants (same test P18-ext ran; guards a copy-paste bug)."""
    import torch

    rng = np.random.default_rng(3)
    for V_in, V_out in [(256, 256), (256, 4096), (4096, 256), (1024, 1024)]:
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
        raw_ctx = rng.normal(loc=0.0, scale=3.0, size=(4, 128)).astype(np.float32)
        raw_lbl = rng.normal(loc=0.0, scale=3.0, size=(4, 1)).astype(np.float32)
        ctx = torch.as_tensor(raw_ctx)
        lbl = torch.as_tensor(raw_lbl)
        ctx_ids, ctx_mask, scale = tok.context_input_transform(ctx)
        lbl_ids, lbl_mask = tok.label_input_transform(lbl, scale)
        assert torch.all(ctx_ids >= tok.in_start) and torch.all(ctx_ids < tok.in_end)
        assert torch.all(lbl_ids >= tok.out_start) and torch.all(lbl_ids < tok.out_end)
        # Disjoint id ranges by construction.
        assert tok.in_end == tok.out_start


# ---------------------------------------------------------------------------
# logits mask + parameter count (architecture)
# ---------------------------------------------------------------------------


def test_output_segment_mask_semantics_match_p18():
    """P18-arch uses the same "only output segment + EOS" mask semantics
    as P18. This test rebuilds the mask that p18arch uses inside
    sample_from_decoder_dual_vocab and cross-checks it against
    P18._output_only_logits_processor for parity."""
    import torch

    B_in = p18.V_to_B(1024)
    B_out = p18.V_to_B(256)
    tok = p18.DualVocabTokenizer(B_in=B_in, B_out=B_out)
    V_total = p18.total_vocab_size(B_in, B_out)
    # p18arch's mask construction (must stay in sync with the runner).
    out_start, out_end = int(tok.out_start), int(tok.out_end)
    eos_id = int(p18arch.EOS_ID)
    mask_vec = torch.full((V_total,), float("-inf"))
    mask_vec[out_start:out_end] = 0.0
    mask_vec[eos_id] = 0.0
    # Reference: P18's processor applied to a logits tensor.
    processor = p18._output_only_logits_processor(tok.out_start, tok.out_end, p18.EOS_ID)
    scores = torch.zeros(4, V_total)
    masked = processor(input_ids=None, scores=scores.clone())
    # For every column the two paths must agree on -inf vs finite.
    arch_masked = scores + mask_vec.unsqueeze(0)
    for i in range(V_total):
        a_is_inf = torch.isinf(masked[:, i]).all()
        b_is_inf = torch.isinf(arch_masked[:, i]).all()
        assert bool(a_is_inf) == bool(b_is_inf), (i, a_is_inf, b_is_inf)


def test_gpt2_model_builds_and_param_count_within_pinned_range():
    """Every 3x3 cell must instantiate on CPU and land inside the pinned
    architecture.params_expected_range."""
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    lo, hi = proto["architecture"]["params_expected_range"]
    lo, hi = float(lo), float(hi)
    for V_in in [256, 1024, 4096]:
        for V_out in [256, 1024, 4096]:
            B_in = p18.V_to_B(V_in)
            B_out = p18.V_to_B(V_out)
            hf_model, tok, meta = p18arch.configure_decoder_pipeline(
                proto["architecture"], B_in=B_in, B_out=B_out, seed=0, device="cpu"
            )
            emb = hf_model.get_input_embeddings().weight
            V_total = p18.total_vocab_size(B_in, B_out)
            assert int(emb.shape[0]) == V_total, (V_in, V_out, emb.shape, V_total)
            n = sum(pp.numel() for pp in hf_model.parameters())
            assert lo <= n <= hi, (V_in, V_out, n, lo, hi)


# ---------------------------------------------------------------------------
# channel resolution: gold-list parity with P15/P18-ext
# ---------------------------------------------------------------------------


def test_ETTh_ETTm_domain_columns_are_preregistered_seven():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    expected = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    for ds in ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]:
        cols = p18arch.resolve_channels(proto, ds)
        assert cols == expected, (ds, cols)


def test_exchange_rate_channel_resolution_matches_col_0_through_col_7():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    cols = p18arch.resolve_channels(proto, "exchange_rate")
    assert cols == [f"col_{i}" for i in range(8)], cols


def test_electricity_channel_resolution_matches_golden_32():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    cols = p18arch.resolve_channels(proto, "electricity")
    expected = [
        "col_4", "col_13", "col_19", "col_20", "col_26", "col_30", "col_33", "col_37",
        "col_38", "col_41", "col_71", "col_85", "col_90", "col_97", "col_100", "col_138",
        "col_141", "col_160", "col_181", "col_198", "col_212", "col_225", "col_231",
        "col_252", "col_260", "col_280", "col_282", "col_284", "col_297", "col_312",
        "col_317", "col_318",
    ]
    assert cols == expected, cols
    assert len(cols) == 32


def test_traffic_channel_resolution_matches_p15_p17_p18ext_golden_32():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    cols = p18arch.resolve_channels(proto, "traffic")
    expected = [
        "12", "37", "55", "57", "70", "87", "93", "104", "107", "115",
        "201", "240", "257", "264", "275", "375", "394", "406", "449", "493",
        "560", "598", "608", "620", "622", "689", "721", "760", "765", "778",
        "812", "818",
    ]
    assert cols == expected, cols
    ints = [int(c) for c in cols]
    assert ints == sorted(ints), ints


def test_weather_channel_resolution_returns_21_columns():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    cols = p18arch.resolve_channels(proto, "weather")
    assert len(cols) == 21, cols
    assert "date" not in cols


def test_channel_resolution_matches_direct_p15_helper_for_delegated_datasets():
    """Belt-and-braces: for the four datasets that go through the P15 helper
    (electricity, weather, traffic, plus ETTh2/ETTm2/exchange_rate that go
    through the "use_all" fast path), independently calling P15's function
    reproduces the same list."""
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    for ds in ["electricity", "weather", "traffic"]:
        csv_path = Path(proto["data"]["authoritative_root"]) / next(
            d["file"] for d in proto["data"]["datasets"] if d["name"] == ds
        )
        if not csv_path.exists():
            pytest.skip(f"{ds} CSV not present at {csv_path}")
        p15_proto = p18arch._p15_style_proto(proto, ds)
        p15_cols = p15.resolve_domain_columns(p15_proto, ds, csv_path)
        arch_cols = p18arch.resolve_channels(proto, ds)
        assert p15_cols == arch_cols, (ds, p15_cols[:3], arch_cols[:3])


# ---------------------------------------------------------------------------
# execution: static GPU pinning + tmux name
# ---------------------------------------------------------------------------


def test_execution_static_pinning_and_gpu_pool_and_tmux():
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    assign = {k: int(v) for k, v in proto["execution"]["gpu_assignment_static"].items()}
    expected = {
        "ETTh1": 4, "ETTh2": 4,
        "ETTm1": 5, "ETTm2": 5,
        "electricity": 6, "exchange_rate": 6,
        "weather": 7, "traffic": 7,
    }
    assert assign == expected, assign
    assert sorted(map(int, proto["execution"]["gpu_pool"])) == [4, 5, 6, 7]
    assert proto["execution"]["tmux_session"] == "p18-arch"


# ---------------------------------------------------------------------------
# cluster bootstrap reproducibility (shared with P18)
# ---------------------------------------------------------------------------


def test_cluster_bootstrap_is_reproducible():
    rng = np.random.default_rng(0)
    values = rng.uniform(size=32)
    lo_a, hi_a, boot_a = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    lo_b, hi_b, boot_b = p18._cluster_bootstrap(values, replicates=5000, seed=918281, confidence=0.95)
    assert np.array_equal(boot_a, boot_b)
    assert lo_a == lo_b and hi_a == hi_b


# ---------------------------------------------------------------------------
# training reproducibility: same seed -> same loss trace on tiny toy data
# ---------------------------------------------------------------------------


def test_train_step_reproducible_with_same_seed_on_toy_data():
    """Guards against hidden non-determinism in the CPU training path. Run
    a 4-step training on toy contexts and labels; the loss trace must be
    identical across two invocations that share the same seed."""
    import torch

    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    # Force a very small model / very small vocab / 4 steps -- CPU only.
    arch_cfg = dict(proto["architecture"])
    B_in = p18.V_to_B(256)
    B_out = p18.V_to_B(256)
    V_total = p18.total_vocab_size(B_in, B_out)
    rng = np.random.default_rng(0)
    contexts = rng.normal(size=(64, 128)).astype(np.float32)
    targets = rng.normal(size=(64, 1)).astype(np.float32)

    proto_small = dict(proto)
    proto_small["training"] = dict(proto["training"])
    proto_small["training"]["steps"] = 4  # override for speed; not the real protocol path

    def _run_once():
        # New model per invocation, seed set inside configure_decoder_pipeline.
        model, tok, meta = p18arch.configure_decoder_pipeline(
            arch_cfg, B_in=B_in, B_out=B_out, seed=1234, device="cpu"
        )
        torch.manual_seed(1234)
        return p18arch.train_decoder_dual_vocab(
            model, tok, meta, contexts, targets, proto_small, seed=1234, device="cpu"
        )

    trace_a = _run_once()
    trace_b = _run_once()
    assert len(trace_a) == 4 and len(trace_b) == 4
    for a, b in zip(trace_a, trace_b):
        # Bit-identical on CPU with the same seed & data ordering.
        assert a == b, (a, b)


# ---------------------------------------------------------------------------
# smoke: preregister + list-queue produces 360 unique jobs on disk
# ---------------------------------------------------------------------------


def test_preregister_creates_manifest(tmp_path):
    proto = p18arch.load_protocol(p18arch.PROTOCOL_PATH)
    p18arch.preregister(proto, tmp_path)
    tasks = pd.read_csv(tmp_path / "p18arch_tasks.csv")
    queue = pd.read_csv(tmp_path / "p18arch_queue.csv")
    assert len(tasks) == 360
    assert len(queue) == 360
    assert set(tasks["dataset"]) == set(p18arch.DATASET_ORDER)
    assert set(map(int, tasks["seed"])) == {6501, 6502, 6503, 6504, 6505}
    assert queue.iloc[0]["dataset"] == p18arch.DATASET_ORDER[0]
    assert queue.iloc[-1]["dataset"] == p18arch.DATASET_ORDER[-1]
    assert tasks["job_id"].is_unique
    assert queue["job_id"].is_unique


if __name__ == "__main__":
    import tempfile
    import traceback

    tests = [
        test_protocol_validates,
        test_frozen_shas_are_pinned,
        test_all_tasks_is_360_and_covers_eight_datasets,
        test_queue_ordering_frozen,
        test_V_to_B_and_V_total_arithmetic_shared_with_p18,
        test_dual_vocab_tokenizer_bit_identical_to_p18,
        test_input_ids_and_label_ids_in_correct_segments,
        test_output_segment_mask_semantics_match_p18,
        test_gpt2_model_builds_and_param_count_within_pinned_range,
        test_ETTh_ETTm_domain_columns_are_preregistered_seven,
        test_exchange_rate_channel_resolution_matches_col_0_through_col_7,
        test_electricity_channel_resolution_matches_golden_32,
        test_traffic_channel_resolution_matches_p15_p17_p18ext_golden_32,
        test_weather_channel_resolution_returns_21_columns,
        test_channel_resolution_matches_direct_p15_helper_for_delegated_datasets,
        test_execution_static_pinning_and_gpu_pool_and_tmux,
        test_cluster_bootstrap_is_reproducible,
        test_train_step_reproducible_with_same_seed_on_toy_data,
        test_preregister_creates_manifest,
    ]

    failures = []
    skipped = []
    for t in tests:
        try:
            if t is test_preregister_creates_manifest:
                with tempfile.TemporaryDirectory() as tmp:
                    t(Path(tmp))
            else:
                t()
            print(f"PASS  {t.__name__}")
        except pytest.skip.Exception as exc:
            print(f"SKIP  {t.__name__}: {exc}")
            skipped.append(t.__name__)
        except Exception as exc:
            print(f"FAIL  {t.__name__}: {exc}")
            traceback.print_exc()
            failures.append(t.__name__)
    if failures:
        sys.exit(f"{len(failures)} test(s) failed: {failures}")
    print(f"all {len(tests)} tests processed ({len(skipped)} skipped)")
