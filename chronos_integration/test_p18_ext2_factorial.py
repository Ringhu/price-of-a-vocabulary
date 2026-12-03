#!/usr/bin/env python3
"""Unit tests for the P18-ext-2 dual-vocab runner (no GPU, no chronos generation).

All P18 semantic invariants are re-checked through the shared code path
(``run_p18_factorial``), plus P18-ext-2-specific tests that pin the five new
per-dataset channel selections (ETTh2, ETTm2, exchange_rate, electricity,
weather) and the 225-task manifest.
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

import run_p18_ext2_factorial as p18ext2
import run_p18_ext_factorial as p18ext
import run_p18_factorial as p18
import run_p15_replication as p15
import run_e8_chronos as e8


FROZEN_DATASETS = ["exchange_rate", "ETTh2", "ETTm2", "electricity", "weather"]
EXPECTED_CHANNEL_COUNTS = {
    "exchange_rate": 8,
    "ETTh2": 7,
    "ETTm2": 7,
    "electricity": 32,
    "weather": 21,
}
EXPECTED_ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
EXPECTED_EXCHANGE_COLUMNS = [f"col_{i}" for i in range(8)]
EXPECTED_ELECTRICITY_32 = [
    "col_4", "col_13", "col_19", "col_20", "col_26", "col_30", "col_33",
    "col_37", "col_38", "col_41", "col_71", "col_85", "col_90", "col_97",
    "col_100", "col_138", "col_141", "col_160", "col_181", "col_198",
    "col_212", "col_225", "col_231", "col_252", "col_260", "col_280",
    "col_282", "col_284", "col_297", "col_312", "col_317", "col_318",
]


# ---------------------------------------------------------------------------
# protocol + upstream SHA pinning
# ---------------------------------------------------------------------------


def test_protocol_validates():
    p18ext2.validate_protocol(p18ext2.load_protocol(p18ext2.PROTOCOL_PATH))


def test_frozen_shas_are_pinned():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    base = proto["base"]
    assert e8.sha256(p18ext2.HERE / base["config_file"]) == base["config_sha256"]
    assert e8.sha256(p18ext2.HERE / base["runner_file"]) == base["runner_sha256"]
    assert e8.sha256(p18ext2.HERE / base["p18_runner_file"]) == base["p18_runner_sha256"]
    assert e8.sha256(p18ext2.HERE / base["p18_protocol_file"]) == base["p18_protocol_sha256"]
    assert e8.sha256(p18ext2.HERE / base["p15_runner_file"]) == base["p15_runner_sha256"]
    # p18_ext runner + protocol filenames are pinned by NAME (their SHA is
    # computed at preregister time from the actual file on disk, so we don't
    # assert a fixed digest here, but we do assert the pointed-at files
    # exist and match the expected filenames).
    assert base["p18_ext_runner_file"] == "run_p18_ext_factorial.py"
    assert base["p18_ext_protocol_file"] == "p18_ext_factorial.yaml"
    assert (p18ext2.HERE / base["p18_ext_runner_file"]).exists()
    assert (p18ext2.HERE / base["p18_ext_protocol_file"]).exists()


# ---------------------------------------------------------------------------
# manifest: 225 jobs = 5 datasets x 3 x 3 x 5
# ---------------------------------------------------------------------------


def test_all_tasks_is_225():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    frame = p18ext2.all_tasks(proto)
    assert len(frame) == 225, f"expected 225, got {len(frame)}"
    assert frame["job_id"].is_unique
    for dataset in FROZEN_DATASETS:
        sub = frame[frame["dataset"] == dataset]
        assert len(sub) == 45, (dataset, len(sub))
        by_pair = sub.groupby(["V_in", "V_out"]).size().to_dict()
        for V_in in [256, 1024, 4096]:
            for V_out in [256, 1024, 4096]:
                assert by_pair[(V_in, V_out)] == 5, (dataset, by_pair)
        seed_set = set(sub["seed"].unique().tolist())
        assert seed_set == {6501, 6502, 6503, 6504, 6505}, (dataset, seed_set)
    # No overlap with P18-ext job ids (all p18ext2 prefixed).
    assert all(jid.startswith("p18ext2__") for jid in frame["job_id"]), \
        [jid for jid in frame["job_id"] if not jid.startswith("p18ext2__")][:3]


def test_queue_ordering_frozen():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    queue = p18ext2.queue_ordered_tasks(p18ext2.all_tasks(proto))
    # Blocks appear in FROZEN_DATASETS order, each strictly increasing on
    # (V_in, V_out, seed).
    block_boundaries = [0]
    prev_ds = queue.iloc[0]["dataset"]
    assert prev_ds == FROZEN_DATASETS[0], prev_ds
    for i in range(1, len(queue)):
        ds = queue.iloc[i]["dataset"]
        if ds != prev_ds:
            block_boundaries.append(i)
            prev_ds = ds
    block_boundaries.append(len(queue))
    assert len(block_boundaries) - 1 == len(FROZEN_DATASETS), block_boundaries
    for idx, ds in enumerate(FROZEN_DATASETS):
        start, end = block_boundaries[idx], block_boundaries[idx + 1]
        block = queue.iloc[start:end]
        assert (block["dataset"] == ds).all(), (ds, block["dataset"].unique())
        assert len(block) == 45, (ds, len(block))
        triples = list(zip(block["V_in"], block["V_out"], block["seed"]))
        for a, b in zip(triples, triples[1:]):
            assert a < b, f"queue not strictly increasing within block {ds}: {a} then {b}"
        assert triples[0] == (256, 256, 6501)
        assert triples[-1] == (4096, 4096, 6505)


def test_V_to_B_and_V_total_arithmetic():
    # Shared with P18 -- values must be identical.
    for V in [256, 1024, 4096]:
        assert p18ext2.p18.V_to_B(V) == V - p18.N_SPECIAL_TOKENS - 1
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


def test_p18ext2_bin_centers_and_boundaries_match_chronos():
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
# split_indices equivalence (same as P18) -- runs on all five datasets' cfgs
# ---------------------------------------------------------------------------


def test_split_indices_match_frozen_e8_across_lengths():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    for dataset_name in FROZEN_DATASETS:
        base_cfg = p18ext2.build_e8_compatible_base_cfg(proto, dataset_name)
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
# P18-ext-2 specific: per-dataset channel counts + preregistered lists
# ---------------------------------------------------------------------------


def test_per_dataset_channel_counts_match_preregistration():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    for dataset, n in EXPECTED_CHANNEL_COUNTS.items():
        cols = p18ext2.resolve_channels(proto, dataset)
        assert len(cols) == n, (dataset, len(cols), n)


def test_ETTh2_channel_resolution_matches_preregistered_seven_channels():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    cols = p18ext2.resolve_channels(proto, "ETTh2")
    assert cols == EXPECTED_ETT_COLUMNS, cols


def test_ETTm2_channel_resolution_matches_preregistered_seven_channels():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    cols = p18ext2.resolve_channels(proto, "ETTm2")
    assert cols == EXPECTED_ETT_COLUMNS, cols


def test_exchange_rate_channel_resolution_matches_preregistered_eight_channels():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    cols = p18ext2.resolve_channels(proto, "exchange_rate")
    assert cols == EXPECTED_EXCHANGE_COLUMNS, cols


def test_electricity_channel_resolution_matches_p15_golden_sample():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    cols = p18ext2.resolve_channels(proto, "electricity")
    assert cols == EXPECTED_ELECTRICITY_32, cols
    # And the length: 32 (frozen).
    assert len(cols) == 32
    # And the ordering: numeric-ascending on the integer suffix.
    ints = [int(c.split("_", 1)[1]) for c in cols]
    assert ints == sorted(ints), ints


def test_electricity_channel_selection_is_identical_to_direct_p15_call():
    """Belt-and-braces: even without the golden list, calling the P15
    function directly must produce the same electricity 32-column sample."""
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    csv_path = Path(proto["data"]["authoritative_root"]) / "electricity.csv"
    if not csv_path.exists():
        pytest.skip(f"electricity CSV not present at {csv_path}")
    # Reuse p18ext's P15-style proto adapter (private helper) -- same as how
    # p18ext delegates traffic.
    p15_proto = p18ext._p15_style_proto(proto, "electricity")
    p15_cols = p15.resolve_domain_columns(p15_proto, "electricity", csv_path)
    ext2_cols = p18ext2.resolve_channels(proto, "electricity")
    assert p15_cols == ext2_cols, (p15_cols[:5], ext2_cols[:5])


def test_weather_channel_resolution_has_21_columns_and_contains_utf8_replacement_bytes():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    cols = p18ext2.resolve_channels(proto, "weather")
    assert len(cols) == 21
    # Weather has at least two column names that embed the utf-8 replacement
    # character (U+FFFD, hex ef bf bd). Both come from a Latin-1 byte
    # (micro or squared) that pandas decodes with the "replace" codec.
    replacement = "�"
    n_with_replacement = sum(1 for c in cols if replacement in c)
    assert n_with_replacement >= 2, (
        "expected at least two weather column names to embed the U+FFFD "
        f"replacement character; got {n_with_replacement}. columns: {cols}"
    )
    # OT should be present (a plain ASCII column).
    assert "OT" in cols
    # rain / rh / wd / wv are pure ASCII and should be present.
    for expected_ascii_col in ["rain (mm)", "rh (%)", "wd (deg)", "wv (m/s)"]:
        assert expected_ascii_col in cols, (expected_ascii_col, cols)


def test_weather_channel_resolution_agrees_with_csv_header():
    """The p18ext2 `use_all` branch validates the preregistered list against
    the CSV header on disk. If the encoding of one side ever changes, this
    test triggers, so we run it as a byte-level integrity check."""
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    csv_path = Path(proto["data"]["authoritative_root"]) / "weather.csv"
    if not csv_path.exists():
        pytest.skip(f"weather CSV not present at {csv_path}")
    # resolve_channels raises if any preregistered column is missing from
    # the header; a successful call is the assertion.
    cols = p18ext2.resolve_channels(proto, "weather")
    # And the length matches.
    assert len(cols) == 21


# ---------------------------------------------------------------------------
# static GPU pinning + tmux name
# ---------------------------------------------------------------------------


def test_execution_static_pinning_matches_frozen_assignment():
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    assign = dict(proto["execution"]["gpu_assignment_static"])
    expected = {
        "exchange_rate": 2,
        "ETTh2": 2,
        "ETTm2": 2,
        "electricity": 3,
        "weather": 3,
    }
    assert assign == expected, assign
    assert sorted(map(int, proto["execution"]["gpu_pool"])) == [2, 3]
    assert proto["execution"]["tmux_session"] == "p18-ext2"


# ---------------------------------------------------------------------------
# smoke: preregister + list-queue produces 225 unique jobs on disk
# ---------------------------------------------------------------------------


def test_preregister_creates_manifest(tmp_path):
    proto = p18ext2.load_protocol(p18ext2.PROTOCOL_PATH)
    p18ext2.preregister(proto, tmp_path)
    tasks = pd.read_csv(tmp_path / "p18ext2_tasks.csv")
    queue = pd.read_csv(tmp_path / "p18ext2_queue.csv")
    assert len(tasks) == 225
    assert len(queue) == 225
    assert set(tasks["dataset"]) == set(FROZEN_DATASETS)
    assert set(map(int, tasks["seed"])) == {6501, 6502, 6503, 6504, 6505}
    # Queue starts with FROZEN_DATASETS[0] and ends with FROZEN_DATASETS[-1].
    assert queue.iloc[0]["dataset"] == FROZEN_DATASETS[0]
    assert queue.iloc[-1]["dataset"] == FROZEN_DATASETS[-1]
    # And every job_id is unique.
    assert tasks["job_id"].is_unique
    assert queue["job_id"].is_unique
    # Manifest yaml exists and carries the two new p18_ext SHAs.
    import yaml as _yaml
    manifest = _yaml.safe_load((tmp_path / "p18ext2_manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["expected_tasks_total"] == 225
    assert "p18_ext_runner_sha256" in manifest
    assert "p18_ext_protocol_sha256" in manifest
    # SHAs should be lowercase 64-char hex.
    for key in ["p18_ext_runner_sha256", "p18_ext_protocol_sha256",
                "protocol_sha256", "base_config_sha256"]:
        val = manifest[key]
        assert isinstance(val, str) and len(val) == 64 and val == val.lower(), (key, val)


if __name__ == "__main__":
    import traceback

    tests = [
        test_protocol_validates,
        test_frozen_shas_are_pinned,
        test_all_tasks_is_225,
        test_queue_ordering_frozen,
        test_V_to_B_and_V_total_arithmetic,
        test_segment_ranges_disjoint_and_cover_v_total,
        test_input_quantization_ids_always_in_input_segment,
        test_label_ids_always_in_output_segment,
        test_p18ext2_bin_centers_and_boundaries_match_chronos,
        test_split_indices_match_frozen_e8_across_lengths,
        test_output_only_logits_processor_masks_correctly_and_softmax_normalizes,
        test_diagonal_cell_input_and_output_segments_are_disjoint,
        test_diagonal_cell_center_arrays_are_independent_objects,
        test_cluster_bootstrap_reproducible,
        test_per_dataset_channel_counts_match_preregistration,
        test_ETTh2_channel_resolution_matches_preregistered_seven_channels,
        test_ETTm2_channel_resolution_matches_preregistered_seven_channels,
        test_exchange_rate_channel_resolution_matches_preregistered_eight_channels,
        test_electricity_channel_resolution_matches_p15_golden_sample,
        test_electricity_channel_selection_is_identical_to_direct_p15_call,
        test_weather_channel_resolution_has_21_columns_and_contains_utf8_replacement_bytes,
        test_weather_channel_resolution_agrees_with_csv_header,
        test_execution_static_pinning_matches_frozen_assignment,
        test_preregister_creates_manifest,
    ]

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
