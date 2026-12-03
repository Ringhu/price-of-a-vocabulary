#!/usr/bin/env python3
"""Local semantic tests for P20 causal target construction."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p18_factorial as p18
import run_p20_masking as p20


def _toy_batch():
    import torch

    context = torch.tensor(
        [
            [1.0, 2.0, 4.0, 8.0, 16.0],
            [float("nan"), float("nan"), -3.0, 0.0, 3.0],
        ],
        dtype=torch.float32,
    )
    target = torch.tensor([[32.0], [float("nan")]], dtype=torch.float32)
    tokenizer = p18.DualVocabTokenizer(B_in=17, B_out=23)
    return tokenizer, context, target


def test_protocol_validates_and_task_counts_are_exact():
    proto = p20.load_protocol()
    p20.validate_protocol(proto)
    main = p20.all_tasks(proto)
    full = p20.all_tasks(proto, include_extension=True)
    assert len(main) == 90
    assert len(full) == 240
    assert main["job_id"].is_unique and full["job_id"].is_unique
    assert set(main["mask"]) == {"last", "dense"}
    assert set(main["V_in"]) == {256}
    assert set(main["V_out"]) == {256, 1024, 4096}
    specs = {d["name"]: d for d in proto["data"]["datasets"]}
    assert specs["traffic"]["exclude_columns"] == ["date"]
    assert specs["weather"]["exclude_columns"] == ["date"]


def test_source_git_hash_prefers_rsync_environment(monkeypatch):
    monkeypatch.setenv("TSRD_SOURCE_GIT_HASH", "rsync-commit")
    monkeypatch.setattr(p20.e8, "git_hash", lambda: (_ for _ in ()).throw(AssertionError()))
    assert p20._source_git_hash() == "rsync-commit"


def test_dense_targets_align_with_context_successors_in_output_segment():
    tokenizer, context, target = _toy_batch()
    _, _, causal_targets, parts = p20.build_causal_training_batch(
        tokenizer, context, target, "dense"
    )
    batch, length = context.shape
    for row in range(batch):
        for position in range(length - 1):
            source_valid = bool(parts["ctx_mask"][row, position])
            successor_valid = bool(parts["ctx_mask"][row, position + 1])
            if source_valid and successor_valid:
                value = context[row:row + 1, position + 1:position + 2]
                expected, expected_mask = tokenizer.label_input_transform(
                    value, parts["scale"][row:row + 1]
                )
                assert bool(expected_mask[0, 0])
                assert causal_targets[row, position].item() == expected[0, 0].item()
                assert tokenizer.out_start <= causal_targets[row, position] < tokenizer.out_end
            else:
                assert causal_targets[row, position].item() == -100


def test_dense_ignores_eos_prediction_padding_nan_and_invalid_label():
    tokenizer, context, target = _toy_batch()
    _, attention, causal_targets, _ = p20.build_causal_training_batch(
        tokenizer, context, target, "dense"
    )
    length = context.shape[1]
    assert (causal_targets[:, length - 1] == -100).all()  # logits predicting EOS
    assert (causal_targets[:, length + 1] == -100).all()  # no token follows label
    assert causal_targets[1, 0].item() == -100
    assert causal_targets[1, 1].item() == -100
    assert causal_targets[1, length].item() == -100  # NaN final label
    assert not bool(attention[1, 0]) and not bool(attention[1, 1])


def test_last_targets_are_elementwise_identical_to_p18arch_labels():
    tokenizer, context, target = _toy_batch()
    _, _, causal_targets, parts = p20.build_causal_training_batch(
        tokenizer, context, target, "last"
    )
    length = context.shape[1]
    reference = causal_targets.new_full(causal_targets.shape, -100)
    valid = parts["lbl_mask"][:, 0]
    reference[valid, length] = parts["lbl_ids"][valid, 0]
    assert causal_targets.equal(reference)
    assert causal_targets[0, length].item() == parts["lbl_ids"][0, 0].item()
    assert causal_targets[1, length].item() == -100


def test_full_valid_dense_window_has_127_context_plus_one_final_target():
    import torch

    rng = np.random.default_rng(20)
    context = torch.tensor(rng.normal(size=(3, 128)), dtype=torch.float32)
    target = torch.tensor(rng.normal(size=(3, 1)), dtype=torch.float32)
    tokenizer = p18.DualVocabTokenizer(B_in=253, B_out=253)
    _, _, causal_targets, _ = p20.build_causal_training_batch(
        tokenizer, context, target, "dense"
    )
    stats = p20.effective_label_stats(causal_targets, 128)
    assert stats["dense_context_targets_per_window_mean"] == 127.0
    assert stats["effective_targets_per_window_mean"] == 128.0
    assert stats["effective_targets_per_window_min"] == 128
    assert stats["effective_targets_per_window_max"] == 128


def test_preregister_writes_exact_main_queue(tmp_path: Path):
    proto = p20.load_protocol()
    p20.preregister(proto, tmp_path)
    queue = pd.read_csv(tmp_path / "p20_queue.csv")
    assert len(queue) == 90
    assert queue.iloc[0]["job_id"] == "p20__ETTh1__masklast__Vout256__seed6501"
    assert queue.iloc[-1]["job_id"] == "p20__traffic__maskdense__Vout4096__seed6505"
    assert (tmp_path / "p20_manifest.yaml").exists()
