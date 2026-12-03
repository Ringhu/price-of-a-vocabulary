#!/usr/bin/env python3
"""P20 dense-output supervision intervention on the frozen P18-arch model."""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_p18_arch_decoder as p18arch
import run_p18_factorial as p18

PROTOCOL_PATH = HERE / "p20_masking.yaml"
PAD_ID = p18.PAD_ID
EOS_ID = p18.EOS_ID
FAMILY = p18arch.FAMILY
MAIN_DATASETS = ["ETTh1", "ETTm1", "traffic"]
EXTENSION_DATASETS = ["electricity", "ETTh2", "ETTm2", "weather", "exchange_rate"]
DATASET_ORDER = MAIN_DATASETS + EXTENSION_DATASETS
MASKS = ["last", "dense"]


def _source_git_hash() -> str:
    injected = os.environ.get("TSRD_SOURCE_GIT_HASH")
    return injected if injected else e8.git_hash()


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P20 protocol is not frozen before results")
    for key in [
        "config", "p18_arch_runner", "p18_arch_protocol", "e8_runner", "p18_runner",
        "p18_ext_runner", "p15_runner",
    ]:
        path = HERE / proto["base"][f"{key}_file"]
        expected = proto["base"][f"{key}_sha256"]
        if e8.sha256(path) != expected:
            raise RuntimeError(f"frozen base drifted: {path.name}")
    arch = proto["architecture"]
    expected_arch = {
        "family": FAMILY,
        "huggingface_class": "transformers.GPT2LMHeadModel",
        "config_class": "transformers.GPT2Config",
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 256,
        "n_positions": 192,
    }
    for key, expected in expected_arch.items():
        if arch[key] != expected:
            raise RuntimeError(f"architecture.{key} drifted: {arch[key]!r} != {expected!r}")
    design = proto["design"]
    if int(design["V_in_fixed"]) != 256:
        raise RuntimeError("P20 V_in must be fixed at 256")
    if list(map(int, design["V_out_grid"])) != [256, 1024, 4096]:
        raise RuntimeError("P20 V_out grid drifted")
    if list(design["masks"]) != MASKS:
        raise RuntimeError("P20 mask grid drifted")
    if list(map(int, design["seeds"])) != [6501, 6502, 6503, 6504, 6505]:
        raise RuntimeError("P20 seeds drifted")
    training = proto["training"]
    required_training = {
        "steps": 1200,
        "batch_size": 32,
        "learning_rate": 5.0e-4,
        "weight_decay": 0.01,
        "gradient_clip_norm": 1.0,
    }
    for key, expected in required_training.items():
        if float(training[key]) != float(expected):
            raise RuntimeError(f"training.{key} drifted")
    if int(proto["data"]["context_length"]) != 128:
        raise RuntimeError("context length drifted")
    if int(proto["evaluation"]["eval_windows_per_channel"]) != 1000:
        raise RuntimeError("evaluation window count drifted")
    if int(proto["evaluation"]["forecast_samples"]) != 20:
        raise RuntimeError("forecast sample count drifted")
    phases = {d["name"]: d["phase"] for d in proto["data"]["datasets"]}
    expected_phases = {name: "main" for name in MAIN_DATASETS}
    expected_phases.update({name: "extension" for name in EXTENSION_DATASETS})
    if phases != expected_phases:
        raise RuntimeError(f"dataset phases drifted: {phases}")
    expected_exclusions = {
        "ETTh1": ["date"], "ETTm1": ["date"], "traffic": ["date"],
        "electricity": [], "ETTh2": ["date"], "ETTm2": ["date"],
        "weather": ["date"], "exchange_rate": [],
    }
    exclusions = {
        d["name"]: list(d.get("exclude_columns") or []) for d in proto["data"]["datasets"]
    }
    if exclusions != expected_exclusions:
        raise RuntimeError(f"dataset exclusion rules drifted: {exclusions}")
    boot = proto["summarization"]["bootstrap"]
    if (int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])) != (
        10000, 918281, 0.95
    ):
        raise RuntimeError("bootstrap protocol drifted")
    if sorted(map(int, proto["execution"]["gpu_pool"])) != [0, 3, 4, 5, 6, 7]:
        raise RuntimeError("GPU pool must be exactly {0,3,4,5,6,7}")


def _output_tokenize_context_successors(tokenizer, context_t, scale):
    """Tokenize context[:, 1:] through the output segment using per-row scale."""
    import torch

    batch, n_successors = context_t[:, 1:].shape
    flat_values = context_t[:, 1:].reshape(batch * n_successors, 1)
    flat_scale = scale.repeat_interleave(n_successors)
    flat_ids, flat_mask = tokenizer.label_input_transform(flat_values, flat_scale)
    return (
        flat_ids.reshape(batch, n_successors),
        flat_mask.reshape(batch, n_successors).to(torch.bool),
    )


def build_causal_training_batch(tokenizer, context_t, target_t, mask_mode: str):
    """Build [context, EOS, label] and targets aligned with causal logits."""
    import torch

    if mask_mode not in MASKS:
        raise ValueError(f"unknown mask mode: {mask_mode}")
    ctx_ids, ctx_mask, scale = tokenizer.context_input_transform(context_t)
    lbl_ids, lbl_mask = tokenizer.label_input_transform(target_t, scale)
    batch, context_length = ctx_ids.shape
    eos_col = torch.full((batch, 1), int(EOS_ID), dtype=ctx_ids.dtype)
    input_ids = torch.cat([ctx_ids, eos_col, lbl_ids], dim=1)
    attention_mask = torch.cat(
        [
            ctx_mask.to(torch.bool),
            torch.ones((batch, 1), dtype=torch.bool),
            lbl_mask.to(torch.bool),
        ],
        dim=1,
    )
    causal_targets = torch.full_like(input_ids, -100)
    label_valid = lbl_mask[:, 0].to(torch.bool)
    causal_targets[label_valid, context_length] = lbl_ids[label_valid, 0]
    if mask_mode == "dense":
        successor_ids, successor_mask = _output_tokenize_context_successors(
            tokenizer, context_t, scale
        )
        valid = (
            ctx_mask[:, :-1].to(torch.bool)
            & ctx_mask[:, 1:].to(torch.bool)
            & successor_mask
        )
        dense_slice = causal_targets[:, : context_length - 1]
        dense_slice[valid] = successor_ids[valid]
    return input_ids, attention_mask, causal_targets, {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask.to(torch.bool),
        "lbl_ids": lbl_ids,
        "lbl_mask": lbl_mask.to(torch.bool),
        "scale": scale,
    }


def effective_label_stats(causal_targets, context_length: int) -> dict:
    valid = causal_targets.ne(-100)
    context_counts = valid[:, : context_length - 1].sum(dim=1).cpu().numpy()
    total_counts = valid.sum(dim=1).cpu().numpy()
    return {
        "dense_context_targets_per_window_mean": float(np.mean(context_counts)),
        "effective_targets_per_window_mean": float(np.mean(total_counts)),
        "effective_targets_per_window_min": int(np.min(total_counts)),
        "effective_targets_per_window_max": int(np.max(total_counts)),
    }


def train_decoder_dual_vocab(
    hf_model,
    tokenizer,
    meta_config: dict,
    contexts: np.ndarray,
    targets: np.ndarray,
    proto: dict,
    seed: int,
    device: str,
    mask_mode: str,
) -> tuple[list[float], dict]:
    """Train both mask modes through one causal-target and CE path."""
    import torch
    import torch.nn.functional as F

    steps = int(proto["training"]["steps"])
    batch_size = int(proto["training"]["batch_size"])
    optimizer = torch.optim.AdamW(
        hf_model.parameters(),
        lr=float(proto["training"]["learning_rate"]),
        weight_decay=float(proto["training"]["weight_decay"]),
    )
    clip = float(proto["training"]["gradient_clip_norm"])
    rng = np.random.default_rng(int(seed))
    hf_model.train()
    vocab_size = int(p18.total_vocab_size(tokenizer.B_in, tokenizer.B_out))
    column_mask = torch.full((vocab_size,), float("-inf"), device=device)
    column_mask[int(tokenizer.out_start):int(tokenizer.out_end)] = 0.0
    column_mask[int(EOS_ID)] = 0.0
    losses: list[float] = []
    label_stats = None
    for _ in range(steps):
        indices = rng.integers(0, len(contexts), size=batch_size)
        input_ids, attention_mask, causal_targets, parts = build_causal_training_batch(
            tokenizer,
            torch.as_tensor(contexts[indices]),
            torch.as_tensor(targets[indices]),
            mask_mode,
        )
        if label_stats is None:
            label_stats = effective_label_stats(causal_targets, parts["ctx_ids"].shape[1])
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        causal_targets = causal_targets.to(device)
        logits = hf_model(
            input_ids=input_ids, attention_mask=attention_mask.to(torch.long)
        ).logits
        valid = causal_targets.ne(-100)
        if valid.any():
            loss = F.cross_entropy(
                logits[valid] + column_mask.unsqueeze(0), causal_targets[valid]
            )
        else:
            loss = torch.zeros((), device=device, requires_grad=True)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hf_model.parameters(), clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses, (label_stats or {})


def _dataset_phase(proto: dict, name: str) -> str:
    return next(d["phase"] for d in proto["data"]["datasets"] if d["name"] == name)


def all_tasks(proto: dict, include_extension: bool = False) -> pd.DataFrame:
    datasets = DATASET_ORDER if include_extension else MAIN_DATASETS
    rows = []
    V_in = int(proto["design"]["V_in_fixed"])
    B_in = p18.V_to_B(V_in)
    for dataset in datasets:
        for mask_mode in MASKS:
            for V_out in map(int, proto["design"]["V_out_grid"]):
                for seed in map(int, proto["design"]["seeds"]):
                    B_out = p18.V_to_B(V_out)
                    rows.append(
                        {
                            "job_id": f"p20__{dataset}__mask{mask_mode}__Vout{V_out}__seed{seed}",
                            "phase": _dataset_phase(proto, dataset),
                            "dataset": dataset,
                            "mask": mask_mode,
                            "V_in": V_in,
                            "V_out": V_out,
                            "B_in": B_in,
                            "B_out": B_out,
                            "V_total": p18.total_vocab_size(B_in, B_out),
                            "seed": seed,
                        }
                    )
    frame = pd.DataFrame(rows)
    if frame["job_id"].duplicated().any():
        raise RuntimeError("duplicate P20 job ids")
    expected = 240 if include_extension else 90
    if len(frame) != expected:
        raise RuntimeError(f"expected {expected} P20 tasks, got {len(frame)}")
    return frame


def preregister(proto: dict, output: Path, include_extension: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")) and not include_extension:
        raise RuntimeError("cannot overwrite main preregistration after results exist")
    if include_extension:
        main_done = len(list(output.glob("jobs/p20__*/DONE")))
        if main_done < 90:
            raise RuntimeError(f"extension requires all 90 main jobs; found {main_done}")
    tasks = all_tasks(proto, include_extension=include_extension)
    tasks.to_csv(output / "p20_queue.csv", index=False)
    try:
        import torch
        import transformers
        env = {"torch": str(torch.__version__), "transformers": str(transformers.__version__)}
    except Exception as exc:
        env = {"version_probe_error": str(exc)}
    manifest_path = output / "p20_manifest.yaml"
    old = e8.read_yaml(manifest_path) if manifest_path.exists() else {}
    manifest = {
        **old,
        "schema_version": 1,
        "run_id": proto["run_id"],
        "signal": proto["signal"],
        "status": "EXTENSION_PREREGISTERED" if include_extension else "MAIN_PREREGISTERED",
        "started_at_utc": old.get("started_at_utc", e8.utc_now()),
        "queue_updated_at_utc": e8.utc_now(),
        "source_git_hash": _source_git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "expected_tasks": int(len(tasks)),
        "gpu_pool": list(map(int, proto["execution"]["gpu_pool"])),
        "gpu_assignment": {
            f"shard_{i}": gpu
            for i, gpu in enumerate(map(int, proto["execution"]["gpu_pool"]))
        },
        "environment": {"python": sys.version, **env},
        "host": socket.gethostname(),
    }
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "output": str(output)}, indent=2))


def run_task(proto: dict, task: dict, device: str, output: Path) -> dict:
    import torch

    job_dir = output / "jobs" / str(task["job_id"])
    if (job_dir / "DONE").exists():
        return {"job_id": task["job_id"], "status": "already_complete"}
    job_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(task["dataset"])
    mask_mode = str(task["mask"])
    V_in, V_out, seed = int(task["V_in"]), int(task["V_out"]), int(task["seed"])
    B_in, B_out = p18.V_to_B(V_in), p18.V_to_B(V_out)
    V_total = p18.total_vocab_size(B_in, B_out)
    base_cfg = p18arch.build_e8_compatible_base_cfg(proto, dataset)
    contexts, targets, channel_ids = p18arch.make_all_training_windows(proto, base_cfg)
    torch.manual_seed(seed)
    model, tokenizer, meta_config = p18arch.configure_decoder_pipeline(
        proto["architecture"], B_in, B_out, seed, device
    )
    n_params = int(sum(param.numel() for param in model.parameters()))
    lo, hi = map(float, proto["architecture"]["params_expected_range"])
    if int(model.get_input_embeddings().weight.shape[0]) != V_total or not lo <= n_params <= hi:
        raise RuntimeError("model vocabulary or parameter-count gate failed")
    train_start = time.monotonic()
    losses, label_stats = train_decoder_dual_vocab(
        model, tokenizer, meta_config, contexts, targets, proto, seed, device, mask_mode
    )
    train_seconds = time.monotonic() - train_start
    losses_arr = np.asarray(losses, dtype=float)
    if len(losses_arr) != int(proto["training"]["steps"]) or not np.all(np.isfinite(losses_arr)):
        raise RuntimeError(f"training gate failed for {task['job_id']}")
    torch.manual_seed(700000 + seed)
    eval_start = time.monotonic()
    metrics = p18arch.evaluate_decoder_dual_vocab(
        model, tokenizer, meta_config, proto, base_cfg, device
    )
    eval_seconds = time.monotonic() - eval_start
    metrics.insert(0, "job_id", task["job_id"])
    metrics.insert(1, "mask", mask_mode)
    metrics.insert(2, "V_in", V_in)
    metrics.insert(3, "V_out", V_out)
    metrics.insert(4, "B_in", B_in)
    metrics.insert(5, "B_out", B_out)
    metrics.insert(6, "V_total", V_total)
    metrics.insert(7, "seed", seed)
    crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
    if not np.all(np.isfinite(crps)) or not np.all(crps > 0):
        raise RuntimeError(f"non-finite or non-positive CRPS for {task['job_id']}")
    if len(metrics) != len(np.unique(channel_ids)):
        raise RuntimeError(f"channel count mismatch for {task['job_id']}")
    wallclock = train_seconds + eval_seconds
    if wallclock > float(proto["execution"]["max_job_wallclock_seconds"]):
        raise RuntimeError(f"job exceeded 40-minute anomaly threshold: {wallclock:.1f}s")
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    pd.DataFrame({"step": np.arange(len(losses_arr)), "loss": losses_arr}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    metadata = {
        "job_id": task["job_id"], "phase": task["phase"], "dataset": dataset,
        "mask": mask_mode, "V_in": V_in, "V_out": V_out, "seed": seed,
        "V_total": V_total, "n_params": n_params,
        "n_steps": int(len(losses_arr)), "losses_all_finite": True,
        "initial_loss": float(losses_arr[0]), "final_loss": float(losses_arr[-1]),
        "mean_first_20": float(np.mean(losses_arr[:20])),
        "mean_last_20": float(np.mean(losses_arr[-20:])),
        **label_stats,
        "train_wallclock_seconds": float(train_seconds),
        "eval_wallclock_seconds": float(eval_seconds),
        "n_channels": int(len(np.unique(channel_ids))),
        "n_training_windows": int(len(contexts)),
        "eval_sampling_seed": 700000 + seed,
        "source_git_hash": _source_git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "completed_at_utc": e8.utc_now(), "host": socket.gethostname(), "device": device,
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (job_dir / "DONE").write_text("COMPLETE\n", encoding="ascii")
    return {
        "job_id": task["job_id"], "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "median_normalized_CRPS": float(np.median(crps)), **label_stats,
    }


def run_shard(proto: dict, output: Path, shard_index: int, num_shards: int, phase: str, device: str):
    queue = pd.read_csv(output / "p20_queue.csv")
    if phase != "all":
        queue = queue[queue["phase"] == phase]
    selected = queue.reset_index(drop=True).iloc[shard_index::num_shards].to_dict("records")
    print(f"[P20 shard {shard_index}/{num_shards} phase={phase}] {len(selected)} jobs", flush=True)
    for task in selected:
        info = run_task(proto, task, device, output)
        print(json.dumps(info), flush=True)


def run_smoke(proto: dict, output: Path, device: str, steps: int) -> dict:
    smoke_proto = copy.deepcopy(proto)
    smoke_proto["training"]["steps"] = int(steps)
    task = all_tasks(proto).query(
        "dataset == 'ETTh1' and mask == 'dense' and V_out == 256 and seed == 6501"
    ).iloc[0].to_dict()
    info = run_task(smoke_proto, task, device, output)
    job_dir = output / "jobs" / task["job_id"]
    metadata = json.loads((job_dir / "metadata.json").read_text())
    losses = pd.read_csv(job_dir / "training_loss.csv")["loss"].to_numpy(dtype=float)
    metrics = pd.read_csv(job_dir / "metrics.csv")
    report = {
        **info,
        "loss_all_finite": bool(np.all(np.isfinite(losses))),
        "loss_first_20_mean": float(np.mean(losses[:20])),
        "loss_last_20_mean": float(np.mean(losses[-20:])),
        "loss_decreased": bool(np.mean(losses[-20:]) < np.mean(losses[:20])),
        "crps_all_finite_positive": bool(
            np.all(np.isfinite(metrics["normalized_CRPS"]))
            and np.all(metrics["normalized_CRPS"] > 0)
        ),
        "metadata": metadata,
    }
    (output / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not (
        report["loss_all_finite"] and report["loss_decreased"]
        and report["crps_all_finite_positive"]
        and 126.5 <= report["dense_context_targets_per_window_mean"] <= 127.5
    ):
        raise RuntimeError("P20 smoke gate failed")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "validate", "list-tasks", "preregister", "extend-preregister", "run-job",
        "run-shard", "smoke", "resolve-channels", "count-params",
    ])
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--job-id")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--phase", choices=["main", "extension", "all"], default="main")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dataset")
    parser.add_argument("--V-out", type=int, default=256)
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "list-tasks":
        print(all_tasks(proto, include_extension=args.phase in {"extension", "all"}).to_csv(index=False), end="")
    elif args.command == "preregister":
        preregister(proto, output, include_extension=False)
    elif args.command == "extend-preregister":
        preregister(proto, output, include_extension=True)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        queue = pd.read_csv(output / "p20_queue.csv")
        row = queue[queue["job_id"] == args.job_id]
        if len(row) != 1:
            raise RuntimeError(f"unknown P20 job: {args.job_id}")
        print(json.dumps(run_task(proto, row.iloc[0].to_dict(), args.device, output), indent=2))
    elif args.command == "run-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        run_shard(proto, output, args.shard_index, args.num_shards, args.phase, args.device)
    elif args.command == "smoke":
        run_smoke(proto, output, args.device, args.steps)
    elif args.command == "resolve-channels":
        if not args.dataset:
            parser.error("resolve-channels requires --dataset")
        cols = p18arch.resolve_channels(proto, args.dataset)
        print(json.dumps({"dataset": args.dataset, "n_channels": len(cols), "channels": cols}, indent=2))
    elif args.command == "count-params":
        model, _, _ = p18arch.configure_decoder_pipeline(
            proto["architecture"], p18.V_to_B(256), p18.V_to_B(args.V_out), 0, "cpu"
        )
        print(json.dumps({"V_out": args.V_out, "params": sum(p.numel() for p in model.parameters())}, indent=2))


if __name__ == "__main__":
    main()
