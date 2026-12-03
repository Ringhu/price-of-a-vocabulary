#!/usr/bin/env python3
"""Alpha-diagnostic residual-prior readout on the unchanged P20 training recipe.

Training, windowing, tokenization, and CRPS evaluation are imported from the
copied P20/P18 code. This file adds the AR(1) series, the next-token far-mass
readout, and the 105-job grid.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8
import run_p18_arch_decoder as p18arch
import run_p18_factorial as p18
import run_p20_masking as p20

PROTOCOL_PATH = HERE / "alpha_diag.yaml"
PHI = 0.6
SYNTH_SEED = 20261027
BURN_IN = 1000
SYNTH_N = 64214
EXPECTED_POOL = 38400
TRUE_THRESHOLD = 1e-6
P20_REF = Path("/PATH/TO/WORKSPACE/p20_masking/jobs")
MASKS = ["last", "dense"]
SEEDS = [6501, 6502, 6503, 6504, 6505]
V_OUTS = [256, 1024, 4096]


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("protocol was not fixed before the runs")
    for key in [
        "config", "p18_arch_runner", "p18_arch_protocol", "e8_runner",
        "p18_runner", "p18_ext_runner", "p15_runner",
    ]:
        path = HERE / proto["base"][f"{key}_file"]
        expected = proto["base"][f"{key}_sha256"]
        if e8.sha256(path) != expected:
            raise RuntimeError(f"frozen base drifted: {path.name}")
    arch = proto["architecture"]
    expected_arch = {
        "family": p18arch.FAMILY,
        "huggingface_class": "transformers.GPT2LMHeadModel",
        "config_class": "transformers.GPT2Config",
        "n_layer": 4, "n_head": 4, "n_embd": 256, "n_positions": 192,
    }
    for key, expected in expected_arch.items():
        if arch[key] != expected:
            raise RuntimeError(f"architecture.{key} drifted: {arch[key]!r}")
    design = proto["design"]
    if int(design["V_in_fixed"]) != 256:
        raise RuntimeError("V_in must be 256")
    if list(map(int, design["V_out_grid"])) != V_OUTS:
        raise RuntimeError("V_out grid drifted")
    if list(design["masks"]) != MASKS:
        raise RuntimeError("mask grid drifted")
    if list(map(int, design["seeds"])) != SEEDS:
        raise RuntimeError("seeds drifted")
    if list(map(int, design["steps_allowed"])) != [1200, 4800]:
        raise RuntimeError("steps_allowed drifted")
    training = proto["training"]
    for key, expected in {
        "batch_size": 32, "learning_rate": 5.0e-4,
        "weight_decay": 0.01, "gradient_clip_norm": 1.0,
    }.items():
        if float(training[key]) != float(expected):
            raise RuntimeError(f"training.{key} drifted")
    if int(training["steps"]) not in (1200, 4800):
        raise RuntimeError("training.steps must be 1200 or 4800")
    if training.get("scheduler") not in (None, "none"):
        raise RuntimeError("scheduler drifted")
    if int(proto["data"]["context_length"]) != 128:
        raise RuntimeError("context length drifted")
    split = proto["data"]["split"]
    if [float(split["train"]), float(split["dev"]), float(split["test"])] != [0.6, 0.2, 0.2]:
        raise RuntimeError("split drifted")
    if int(proto["evaluation"]["eval_windows_per_channel"]) != 1000:
        raise RuntimeError("eval window count drifted")
    if int(proto["evaluation"]["forecast_samples"]) != 20:
        raise RuntimeError("forecast sample count drifted")
    synth = proto["data"]["synthetic"]
    if (
        int(synth["N"]) != SYNTH_N
        or int(synth["generator_seed"]) != SYNTH_SEED
        or int(synth["burn_in"]) != BURN_IN
        or float(synth["phi"]) != PHI
        or int(synth["expected_training_windows"]) != EXPECTED_POOL
    ):
        raise RuntimeError("synthetic series spec drifted")
    if sorted(map(int, proto["execution"]["gpu_pool"])) != [0, 3, 4, 5, 6, 7]:
        raise RuntimeError("GPU pool differs from the protocol")
    if float(proto["execution"]["replication_median_abs_rel_stop"]) != 0.05:
        raise RuntimeError("replication stop threshold drifted")


def generate_ar1(
    n: int = SYNTH_N, seed: int = SYNTH_SEED, burn_in: int = BURN_IN, phi: float = PHI
) -> np.ndarray:
    """Gaussian AR(1), x_0 ~ N(0, 1/(1-phi^2)), then discard `burn_in` points."""
    rng = np.random.default_rng(int(seed))
    x0_std = 1.0 / math.sqrt(1.0 - phi * phi)
    total = int(n) + int(burn_in)
    eps = rng.normal(loc=0.0, scale=1.0, size=total)
    series = np.empty(total, dtype=np.float64)
    series[0] = rng.normal(loc=0.0, scale=x0_std)
    for t in range(1, total):
        series[t] = phi * series[t - 1] + eps[t]
    out = series[int(burn_in):]
    if len(out) != int(n):
        raise RuntimeError("synthetic length mismatch")
    return out


def training_pool_size(n: int, context: int = 128, train_frac: float = 0.6) -> int:
    """Same count as selected_train_endpoints when train_fraction is 1."""
    train_end = int(math.floor(int(n) * float(train_frac)))
    return int(train_end - int(context))


def write_synthetic_csv(path: Path) -> dict:
    series = generate_ar1()
    pool = training_pool_size(len(series))
    if pool != EXPECTED_POOL:
        raise RuntimeError(f"synthetic pool {pool} != {EXPECTED_POOL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x": series}).to_csv(path, index=False)
    return {"N": int(len(series)), "training_pool_formula": int(pool), "path": str(path)}


def dataset_base_cfg(proto: dict, dataset: str) -> dict:
    spec = next(item for item in proto["data"]["datasets"] if item["name"] == dataset)
    proto_use = proto
    if spec.get("data_root_override"):
        proto_use = copy.deepcopy(proto)
        proto_use["data"]["authoritative_root"] = spec["data_root_override"]
    return p18arch.build_e8_compatible_base_cfg(proto_use, dataset)


def output_bin_edges_scaled(tokenizer) -> np.ndarray:
    """Scaled edges of the B_out output cells. Outer edges are +/- inf.

    boundaries_out has length B_out+1: [-1e20, interior midpoints, +1e20].
    torch.bucketize(scaled, boundaries, right=True) returns i such that
    boundaries[i-1] <= scaled < boundaries[i] (and 0 / B_out+1 past the
    sentinels). Token local index is clamp(i-1, 0, B_out-1), so cell z covers
    [edges[z], edges[z+1]) with edges[0] = -inf and edges[-1] = +inf.
    Raw edges are these scaled edges multiplied by the context scale.
    """
    bounds = tokenizer.boundaries_out.detach().cpu().numpy().astype(np.float64)
    if len(bounds) != int(tokenizer.B_out) + 1:
        raise RuntimeError("boundary length mismatch")
    edges = bounds.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def interval_of_output_token(tokenizer, token_id: int, scale: float) -> tuple[float, float]:
    edges = output_bin_edges_scaled(tokenizer)
    local = int(token_id) - int(tokenizer.out_start)
    if not 0 <= local < int(tokenizer.B_out):
        raise ValueError(f"token {token_id} is outside the output segment")
    return float(edges[local] * scale), float(edges[local + 1] * scale)


def tokenize_then_interval(tokenizer, value: float, scale: float) -> tuple[int, float, float]:
    """Tokenize one raw value and return (token id, raw lo, raw hi)."""
    import torch

    label = torch.tensor([[float(value)]], dtype=torch.float32)
    scale_t = torch.tensor([float(scale)], dtype=torch.float32)
    ids, _mask = tokenizer.label_input_transform(label, scale_t)
    token_id = int(ids[0, 0])
    lo, hi = interval_of_output_token(tokenizer, token_id, float(scale))
    return token_id, lo, hi


def true_cell_probs(edges_raw: np.ndarray, x_T: float, phi: float = PHI) -> np.ndarray:
    """Gaussian AR(1) cell probabilities. Innovation is N(0, 1)."""
    from scipy.stats import norm

    mean = float(phi) * float(x_T)
    probs = norm.cdf(edges_raw[1:] - mean) - norm.cdf(edges_raw[:-1] - mean)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, None)
    total = float(probs.sum())
    if not math.isfinite(total) or abs(total - 1.0) > 1e-8:
        raise RuntimeError(f"true conditional does not sum to 1: {total}")
    return probs


def unseen_output_locals(tokenizer, contexts: np.ndarray, targets: np.ndarray, mask_mode: str) -> np.ndarray:
    """Local output-cell indices that never occur as a label under this mask."""
    import torch

    seen = np.zeros(int(tokenizer.B_out), dtype=bool)
    out_start = int(tokenizer.out_start)
    b_out = int(tokenizer.B_out)
    batch = 512
    for start in range(0, len(contexts), batch):
        stop = min(start + batch, len(contexts))
        _ids, _attn, causal_targets, _parts = p20.build_causal_training_batch(
            tokenizer,
            torch.as_tensor(contexts[start:stop]),
            torch.as_tensor(targets[start:stop]),
            mask_mode,
        )
        labels = causal_targets.detach().cpu().numpy()
        ids = labels[labels != -100]
        local = ids - out_start
        keep = (local >= 0) & (local < b_out)
        seen[local[keep]] = True
    return np.flatnonzero(~seen)


UNSEEN_CACHE = Path("/PATH/TO/WORKSPACE/alpha_diag/unseen_cache")


def cached_unseen(base_cfg, tokenizer, contexts, targets, mask_mode: str) -> np.ndarray:
    """Seed-independent unseen-label set, cached per (dataset, mask, B_out).

    Same computation as unseen_output_locals; cached because it depends only on
    the training pool, the mask and the output grid, not on the training seed.
    """
    dataset = str(base_cfg["_alpha_dataset"])
    key = f"{dataset}__mask{mask_mode}__Bout{int(tokenizer.B_out)}__nwin{len(contexts)}.npy"
    path = UNSEEN_CACHE / key
    if path.exists():
        return np.load(path)
    unseen = unseen_output_locals(tokenizer, contexts, targets, mask_mode)
    UNSEEN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = UNSEEN_CACHE / f"{key}.tmp{np.random.randint(1 << 30)}.npy"
    np.save(tmp, unseen)
    tmp.rename(path)
    return unseen


def next_token_distribution(model, tokenizer, contexts: np.ndarray, device: str):
    """Float64 softmax over output-segment columns + EOS, after the 128 context tokens.

    The prompt is [context tokens, EOS], matching the P20 one-step sampler, so
    the last logit row is the next-token distribution. Returns
    (output_segment_probs [n, B_out], eos_mass [n], scale [n]).
    """
    import torch

    model.eval()
    vocab = int(p18.total_vocab_size(tokenizer.B_in, tokenizer.B_out))
    column_mask = torch.full((vocab,), float("-inf"), device=device)
    column_mask[int(tokenizer.out_start):int(tokenizer.out_end)] = 0.0
    column_mask[int(p18.EOS_ID)] = 0.0
    column_mask = column_mask.to(dtype=torch.float64)
    seg_parts, eos_parts, scale_parts = [], [], []
    batch = 64
    with torch.no_grad():
        for start in range(0, len(contexts), batch):
            ctx = torch.as_tensor(contexts[start:start + batch])
            ctx_ids, ctx_mask, scale = tokenizer.context_input_transform(ctx)
            eos_col = torch.full((ctx_ids.shape[0], 1), int(p18.EOS_ID), dtype=ctx_ids.dtype)
            input_ids = torch.cat([ctx_ids, eos_col], dim=1).to(device)
            attention = torch.cat(
                [ctx_mask.to(torch.bool), torch.ones((ctx_ids.shape[0], 1), dtype=torch.bool)],
                dim=1,
            ).to(device)
            logits = model(input_ids=input_ids, attention_mask=attention.to(torch.long)).logits
            masked = logits[:, -1, :].to(dtype=torch.float64) + column_mask.unsqueeze(0)
            probs = torch.softmax(masked, dim=-1)
            seg_parts.append(probs[:, int(tokenizer.out_start):int(tokenizer.out_end)].detach().cpu().numpy())
            eos_parts.append(probs[:, int(p18.EOS_ID)].detach().cpu().numpy())
            scale_parts.append(scale.detach().cpu().numpy().astype(np.float64))
    return (
        np.concatenate(seg_parts, axis=0),
        np.concatenate(eos_parts, axis=0),
        np.concatenate(scale_parts, axis=0),
    )


def far_mass_frame(model, tokenizer, proto, base_cfg, contexts_train, targets_train, mask_mode, device, synthetic: bool):
    unseen = cached_unseen(base_cfg, tokenizer, contexts_train, targets_train, mask_mode)
    n_unseen = int(len(unseen))
    domains = e8.load_domains(base_cfg)
    context_length = int(base_cfg["data"]["context_length"])
    limit = int(proto["evaluation"]["eval_windows_per_channel"])
    edges = output_bin_edges_scaled(tokenizer)
    frames = []
    for domain, values in domains.items():
        endpoints = e8.evaluation_endpoints(values, base_cfg, "test", limit)
        windows = np.stack([
            np.asarray(values[int(ep) - context_length:int(ep)], dtype=np.float32)
            for ep in endpoints
        ])
        probs, eos_mass, scales = next_token_distribution(model, tokenizer, windows, device)
        if n_unseen:
            f_unseen = probs[:, unseen].sum(axis=1)
        else:
            f_unseen = np.zeros(len(windows), dtype=np.float64)
        if synthetic:
            f_vals = np.empty(len(windows), dtype=np.float64)
            n_far = np.empty(len(windows), dtype=np.float64)
            for i in range(len(windows)):
                p_true = true_cell_probs(edges * float(scales[i]), float(windows[i, -1]))
                far = p_true < TRUE_THRESHOLD
                f_vals[i] = float(probs[i, far].sum())
                n_far[i] = float(far.sum())
        else:
            f_vals = np.full(len(windows), np.nan)
            n_far = np.full(len(windows), np.nan)
        frames.append(pd.DataFrame({
            "window": np.arange(len(windows), dtype=int),
            "channel": domain.split("/", 1)[1],
            "F": f_vals,
            "n_far": n_far,
            "F_unseen": f_unseen.astype(np.float64),
            "n_unseen": n_unseen,
            "eos_mass": eos_mass.astype(np.float64),
        }))
    return pd.concat(frames, ignore_index=True), n_unseen


def all_tasks(proto: dict) -> pd.DataFrame:
    del proto  # grid is fixed by the spec; the protocol is validated separately
    rows = []
    b_in = p18.V_to_B(256)
    specs = []
    for mask in ("last", "dense"):
        for v_out in V_OUTS:
            for seed in SEEDS:
                specs.append(("ar1_phi0p6", mask, 1200, v_out, seed))
    for v_out in V_OUTS:
        for seed in SEEDS:
            specs.append(("ar1_phi0p6", "last", 4800, v_out, seed))
    for dataset in ("ETTh1", "traffic"):
        for mask in ("last", "dense"):
            for v_out in V_OUTS:
                for seed in SEEDS:
                    specs.append((dataset, mask, 1200, v_out, seed))
    for dataset, mask, steps, v_out, seed in specs:
        b_out = p18.V_to_B(v_out)
        rows.append({
            "job_id": f"a2__{dataset}__mask{mask}__steps{steps}__Vout{v_out}__seed{seed}",
            "dataset": dataset,
            "mask": mask,
            "steps": int(steps),
            "V_in": 256,
            "V_out": int(v_out),
            "B_in": int(b_in),
            "B_out": int(b_out),
            "V_total": int(p18.total_vocab_size(b_in, b_out)),
            "seed": int(seed),
        })
    frame = pd.DataFrame(rows)
    if len(frame) != 105 or frame["job_id"].duplicated().any():
        raise RuntimeError(f"job grid is {len(frame)}, expected 105 unique jobs")
    return frame


def queue_longest_first(tasks: pd.DataFrame) -> pd.DataFrame:
    rank = {
        ("traffic", "dense"): 0,
        ("traffic", "last"): 1,
        ("ETTh1", "dense"): 2,
        ("ar1_phi0p6", "dense"): 3,
        ("ETTh1", "last"): 4,
        ("ar1_phi0p6", "last"): 5,
    }
    out = tasks.copy()
    out["_rank"] = [rank[(d, m)] for d, m in zip(out["dataset"], out["mask"])]
    out = out.sort_values(["_rank", "steps", "V_out", "seed"], ascending=[True, False, True, True], kind="mergesort")
    return out.drop(columns=["_rank"]).reset_index(drop=True)


def replication_report(metrics: pd.DataFrame, dataset: str, mask: str, v_out: int, seed: int) -> pd.DataFrame:
    ref = P20_REF / f"p20__{dataset}__mask{mask}__Vout{v_out}__seed{seed}" / "metrics.csv"
    if not ref.exists():
        raise RuntimeError(f"missing P20 reference {ref}")
    old = pd.read_csv(ref, dtype={"channel": str})
    new = metrics.assign(channel=metrics["channel"].astype(str))
    merged = new.merge(old, on="channel", suffixes=("_new", "_old"))
    if len(merged) != len(metrics) or len(merged) != len(old):
        raise RuntimeError("channel mismatch against the P20 metrics file")
    rel = (merged["normalized_CRPS_new"] - merged["normalized_CRPS_old"]).abs() / merged["normalized_CRPS_old"]
    return pd.DataFrame({
        "channel": merged["channel"],
        "normalized_CRPS_new": merged["normalized_CRPS_new"],
        "normalized_CRPS_old": merged["normalized_CRPS_old"],
        "abs_rel": rel,
    })


def _halt(output: Path, message: str) -> None:
    (output / "STOP_BATCH").write_text(message + "\n", encoding="utf-8")
    raise RuntimeError(message)


def run_task(proto: dict, task: dict, device: str, output: Path) -> dict:
    import torch

    if (output / "STOP_BATCH").exists():
        raise RuntimeError(f"batch already stopped: {(output / 'STOP_BATCH').read_text().strip()}")
    job_dir = output / "jobs" / str(task["job_id"])
    if (job_dir / "DONE").exists():
        return {"job_id": task["job_id"], "status": "already_complete"}
    job_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(task["dataset"])
    mask_mode = str(task["mask"])
    steps = int(task["steps"])
    v_in, v_out, seed = int(task["V_in"]), int(task["V_out"]), int(task["seed"])
    b_in, b_out = p18.V_to_B(v_in), p18.V_to_B(v_out)
    if steps not in (1200, 4800):
        raise RuntimeError(f"refusing unspec'd step count {steps}")
    job_proto = copy.deepcopy(proto)
    job_proto["training"]["steps"] = steps
    base_cfg = dataset_base_cfg(job_proto, dataset)
    base_cfg["_alpha_dataset"] = dataset
    contexts, targets, channel_ids = p18arch.make_all_training_windows(job_proto, base_cfg)
    if dataset == "ar1_phi0p6" and len(contexts) != EXPECTED_POOL:
        raise RuntimeError(f"synthetic pool {len(contexts)} != {EXPECTED_POOL}")
    torch.manual_seed(seed)
    model, tokenizer, meta = p18arch.configure_decoder_pipeline(
        job_proto["architecture"], b_in, b_out, seed, device
    )
    n_params = int(sum(param.numel() for param in model.parameters()))
    lo, hi = map(float, job_proto["architecture"]["params_expected_range"])
    if int(model.get_input_embeddings().weight.shape[0]) != p18.total_vocab_size(b_in, b_out) or not lo <= n_params <= hi:
        raise RuntimeError(f"parameter-count check failed: {n_params}")
    train_start = time.monotonic()
    losses, label_stats = p20.train_decoder_dual_vocab(
        model, tokenizer, meta, contexts, targets, job_proto, seed, device, mask_mode
    )
    train_seconds = time.monotonic() - train_start
    losses_arr = np.asarray(losses, dtype=float)
    if len(losses_arr) != steps or not np.all(np.isfinite(losses_arr)):
        raise RuntimeError(f"training check failed for {task['job_id']}")
    torch.manual_seed(700000 + seed)
    eval_start = time.monotonic()
    metrics = p18arch.evaluate_decoder_dual_vocab(model, tokenizer, meta, job_proto, base_cfg, device)
    eval_seconds = time.monotonic() - eval_start
    metrics.insert(0, "job_id", task["job_id"])
    metrics.insert(1, "mask", mask_mode)
    metrics.insert(2, "steps", steps)
    metrics.insert(3, "V_in", v_in)
    metrics.insert(4, "V_out", v_out)
    metrics.insert(5, "B_in", b_in)
    metrics.insert(6, "B_out", b_out)
    metrics.insert(7, "V_total", p18.total_vocab_size(b_in, b_out))
    metrics.insert(8, "seed", seed)
    crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
    if not np.all(np.isfinite(crps)) or not np.all(crps > 0):
        raise RuntimeError(f"non-finite or non-positive CRPS for {task['job_id']}")
    if len(metrics) != len(np.unique(channel_ids)):
        raise RuntimeError(f"channel count mismatch for {task['job_id']}")
    far_start = time.monotonic()
    far, n_unseen = far_mass_frame(
        model, tokenizer, job_proto, base_cfg, contexts, targets, mask_mode, device,
        synthetic=(dataset == "ar1_phi0p6"),
    )
    far_seconds = time.monotonic() - far_start
    if dataset == "ar1_phi0p6":
        finite = np.isfinite(far["F"].to_numpy(dtype=float))
        inside = (far["F"] > 0) & (far["F"] < 1)
        if not (bool(np.all(finite)) and bool(np.all(inside))):
            raise RuntimeError(
                f"F check failed for {task['job_id']}: min={float(far['F'].min())} max={float(far['F'].max())}"
            )
    m_presentations = (
        float(steps) * float(job_proto["training"]["batch_size"])
        * float(label_stats["effective_targets_per_window_mean"])
    )
    repl = None
    if dataset in ("ETTh1", "traffic") and steps == 1200:
        repl = replication_report(metrics, dataset, mask_mode, v_out, seed)
        repl.to_csv(job_dir / "replication.csv", index=False)
        median_rel = float(repl["abs_rel"].median())
        max_rel = float(repl["abs_rel"].max())
        if median_rel > 0.05:
            _halt(output, (
                f"STOP replication median abs rel {median_rel:.6f} > 0.05 "
                f"for {task['job_id']} (max {max_rel:.6f})"
            ))
    else:
        median_rel = None
        max_rel = None
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    far.to_csv(job_dir / "far_mass.csv", index=False, na_rep="")
    pd.DataFrame({"step": np.arange(len(losses_arr)), "loss": losses_arr}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    metadata = {
        "job_id": task["job_id"], "dataset": dataset, "mask": mask_mode,
        "steps": steps, "V_in": v_in, "V_out": v_out, "B_out": int(tokenizer.B_out),
        "seed": seed, "n_params": n_params,
        "n_training_windows": int(len(contexts)),
        "n_unseen": int(n_unseen),
        "m_label_presentations": m_presentations,
        **label_stats,
        "train_wallclock_seconds": float(train_seconds),
        "eval_wallclock_seconds": float(eval_seconds),
        "far_wallclock_seconds": float(far_seconds),
        "median_normalized_CRPS": float(np.median(crps)),
        "mean_F": None if dataset != "ar1_phi0p6" else float(far["F"].mean()),
        "mean_n_far": None if dataset != "ar1_phi0p6" else float(far["n_far"].mean()),
        "mean_F_unseen": float(far["F_unseen"].mean()),
        "mean_eos_mass": float(far["eos_mass"].mean()),
        "replication_median_abs_rel": median_rel,
        "replication_max_abs_rel": max_rel,
        "completed_at_utc": e8.utc_now(),
        "host": socket.gethostname(),
        "device": device,
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (job_dir / "DONE").write_text("COMPLETE\n", encoding="ascii")
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "job_id": task["job_id"],
        "train_seconds": round(train_seconds, 1),
        "eval_seconds": round(eval_seconds, 1),
        "far_seconds": round(far_seconds, 1),
        "median_normalized_CRPS": float(np.median(crps)),
        "mean_F": metadata["mean_F"],
        "mean_n_far": metadata["mean_n_far"],
        "mean_F_unseen": metadata["mean_F_unseen"],
        "mean_eos_mass": metadata["mean_eos_mass"],
        "F_min": None if dataset != "ar1_phi0p6" else float(far["F"].min()),
        "F_max": None if dataset != "ar1_phi0p6" else float(far["F"].max()),
        "n_unseen": int(n_unseen),
        "m": m_presentations,
        "n_params": n_params,
        "n_training_windows": int(len(contexts)),
        "replication_median_abs_rel": median_rel,
        "replication_max_abs_rel": max_rel,
        **label_stats,
    }


def run_shard(proto: dict, output: Path, shard_index: int, num_shards: int, device: str) -> None:
    import torch
    torch.set_num_threads(8)
    queue = pd.read_csv(output / "a2_queue.csv")
    selected = queue.reset_index(drop=True).iloc[int(shard_index)::int(num_shards)].to_dict("records")
    print(f"[alpha_diag shard {shard_index}/{num_shards}] {len(selected)} jobs device={device}", flush=True)
    for task in selected:
        if (output / "STOP_BATCH").exists():
            print("STOP_BATCH set; shard exiting", flush=True)
            raise RuntimeError((output / "STOP_BATCH").read_text().strip())
        info = run_task(proto, task, device, output)
        print(json.dumps(info), flush=True)


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    tasks = all_tasks(proto)
    queue = queue_longest_first(tasks)
    tasks.to_csv(output / "a2_tasks.csv", index=False)
    queue.to_csv(output / "a2_queue.csv", index=False)
    print(json.dumps({"tasks": int(len(queue)), "first": queue.iloc[0]["job_id"], "last": queue.iloc[-1]["job_id"]}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[
        "validate", "write-synthetic", "list-tasks", "preregister", "run-job", "run-shard", "count-params", "precompute-unseen",
    ])
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--job-id")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--V-out", type=int, default=1024)
    parser.add_argument("--dataset")
    parser.add_argument("--mask")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}))
    elif args.command == "write-synthetic":
        print(json.dumps(write_synthetic_csv(Path(proto["execution"]["data_root"]) / "ar1_phi0p6.csv")))
    elif args.command == "list-tasks":
        print(all_tasks(proto).to_csv(index=False), end="")
    elif args.command == "preregister":
        preregister(proto, output)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        tasks = all_tasks(proto)
        row = tasks[tasks["job_id"] == args.job_id]
        if len(row) != 1:
            raise RuntimeError(f"unknown job {args.job_id}")
        print(json.dumps(run_task(proto, row.iloc[0].to_dict(), args.device, output), indent=2))
    elif args.command == "run-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        run_shard(proto, output, args.shard_index, args.num_shards, args.device)
    elif args.command == "precompute-unseen":
        import torch
        torch.set_num_threads(8)
        base_cfg = dataset_base_cfg(proto, args.dataset)
        base_cfg["_alpha_dataset"] = args.dataset
        contexts, targets, _ch = p18arch.make_all_training_windows(proto, base_cfg)
        for v_out in V_OUTS:
            _m, tok, _meta = p18arch.configure_decoder_pipeline(
                proto["architecture"], p18.V_to_B(256), p18.V_to_B(v_out), 0, "cpu"
            )
            u = cached_unseen(base_cfg, tok, contexts, targets, args.mask)
            print(json.dumps({"dataset": args.dataset, "mask": args.mask, "V_out": v_out,
                              "n_unseen": int(len(u))}), flush=True)
    elif args.command == "count-params":
        model, _tok, _meta = p18arch.configure_decoder_pipeline(
            proto["architecture"], p18.V_to_B(256), p18.V_to_B(args.V_out), 0, "cpu"
        )
        print(json.dumps({
            "V_out": args.V_out,
            "B_out": p18.V_to_B(args.V_out),
            "params": int(sum(param.numel() for param in model.parameters())),
        }))


if __name__ == "__main__":
    main()
