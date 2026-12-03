#!/usr/bin/env python3
"""P18-arch: decoder-only causal LM version of the dual-vocab factorial.

Signal P18_arch (protocol p18_arch_decoder.yaml, status
preregistered_frozen_before_any_result): the same 3x3 (V_in x V_out) grid as
P18/P18-ext/P18-ext-2, run on all eight P15 datasets (ETTh1, ETTh2, ETTm1,
ETTm2, electricity, exchange_rate, weather, traffic), with the model
architecture swapped from seq2seq Chronos-T5 tiny to a decoder-only causal
LM (GPT-2-shaped, four layers, four heads, embed dim 256, context 192).
Descriptive experiment -- no pass/fail line; it reports eight 3x3
surfaces.

Reused, byte-for-byte identical to the P18 family:
  * segmented dual-vocab tokeniser (DualVocabTokenizer, bin_centers,
    bin_boundaries, output_transform, V_to_B, total_vocab_size, segment
    ranges, PAD/EOS/N_SPECIAL/R_OUT_SCALED)
  * eight-dataset channel resolution (resolve_channels in P18-ext for
    ETTh1..traffic; delegates to run_p15_replication.resolve_domain_columns
    for the five P15 datasets)
  * frozen data loader / window selector / eval endpoints from run_e8_chronos
  * normalised CRPS scorer from run_e8_chronos
  * cluster bootstrap from run_p18_factorial._cluster_bootstrap

New in P18-arch:
  * configure_decoder_pipeline builds a GPT2LMHeadModel with the segmented
    vocabulary (V_total = 2 + B_in + B_out).
  * train_decoder_dual_vocab: single-step next-token CE on the last
    (context, EOS) -> label position, with logits masked to the output
    segment and standard cross-entropy on label_id (masked positions get
    label -100).
  * sample_from_decoder_dual_vocab: generate one token with the same
    output-segment logits processor as P18.
  * evaluate_decoder_dual_vocab: per-channel normalised CRPS on the test
    split, mirroring P18.evaluate_dual_vocab exactly except for the
    generation call.

Frozen module policy: run_e8_chronos, run_p18_factorial, run_p18_ext_factorial,
run_p15_replication are imported and NEVER modified. If any of them changes
on disk relative to the SHAs pinned in the protocol, this runner refuses to
run.
"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Frozen upstream modules; imported, never modified.
import run_e8_chronos as e8
import run_p18_factorial as p18
import run_p18_ext_factorial as p18ext
import run_p15_replication as p15

PROTOCOL_PATH = HERE / "p18_arch_decoder.yaml"

FAMILY = "scratch_decoder_only_gpt2_shaped"
N_SPECIAL_TOKENS = p18.N_SPECIAL_TOKENS
PAD_ID = p18.PAD_ID
EOS_ID = p18.EOS_ID
R_OUT_SCALED = p18.R_OUT_SCALED

DATASET_ORDER = [
    "ETTh1",
    "ETTh2",
    "ETTm1",
    "ETTm2",
    "exchange_rate",
    "electricity",
    "weather",
    "traffic",
]


# ---------------------------------------------------------------------------
# protocol loading + validation
# ---------------------------------------------------------------------------


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P18-arch protocol is not frozen before results")
    base = proto["base"]
    if e8.sha256(HERE / base["config_file"]) != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["runner_file"]) != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p18_runner_file"]) != base["p18_runner_sha256"]:
        raise RuntimeError("frozen P18 runner drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p18_protocol_file"]) != base["p18_protocol_sha256"]:
        raise RuntimeError("frozen P18 protocol drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p18_ext_runner_file"]) != base["p18_ext_runner_sha256"]:
        raise RuntimeError("frozen P18-ext runner drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p18_ext_protocol_file"]) != base["p18_ext_protocol_sha256"]:
        raise RuntimeError("frozen P18-ext protocol drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p15_runner_file"]) != base["p15_runner_sha256"]:
        raise RuntimeError("frozen P15 runner drifted; refusing to run P18-arch")
    if e8.sha256(HERE / base["p15_protocol_file"]) != base["p15_protocol_sha256"]:
        raise RuntimeError("frozen P15 protocol drifted; refusing to run P18-arch")

    arch = proto["architecture"]
    if arch["family"] != FAMILY:
        raise RuntimeError(f"architecture.family drifted from {FAMILY!r}: {arch['family']!r}")
    if arch["huggingface_class"] != "transformers.GPT2LMHeadModel":
        raise RuntimeError("architecture.huggingface_class drifted from GPT2LMHeadModel")
    if arch["config_class"] != "transformers.GPT2Config":
        raise RuntimeError("architecture.config_class drifted from GPT2Config")
    if int(arch["n_layer"]) != 4:
        raise RuntimeError("architecture.n_layer drifted from 4")
    if int(arch["n_head"]) != 4:
        raise RuntimeError("architecture.n_head drifted from 4")
    if int(arch["n_embd"]) != 256:
        raise RuntimeError("architecture.n_embd drifted from 256")
    if int(arch["n_positions"]) != 192:
        raise RuntimeError("architecture.n_positions drifted from 192")

    design = proto["design"]
    if list(map(int, design["V_in_grid"])) != [256, 1024, 4096]:
        raise RuntimeError("V_in grid drifted from frozen [256, 1024, 4096]")
    if list(map(int, design["V_out_grid"])) != [256, 1024, 4096]:
        raise RuntimeError("V_out grid drifted from frozen [256, 1024, 4096]")
    if int(design["n_special_tokens"]) != N_SPECIAL_TOKENS:
        raise RuntimeError("n_special_tokens drifted from 2")
    if list(map(int, design["seeds"])) != [6501, 6502, 6503, 6504, 6505]:
        raise RuntimeError("seed set drifted from frozen [6501..6505]")
    if int(design["steps_must_equal"]) != 1200:
        raise RuntimeError("training steps drifted from 1200")
    if int(design["batch_size_must_equal"]) != 32:
        raise RuntimeError("batch size drifted from 32")

    training = proto["training"]
    if int(training["steps"]) != 1200:
        raise RuntimeError("training.steps drifted")
    if int(training["batch_size"]) != 32:
        raise RuntimeError("training.batch_size drifted")
    if float(training["learning_rate"]) != 5.0e-4:
        raise RuntimeError("learning_rate drifted from 5e-4")
    if float(training["weight_decay"]) != 0.01:
        raise RuntimeError("weight_decay drifted from 0.01")
    if float(training["gradient_clip_norm"]) != 1.0:
        raise RuntimeError("grad clip norm drifted from 1.0")

    evaluation = proto["evaluation"]
    if int(evaluation["eval_windows_per_channel"]) != 1000:
        raise RuntimeError("eval_windows_per_channel drifted from 1000")
    if int(evaluation["forecast_samples"]) != 20:
        raise RuntimeError("forecast_samples drifted from 20")

    data = proto["data"]
    if float(data["train_fraction"]) != 1.0:
        raise RuntimeError("train_fraction drifted from 1.0")
    if float(data["value_range_scaled_R_out"]) != R_OUT_SCALED:
        raise RuntimeError("value_range_scaled_R_out drifted from 15.0")
    if int(data["context_length"]) != 128:
        raise RuntimeError("context_length drifted from 128")
    ds_names = [d["name"] for d in data["datasets"]]
    if ds_names != DATASET_ORDER:
        raise RuntimeError(f"dataset set drifted from {DATASET_ORDER}: {ds_names}")

    boot = proto["summarization"]["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918281:
        raise RuntimeError("bootstrap parameters drifted from 10000 / 918281")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("bootstrap confidence drifted from 0.95")

    gpu_pool = sorted(map(int, proto["execution"]["gpu_pool"]))
    if gpu_pool != [4, 5, 6, 7]:
        raise RuntimeError("GPU pool drifted from frozen [4, 5, 6, 7]")
    gpu_map = {k: int(v) for k, v in proto["execution"]["gpu_assignment_static"].items()}
    expected_map = {
        "ETTh1": 4, "ETTh2": 4,
        "ETTm1": 5, "ETTm2": 5,
        "electricity": 6, "exchange_rate": 6,
        "weather": 7, "traffic": 7,
    }
    if gpu_map != expected_map:
        raise RuntimeError(f"static GPU assignment drifted: {gpu_map} vs {expected_map}")


# ---------------------------------------------------------------------------
# channel resolution (delegated to P18-ext-style adapter but 8 datasets)
# ---------------------------------------------------------------------------


def _dataset_spec(proto: dict, name: str) -> dict:
    for d in proto["data"]["datasets"]:
        if d["name"] == name:
            return d
    raise KeyError(f"dataset {name!r} not in protocol")


def _p15_style_proto(proto: dict, dataset_name: str) -> dict:
    """Return a P15-shaped protocol dict scoped to one dataset for P15 helper reuse."""
    spec = _dataset_spec(proto, dataset_name)
    p15_spec = dict(spec)
    return {
        "dataset_spec": {
            "authoritative_root": proto["data"]["authoritative_root"],
            "channel_subsample_rng_seed": int(proto["data"]["channel_subsample_rng_seed"]),
            "per_dataset": {dataset_name: p15_spec},
        }
    }


def resolve_channels(proto: dict, dataset_name: str) -> list[str]:
    spec = _dataset_spec(proto, dataset_name)
    root = Path(proto["data"]["authoritative_root"])
    csv_path = root / spec["file"]
    if not csv_path.exists():
        raise FileNotFoundError(f"authoritative dataset missing: {csv_path}")
    policy = spec["channel_policy"]
    if policy == "use_all":
        cols = list(spec["domain_columns_all"])
        header = pd.read_csv(csv_path, nrows=0).columns.tolist()
        missing = [c for c in cols if c not in header]
        if missing:
            raise RuntimeError(
                f"{dataset_name}: preregistered columns missing from CSV header: {missing}"
            )
        return cols
    if policy == "use_all_non_date_columns":
        # Same semantics P15 uses: delegate; do not hard-code the list. Enforce
        # only the pinned length.
        p15_proto = _p15_style_proto(proto, dataset_name)
        cols = p15.resolve_domain_columns(p15_proto, dataset_name, csv_path)
        if len(cols) != int(spec["n_channels_used"]):
            raise RuntimeError(
                f"{dataset_name}: expected {spec['n_channels_used']} channels, got {len(cols)}"
            )
        return cols
    if policy == "subsample_32_via_default_rng_424242":
        p15_proto = _p15_style_proto(proto, dataset_name)
        cols = p15.resolve_domain_columns(p15_proto, dataset_name, csv_path)
        known = list(spec.get("known_sampled_columns_ordered", []))
        if known and cols != known:
            raise RuntimeError(
                f"{dataset_name}: P15 resampling drifted from golden list.\n"
                f"  observed: {cols}\n"
                f"  expected: {known}"
            )
        return cols
    raise RuntimeError(f"{dataset_name}: unrecognized channel_policy {policy}")


# ---------------------------------------------------------------------------
# per-dataset e8-compatible base cfg synthesis
# ---------------------------------------------------------------------------


def build_e8_compatible_base_cfg(proto: dict, dataset_name: str) -> dict:
    """Return an e8-shaped cfg dict pointing at one P18-arch dataset."""
    spec = _dataset_spec(proto, dataset_name)
    frozen = e8.read_yaml(HERE / proto["base"]["config_file"])
    cfg = copy.deepcopy(frozen)
    cfg["data"] = copy.deepcopy(frozen["data"])
    cfg["data"]["authoritative_root"] = proto["data"]["authoritative_root"]
    cfg["data"]["datasets"] = [
        {
            "name": dataset_name,
            "file": spec["file"],
            "domain_columns": resolve_channels(proto, dataset_name),
        }
    ]
    cfg["data"]["split"] = {
        "train": float(proto["data"]["split"]["train"]),
        "dev": float(proto["data"]["split"]["dev"]),
        "test": float(proto["data"]["split"]["test"]),
        "chronology_preserved": True,
    }
    cfg["data"]["train_fraction"] = float(proto["data"]["train_fraction"])
    cfg["data"]["context_length"] = int(proto["data"]["context_length"])
    cfg["evaluation"] = copy.deepcopy(frozen["evaluation"])
    cfg["evaluation"]["stage3_test_windows_per_domain"] = int(
        proto["evaluation"]["eval_windows_per_channel"]
    )
    return cfg


# ---------------------------------------------------------------------------
# decoder-only pipeline construction (GPT-2 shaped)
# ---------------------------------------------------------------------------


def configure_decoder_pipeline(arch_cfg: dict, B_in: int, B_out: int, seed: int, device: str):
    """Build a decoder-only causal LM with vocab_size = V_total.

    Returns (hf_model, tokenizer, meta_config). meta_config is a lightweight
    object exposing the fields the training / eval helpers need (context_length,
    forecast_samples, PAD/EOS ids).
    """
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(int(seed))
    V_total = p18.total_vocab_size(B_in, B_out)
    hf_config = GPT2Config(
        vocab_size=int(V_total),
        n_positions=int(arch_cfg["n_positions"]),
        n_embd=int(arch_cfg["n_embd"]),
        n_layer=int(arch_cfg["n_layer"]),
        n_head=int(arch_cfg["n_head"]),
        activation_function=str(arch_cfg["activation_function"]),
        attn_pdrop=float(arch_cfg["attn_pdrop"]),
        embd_pdrop=float(arch_cfg["embd_pdrop"]),
        resid_pdrop=float(arch_cfg["resid_pdrop"]),
        bos_token_id=int(EOS_ID),
        eos_token_id=int(EOS_ID),
        pad_token_id=int(PAD_ID),
    )
    hf_model = GPT2LMHeadModel(hf_config)
    hf_model = hf_model.to(device)

    tokenizer = p18.DualVocabTokenizer(B_in=int(B_in), B_out=int(B_out), R=R_OUT_SCALED)

    meta_config = {
        "context_length": 128,
        "n_tokens": int(V_total),
        "n_special_tokens": int(N_SPECIAL_TOKENS),
        "pad_token_id": int(PAD_ID),
        "eos_token_id": int(EOS_ID),
        "use_eos_token": True,
        "num_samples": 20,
        "temperature": 1.0,
        "top_k": 50,
        "top_p": 1.0,
        "model_type": "decoder_only",
    }
    return hf_model, tokenizer, meta_config


# ---------------------------------------------------------------------------
# training loop: last-position CE on output-segment
# ---------------------------------------------------------------------------


def train_decoder_dual_vocab(
    hf_model,
    tokenizer: p18.DualVocabTokenizer,
    meta_config: dict,
    contexts: np.ndarray,
    targets: np.ndarray,
    proto: dict,
    seed: int,
    device: str,
) -> list[float]:
    """Train the decoder-only model with next-token CE at the last position.

    Layout per example:
        input_ids = [ctx_1, ..., ctx_L, EOS, label]   (length L+2)
        labels    = [-100 , ...,  -100, -100, label]  (only last position learns)

    HF GPT2LMHeadModel implements standard next-token prediction: it computes
    logits at every position and shifts labels internally (labels[t]
    corresponds to input_ids[t] predicting input_ids[t+1]). So to make the
    loss come from the last input position predicting the label, we place
    label at position L+2 in labels and set every other position to -100.

    We further mask each logits row to (output_segment U {EOS}) before the
    cross-entropy is computed. The cleanest way to do that is to compute the
    logits ourselves and pass masked logits through F.cross_entropy on the
    last position only. HF's built-in labels-shift is not flexible enough
    to accept a per-vocab mask, so we do it manually.
    """
    import torch
    import torch.nn.functional as F

    steps = int(proto["training"]["steps"])
    batch_size = int(proto["training"]["batch_size"])
    lr = float(proto["training"]["learning_rate"])
    wd = float(proto["training"]["weight_decay"])
    clip = float(proto["training"]["gradient_clip_norm"])
    optimizer = torch.optim.AdamW(hf_model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(int(seed))
    hf_model.train()

    out_start = int(tokenizer.out_start)
    out_end = int(tokenizer.out_end)
    V_total = int(p18.total_vocab_size(tokenizer.B_in, tokenizer.B_out))
    eos_id = int(EOS_ID)

    # Precompute the allowed-column mask once (device tensor).
    mask_vec = torch.full((V_total,), float("-inf"), device=device)
    mask_vec[out_start:out_end] = 0.0
    mask_vec[eos_id] = 0.0

    losses: list[float] = []
    for _ in range(steps):
        indices = rng.integers(0, len(contexts), size=batch_size)
        context_t = torch.as_tensor(contexts[indices])
        target_t = torch.as_tensor(targets[indices])
        # Tokenise context -> input-segment token ids (B, L) + scale.
        ctx_ids, ctx_mask, scale = tokenizer.context_input_transform(context_t)
        # Tokenise label -> output-segment token ids (B, 1).
        lbl_ids, lbl_mask = tokenizer.label_input_transform(target_t, scale)
        # Build the flat causal LM sequence: [ctx..., EOS, label], (B, L+2).
        B = ctx_ids.shape[0]
        eos_col = torch.full((B, 1), eos_id, dtype=ctx_ids.dtype)
        input_ids = torch.cat([ctx_ids, eos_col, lbl_ids], dim=1).to(device)
        # Attention mask: 1 everywhere (padding-inside-context would be all-1
        # anyway because contexts are full-length; but we build it to be safe).
        attn = torch.cat(
            [ctx_mask.to(torch.bool), torch.ones((B, 1), dtype=torch.bool), lbl_mask.to(torch.bool)],
            dim=1,
        ).to(device)
        # Forward pass -> logits over V_total at every position.
        output = hf_model(input_ids=input_ids, attention_mask=attn.to(torch.long))
        logits = output.logits  # (B, L+2, V_total)
        # Take the logits at position L (which predicts the token at L+1 = label).
        # Sequence has length L+2, so predict-label position is index L (0-based),
        # since label sits at index L+1.
        L_ctx = int(ctx_ids.shape[1])
        pred_logits = logits[:, L_ctx, :]  # (B, V_total). L_ctx = L; the EOS
        # token sits at index L, so predicting the token at index L+1 = label
        # is the logits at index L. This mirrors "next-token prediction: to
        # predict token[i+1], use logits[i]".
        pred_logits = pred_logits + mask_vec.unsqueeze(0)
        label_target = lbl_ids[:, 0].to(device)  # (B,)
        # Any position with lbl_mask False (NaN target) is ignored.
        valid = lbl_mask[:, 0].to(device)
        if valid.any():
            loss = F.cross_entropy(pred_logits[valid], label_target[valid])
        else:
            loss = torch.zeros((), device=device, requires_grad=True)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hf_model.parameters(), clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


# ---------------------------------------------------------------------------
# generation: sample from the OUTPUT segment only using the decoder-only model
# ---------------------------------------------------------------------------


def sample_from_decoder_dual_vocab(
    hf_model,
    tokenizer: p18.DualVocabTokenizer,
    meta_config: dict,
    context_tensor,
    num_samples: int,
    device: str,
) -> "torch.Tensor":
    """Sample num_samples one-step forecasts. Returns (B, num_samples, 1).

    Uses the same output-segment logits processor as P18. Prompt for
    generation is [ctx..., EOS] and the model produces one new token.
    """
    import torch

    ctx_ids, ctx_mask, scale = tokenizer.context_input_transform(context_tensor)
    B = ctx_ids.shape[0]
    eos_col = torch.full((B, 1), int(EOS_ID), dtype=ctx_ids.dtype)
    input_ids = torch.cat([ctx_ids, eos_col], dim=1).to(device)
    attention_mask = torch.cat(
        [ctx_mask.to(torch.bool), torch.ones((B, 1), dtype=torch.bool)], dim=1
    ).to(device)
    hf_model.eval()
    out_start = int(tokenizer.out_start)
    out_end = int(tokenizer.out_end)
    V_total = int(p18.total_vocab_size(tokenizer.B_in, tokenizer.B_out))
    eos_id = int(EOS_ID)
    mask_vec = torch.full((V_total,), float("-inf"), device=device)
    mask_vec[out_start:out_end] = 0.0
    mask_vec[eos_id] = 0.0

    with torch.no_grad():
        output = hf_model(input_ids=input_ids, attention_mask=attention_mask.to(torch.long))
        # last-position logits predict the next token (i.e. the forecast).
        pred_logits = output.logits[:, -1, :]  # (B, V_total)
        pred_logits = pred_logits + mask_vec.unsqueeze(0)
        temperature = float(meta_config["temperature"])
        top_k = int(meta_config["top_k"])
        # Apply top_k to allowed logits.
        scaled = pred_logits / max(temperature, 1e-8)
        if top_k > 0 and top_k < V_total:
            topk_vals, topk_idx = torch.topk(scaled, k=top_k, dim=-1)
            mask_out = torch.full_like(scaled, float("-inf"))
            mask_out.scatter_(1, topk_idx, topk_vals)
            scaled = mask_out
        probs = torch.softmax(scaled, dim=-1)  # (B, V_total)
        sample_ids = torch.multinomial(probs, num_samples=int(num_samples), replacement=True)
        # sample_ids: (B, num_samples). Shape into (B, num_samples, H=1).
        sample_ids = sample_ids.unsqueeze(-1)
    values = tokenizer.output_transform(sample_ids.to(scale.device), scale)
    return values.detach().cpu()


# ---------------------------------------------------------------------------
# evaluation (mirrors P18.evaluate_dual_vocab but calls the decoder sampler)
# ---------------------------------------------------------------------------


def evaluate_decoder_dual_vocab(
    hf_model,
    tokenizer: p18.DualVocabTokenizer,
    meta_config: dict,
    proto: dict,
    base_cfg: dict,
    device: str,
) -> pd.DataFrame:
    """Per-channel normalised CRPS on the test split with the frozen limit."""
    import torch

    domains = e8.load_domains(base_cfg)
    context_length = int(base_cfg["data"]["context_length"])
    limit = int(proto["evaluation"]["eval_windows_per_channel"])
    forecast_samples = int(proto["evaluation"]["forecast_samples"])
    hf_model.eval()
    rows = []
    eval_batch_size = 16
    for domain, values in domains.items():
        train_end, _ = e8.split_indices(len(values), base_cfg)
        train_values = values[:train_end]
        center = float(np.mean(train_values))
        normalizer = float(np.mean(np.abs(train_values - center)))
        if not normalizer > 0:
            normalizer = 1.0
        endpoints = e8.evaluation_endpoints(values, base_cfg, "test", limit)
        crps_values = []
        for start in range(0, len(endpoints), eval_batch_size):
            batch_endpoints = endpoints[start:start + eval_batch_size]
            context_tensors = [
                torch.as_tensor(values[endpoint - context_length:endpoint])
                for endpoint in batch_endpoints
            ]
            context_tensor = p18._left_pad_and_stack_1D(context_tensors)
            samples = sample_from_decoder_dual_vocab(
                hf_model, tokenizer, meta_config, context_tensor, forecast_samples, device
            ).numpy()
            for row_i, endpoint in enumerate(batch_endpoints):
                target = float(values[endpoint])
                crps_values.append(e8.sample_crps(samples[row_i, :, 0], target) / normalizer)
        rows.append(
            {
                "cluster_id": domain,
                "dataset": domain.split("/", 1)[0],
                "channel": domain.split("/", 1)[1],
                "split": "test",
                "horizon": 1,
                "n_eval_windows": int(len(endpoints)),
                "normalized_CRPS": float(np.mean(crps_values)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# training windows (reuse p18 helper, but with the P18-arch base_cfg)
# ---------------------------------------------------------------------------


def make_all_training_windows(proto: dict, base_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full train pool over the resolved channels using the frozen e8 helpers."""
    return p18.make_all_training_windows(proto, base_cfg)


# ---------------------------------------------------------------------------
# job manifest
# ---------------------------------------------------------------------------


def all_tasks(proto: dict) -> pd.DataFrame:
    rows = []
    design = proto["design"]
    datasets = [d["name"] for d in proto["data"]["datasets"]]
    for dataset_name in datasets:
        for V_in in map(int, design["V_in_grid"]):
            for V_out in map(int, design["V_out_grid"]):
                for seed in map(int, design["seeds"]):
                    B_in = p18.V_to_B(V_in)
                    B_out = p18.V_to_B(V_out)
                    V_total = p18.total_vocab_size(B_in, B_out)
                    job_id = f"p18arch__{dataset_name}__Vin{V_in}__Vout{V_out}__seed{seed}"
                    rows.append(
                        {
                            "job_id": job_id,
                            "dataset": dataset_name,
                            "V_in": V_in,
                            "V_out": V_out,
                            "B_in": B_in,
                            "B_out": B_out,
                            "V_total": V_total,
                            "seed": seed,
                        }
                    )
    frame = pd.DataFrame(rows)
    if frame["job_id"].duplicated().any():
        raise RuntimeError("duplicate job ids in P18-arch manifest")
    return frame


def queue_ordered_tasks(tasks: pd.DataFrame) -> pd.DataFrame:
    """Frozen order: (dataset preregistered order, V_in asc, V_out asc, seed asc)."""
    tasks = tasks.copy()
    tasks["_dataset_rank"] = tasks["dataset"].map({n: i for i, n in enumerate(DATASET_ORDER)})
    if tasks["_dataset_rank"].isnull().any():
        unknown = tasks.loc[tasks["_dataset_rank"].isnull(), "dataset"].unique().tolist()
        raise RuntimeError(f"unknown dataset in manifest: {unknown}")
    ordered = (
        tasks.sort_values(["_dataset_rank", "V_in", "V_out", "seed"], kind="mergesort")
        .drop(columns=["_dataset_rank"])
        .reset_index(drop=True)
    )
    return ordered


# ---------------------------------------------------------------------------
# preregister
# ---------------------------------------------------------------------------


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P18-arch results exist")
    tasks = all_tasks(proto)
    queue = queue_ordered_tasks(tasks)
    tasks.to_csv(output / "p18arch_tasks.csv", index=False)
    queue.to_csv(output / "p18arch_queue.csv", index=False)
    manifest = {
        "schema_version": 1,
        "run_id": proto["run_id"],
        "signal": proto["signal"],
        "status": "PREREGISTERED",
        "preregistered_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "base_config_sha256": proto["base"]["config_sha256"],
        "base_runner_sha256": proto["base"]["runner_sha256"],
        "p18_runner_sha256": proto["base"]["p18_runner_sha256"],
        "p18_ext_runner_sha256": proto["base"]["p18_ext_runner_sha256"],
        "p15_runner_sha256": proto["base"]["p15_runner_sha256"],
        "expected_tasks_total": int(len(tasks)),
        "gpu_pool": list(map(int, proto["execution"]["gpu_pool"])),
        "gpu_assignment_static": dict(proto["execution"]["gpu_assignment_static"]),
        "num_shards_per_dataset": int(proto["execution"]["num_shards_per_dataset"]),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p18arch_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "expected_tasks": len(tasks)}, indent=2))


# ---------------------------------------------------------------------------
# per-task runner
# ---------------------------------------------------------------------------


def run_task(proto: dict, task: dict, device: str, output: Path) -> dict:
    """Train + evaluate one cell; idempotent on DONE."""
    import torch

    job_dir = output / "jobs" / task["job_id"]
    if (job_dir / "DONE").exists():
        return {"job_id": task["job_id"], "status": "already_complete"}
    job_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = str(task["dataset"])
    V_in = int(task["V_in"])
    V_out = int(task["V_out"])
    seed = int(task["seed"])
    B_in = p18.V_to_B(V_in)
    B_out = p18.V_to_B(V_out)
    V_total = p18.total_vocab_size(B_in, B_out)
    base_cfg = build_e8_compatible_base_cfg(proto, dataset_name)
    contexts, targets, channel_ids = make_all_training_windows(proto, base_cfg)
    torch.manual_seed(seed)
    hf_model, tokenizer, meta_config = configure_decoder_pipeline(
        proto["architecture"], B_in=B_in, B_out=B_out, seed=seed, device=device
    )
    embedding = hf_model.get_input_embeddings().weight
    if int(embedding.shape[0]) != V_total:
        raise RuntimeError(
            f"EXECUTION_FAILURE: embedding rows {embedding.shape[0]} != V_total {V_total}"
        )
    n_params = int(sum(p.numel() for p in hf_model.parameters()))
    params_lo, params_hi = map(float, proto["architecture"]["params_expected_range"])
    if not (params_lo <= n_params <= params_hi):
        raise RuntimeError(
            f"EXECUTION_FAILURE: model has {n_params:,} params, outside "
            f"expected range [{params_lo:.0f}, {params_hi:.0f}] for V_total={V_total}"
        )
    train_start = time.monotonic()
    losses = train_decoder_dual_vocab(
        hf_model, tokenizer, meta_config, contexts, targets, proto, seed=seed, device=device
    )
    train_wallclock = time.monotonic() - train_start
    losses_arr = np.asarray(losses, dtype=float)
    training_gates = {
        "n_steps": int(len(losses_arr)),
        "losses_all_finite": bool(np.all(np.isfinite(losses_arr))),
        "initial_loss": float(losses_arr[0]) if len(losses_arr) else float("nan"),
        "final_loss": float(losses_arr[-1]) if len(losses_arr) else float("nan"),
        "final_leq_initial": bool(losses_arr[-1] <= losses_arr[0]) if len(losses_arr) else False,
        "steps_match_1200": bool(int(len(losses_arr)) == 1200),
        "mean_first_100": float(np.mean(losses_arr[:100])) if len(losses_arr) >= 100 else float("nan"),
        "mean_last_100": float(np.mean(losses_arr[-100:])) if len(losses_arr) >= 100 else float("nan"),
        "params": n_params,
    }
    if not training_gates["losses_all_finite"] or not training_gates["steps_match_1200"]:
        raise RuntimeError(
            f"EXECUTION_FAILURE: training gate failed for {task['job_id']}: {training_gates}"
        )
    eval_seed = 700000 + seed
    torch.manual_seed(eval_seed)
    eval_start = time.monotonic()
    metrics = evaluate_decoder_dual_vocab(
        hf_model, tokenizer, meta_config, proto, base_cfg, device
    )
    eval_wallclock = time.monotonic() - eval_start
    metrics.insert(0, "job_id", task["job_id"])
    metrics.insert(1, "V_in", V_in)
    metrics.insert(2, "V_out", V_out)
    metrics.insert(3, "B_in", B_in)
    metrics.insert(4, "B_out", B_out)
    metrics.insert(5, "V_total", V_total)
    metrics.insert(6, "seed", seed)
    if not np.all(np.isfinite(metrics["normalized_CRPS"])):
        raise RuntimeError(f"EXECUTION_FAILURE: non-finite CRPS for {task['job_id']}")
    if not np.all(metrics["normalized_CRPS"] > 0):
        raise RuntimeError(f"EXECUTION_FAILURE: non-positive CRPS for {task['job_id']}")
    if len(metrics) != len(np.unique(channel_ids)):
        raise RuntimeError(
            f"EXECUTION_FAILURE: {task['job_id']} produced {len(metrics)} rows, "
            f"expected {len(np.unique(channel_ids))}"
        )
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    pd.DataFrame({"step": np.arange(len(losses_arr)), "loss": losses_arr}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    metadata = {
        "job_id": task["job_id"],
        "dataset": dataset_name,
        "V_in": V_in,
        "V_out": V_out,
        "B_in": B_in,
        "B_out": B_out,
        "V_total": V_total,
        "seed": seed,
        "family": FAMILY,
        "training_gates": training_gates,
        "train_wallclock_seconds": float(train_wallclock),
        "eval_wallclock_seconds": float(eval_wallclock),
        "eval_sampling_seed": int(eval_seed),
        "n_channels": int(len(np.unique(channel_ids))),
        "n_training_windows": int(len(contexts)),
        "device": device,
        "host": socket.gethostname(),
        "completed_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "base_config_sha256": proto["base"]["config_sha256"],
        "base_runner_sha256": proto["base"]["runner_sha256"],
        "p18_runner_sha256": proto["base"]["p18_runner_sha256"],
        "p18_ext_runner_sha256": proto["base"]["p18_ext_runner_sha256"],
    }
    (job_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    (job_dir / "DONE").write_text("COMPLETE\n", encoding="ascii")
    return {
        "job_id": task["job_id"],
        "train_seconds": round(train_wallclock, 1),
        "eval_seconds": round(eval_wallclock, 1),
        "median_normalized_CRPS": float(metrics["normalized_CRPS"].median()),
    }


# ---------------------------------------------------------------------------
# shard runner
# ---------------------------------------------------------------------------


def run_shard(
    proto: dict,
    output: Path,
    dataset: str,
    shard_index: int,
    num_shards: int,
    device: str,
) -> None:
    queue_path = output / "p18arch_queue.csv"
    if not queue_path.exists():
        raise RuntimeError("run preregister before any shard")
    queue = pd.read_csv(queue_path)
    if dataset not in set(queue["dataset"]):
        raise RuntimeError(f"dataset {dataset!r} not in queue")
    subset = queue[queue["dataset"] == dataset].reset_index(drop=True)
    selected = subset.iloc[shard_index::num_shards].to_dict("records")
    print(
        f"[dataset={dataset} shard {shard_index}/{num_shards}] running {len(selected)} tasks on device {device}",
        flush=True,
    )
    for task in selected:
        try:
            info = run_task(proto, task, device, output)
            print(json.dumps({"dataset": dataset, "shard": shard_index, **info}), flush=True)
        except Exception as exc:
            print(
                f"[dataset={dataset} shard {shard_index}] FAILURE on {task['job_id']}: {exc}",
                flush=True,
            )
            raise


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------


def preflight(proto: dict, output: Path, device: str) -> dict:
    reports = {}
    loss_rule = proto["preflight"].get("training_loss_decrease_rule") or {}
    ratio_cap = float(loss_rule.get("ratio_last_over_first_must_be_below", 0.9))
    early_n = int(loss_rule.get("early_window_first_n_steps", 100))
    late_n = int(loss_rule.get("late_window_last_n_steps", 100))
    for cell in proto["preflight"]["cells"]:
        dataset_name = str(cell["dataset"])
        V_in = int(cell["V_in"])
        V_out = int(cell["V_out"])
        seed = int(cell["seed"])
        B_in = p18.V_to_B(V_in)
        B_out = p18.V_to_B(V_out)
        V_total = p18.total_vocab_size(B_in, B_out)
        job_id = f"p18arch_preflight__{dataset_name}__Vin{V_in}__Vout{V_out}__seed{seed}"
        task = {
            "job_id": job_id,
            "dataset": dataset_name,
            "V_in": V_in,
            "V_out": V_out,
            "B_in": B_in,
            "B_out": B_out,
            "V_total": V_total,
            "seed": seed,
        }
        preflight_dir = output / "preflight" / dataset_name
        preflight_dir.mkdir(parents=True, exist_ok=True)
        (preflight_dir / "task.json").write_text(
            json.dumps(task, indent=2) + "\n", encoding="utf-8"
        )
        info = run_task(proto, task, device, preflight_dir)
        job_dir = preflight_dir / "jobs" / job_id
        metadata = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
        metrics = pd.read_csv(job_dir / "metrics.csv")
        lo = float(proto["preflight"]["gates"]["normalized_crps_in_expected_range_low"])
        hi = float(proto["preflight"]["gates"]["normalized_crps_in_expected_range_high"])
        crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
        in_range = bool(np.all((crps >= lo) & (crps <= hi)))
        losses = pd.read_csv(job_dir / "training_loss.csv")["loss"].to_numpy(dtype=float)
        early_mean = float(np.mean(losses[:early_n])) if len(losses) >= early_n else float("nan")
        late_mean = float(np.mean(losses[-late_n:])) if len(losses) >= late_n else float("nan")
        loss_ratio = float(late_mean / early_mean) if early_mean > 0 else float("nan")
        loss_decreased = bool(np.isfinite(loss_ratio) and loss_ratio < ratio_cap)
        report = {
            "task": task,
            "training_gates": metadata["training_gates"],
            "train_wallclock_seconds": metadata["train_wallclock_seconds"],
            "eval_wallclock_seconds": metadata["eval_wallclock_seconds"],
            "t_job_seconds": float(
                metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"]
            ),
            "n_channels": int(metadata["n_channels"]),
            "n_training_windows": int(metadata["n_training_windows"]),
            "V_total_expected": V_total,
            "n_params": int(metadata["training_gates"]["params"]),
            "metrics_row_count": int(len(metrics)),
            "metrics_row_count_matches_channels": bool(
                len(metrics) == metadata["n_channels"]
            ),
            "normalized_CRPS_min": float(crps.min()),
            "normalized_CRPS_max": float(crps.max()),
            "normalized_CRPS_median": float(np.median(crps)),
            "normalized_CRPS_all_finite_positive": bool(
                np.all(np.isfinite(crps)) and np.all(crps > 0)
            ),
            "normalized_CRPS_all_within_expected_range": in_range,
            "expected_range": [lo, hi],
            "loss_early_window_mean": early_mean,
            "loss_late_window_mean": late_mean,
            "loss_late_over_early_ratio": loss_ratio,
            "loss_decreased": loss_decreased,
            "loss_decrease_threshold_below": ratio_cap,
            "metrics_columns": list(metrics.columns),
            "eta_seconds_45_tasks": float(
                45.0 * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"])
            ),
            "eta_hours_45_tasks": float(
                45.0
                * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"])
                / 3600.0
            ),
            "device": device,
            "created_at_utc": e8.utc_now(),
            "source_git_hash": e8.git_hash(),
            "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        }
        (preflight_dir / "preflight_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        reports[dataset_name] = report
        print(
            json.dumps(
                {
                    "dataset": dataset_name,
                    **{
                        k: report[k]
                        for k in [
                            "training_gates",
                            "n_params",
                            "train_wallclock_seconds",
                            "eval_wallclock_seconds",
                            "metrics_row_count",
                            "metrics_row_count_matches_channels",
                            "normalized_CRPS_median",
                            "normalized_CRPS_all_finite_positive",
                            "normalized_CRPS_all_within_expected_range",
                            "loss_early_window_mean",
                            "loss_late_window_mean",
                            "loss_late_over_early_ratio",
                            "loss_decreased",
                            "eta_hours_45_tasks",
                        ]
                    },
                },
                indent=2,
            )
        )
    # Cross-dataset invariant: preflight medians differ.
    if len(reports) >= 2:
        medians = [reports[k]["normalized_CRPS_median"] for k in reports]
        if len(set(medians)) < 2:
            raise RuntimeError(
                f"EXECUTION_FAILURE: preflight medians identical across datasets: {medians}"
            )
    return reports


# ---------------------------------------------------------------------------
# adjudication (descriptive: per-dataset 3x3 surfaces + relative deltas)
# ---------------------------------------------------------------------------


def adjudicate(proto: dict, output: Path) -> dict:
    tasks = pd.read_csv(output / "p18arch_tasks.csv")
    frames = []
    missing = []
    for task in tasks.itertuples(index=False):
        metrics_path = output / "jobs" / str(task.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(task.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            missing.append(str(task.job_id))
            continue
        frame = pd.read_csv(metrics_path)
        frame["dataset"] = task.dataset
        frames.append(frame)
    if missing:
        (output / "missing_jobs.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    if not frames:
        raise RuntimeError("no completed jobs found; nothing to adjudicate")
    metrics = pd.concat(frames, ignore_index=True)
    # Semantic invariant: within one (dataset, cell, channel), different seeds
    # must produce non-identical CRPS.
    for (ds, V_in, V_out, channel), group in metrics.groupby(
        ["dataset", "V_in", "V_out", "channel"]
    ):
        if group["seed"].nunique() > 1 and group["normalized_CRPS"].nunique() < 2:
            raise RuntimeError(
                f"identical CRPS across seeds for {ds}/Vin{V_in}/Vout{V_out}/{channel}"
            )
    seed_mean = (
        metrics.groupby(["dataset", "V_in", "V_out", "channel"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    boot = proto["summarization"]["bootstrap"]
    per_cell_rows = []
    per_cell_bootstraps: dict[tuple[str, int, int], np.ndarray] = {}
    for (ds, V_in, V_out), group in seed_mean.groupby(["dataset", "V_in", "V_out"]):
        values = group["mean_normalized_CRPS_over_seeds"].to_numpy(dtype=float)
        lower, upper, boot_samples = p18._cluster_bootstrap(
            values, int(boot["replicates"]), int(boot["seed"]), float(boot["confidence"])
        )
        per_cell_rows.append(
            {
                "dataset": str(ds),
                "V_in": int(V_in),
                "V_out": int(V_out),
                "n_channels": int(len(values)),
                "median_across_channels": float(np.median(values)),
                "mean_across_channels": float(np.mean(values)),
                "ci95_low": lower,
                "ci95_high": upper,
            }
        )
        per_cell_bootstraps[(str(ds), int(V_in), int(V_out))] = boot_samples
    per_cell = (
        pd.DataFrame(per_cell_rows)
        .sort_values(["dataset", "V_in", "V_out"])
        .reset_index(drop=True)
    )
    per_cell.to_csv(output / "p18arch_per_cell_summary.csv", index=False)
    delta_rows = []
    per_dataset_verdicts = {}
    for ds, sub in per_cell.groupby("dataset"):
        baseline_key = (ds, 4096, 4096)
        if baseline_key not in per_cell_bootstraps:
            raise RuntimeError(f"baseline cell (V_in=4096, V_out=4096) missing for {ds}")
        baseline_median = sub.set_index(["V_in", "V_out"]).loc[
            (4096, 4096), "median_across_channels"
        ]
        argmin_row = sub.sort_values(["median_across_channels", "V_in", "V_out"]).iloc[0]
        argmin_key = (ds, int(argmin_row["V_in"]), int(argmin_row["V_out"]))
        argmin_median = float(argmin_row["median_across_channels"])
        base_boot = per_cell_bootstraps[baseline_key]
        argmin_boot = per_cell_bootstraps[argmin_key]
        for (V_in, V_out), grp in sub.groupby(["V_in", "V_out"]):
            median_cell = float(grp["median_across_channels"].iloc[0])
            boot_samples = per_cell_bootstraps[(ds, int(V_in), int(V_out))]
            rel_vs_baseline = (
                float((median_cell - baseline_median) / baseline_median)
                if baseline_median != 0.0
                else float("nan")
            )
            rel_vs_argmin = (
                float((median_cell - argmin_median) / argmin_median)
                if argmin_median != 0.0
                else float("nan")
            )
            rel_boot_baseline = (boot_samples - base_boot) / np.where(
                base_boot != 0.0, base_boot, np.nan
            )
            rel_boot_argmin = (boot_samples - argmin_boot) / np.where(
                argmin_boot != 0.0, argmin_boot, np.nan
            )
            alpha = 1.0 - float(boot["confidence"])
            lo_b, hi_b = np.nanquantile(rel_boot_baseline, [alpha / 2.0, 1.0 - alpha / 2.0])
            lo_a, hi_a = np.nanquantile(rel_boot_argmin, [alpha / 2.0, 1.0 - alpha / 2.0])
            delta_rows.append(
                {
                    "dataset": ds,
                    "V_in": int(V_in),
                    "V_out": int(V_out),
                    "median_across_channels": median_cell,
                    "rel_delta_vs_baseline_4096_4096": rel_vs_baseline,
                    "rel_delta_vs_baseline_ci95_low": float(lo_b),
                    "rel_delta_vs_baseline_ci95_high": float(hi_b),
                    "rel_delta_vs_argmin_cell": rel_vs_argmin,
                    "rel_delta_vs_argmin_ci95_low": float(lo_a),
                    "rel_delta_vs_argmin_ci95_high": float(hi_a),
                }
            )
        per_dataset_verdicts[ds] = {
            "baseline_cell": {"V_in": 4096, "V_out": 4096, "median": float(baseline_median)},
            "argmin_cell": {
                "V_in": int(argmin_row["V_in"]),
                "V_out": int(argmin_row["V_out"]),
                "median": argmin_median,
            },
            "n_cells_present": int(sub.shape[0]),
        }
    delta = (
        pd.DataFrame(delta_rows)
        .sort_values(["dataset", "V_in", "V_out"])
        .reset_index(drop=True)
    )
    delta.to_csv(output / "p18arch_relative_deltas.csv", index=False)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "status": "DESCRIPTIVE_NO_PASS_FAIL",
        "n_cells_expected_per_dataset": 9,
        "n_datasets": len(per_dataset_verdicts),
        "per_dataset": per_dataset_verdicts,
        "missing_jobs_count": int(len(missing)),
        "cluster_bootstrap_configuration": {
            "unit": boot["unit"],
            "replicates": int(boot["replicates"]),
            "seed": int(boot["seed"]),
            "confidence": float(boot["confidence"]),
        },
        "frozen_verdicts_untouched": proto["adjacency_to_frozen_verdicts"][
            "frozen_verdicts_untouched"
        ],
        "comparison_to_P12": proto["adjacency_to_frozen_verdicts"]["comparison_to_P12"],
        "comparison_to_P15": proto["adjacency_to_frozen_verdicts"]["comparison_to_P15"],
        "comparison_to_P18_family": proto["adjacency_to_frozen_verdicts"][
            "comparison_to_P18_family"
        ],
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p18arch_verdict.json").write_text(
        json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(verdict, indent=2))
    return verdict


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate",
            "preregister",
            "list-tasks",
            "list-queue",
            "preflight",
            "run-shard",
            "run-job",
            "adjudicate",
            "resolve-channels",
            "count-params",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--job-id")
    parser.add_argument("--V-in", type=int)
    parser.add_argument("--V-out", type=int)
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(
            json.dumps(
                {"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())},
                indent=2,
            )
        )
        return
    if args.command == "preregister":
        preregister(proto, output)
        return
    if args.command == "list-tasks":
        print(all_tasks(proto).to_csv(index=False), end="")
        return
    if args.command == "list-queue":
        print(queue_ordered_tasks(all_tasks(proto)).to_csv(index=False), end="")
        return
    if args.command == "resolve-channels":
        if not args.dataset:
            parser.error("resolve-channels requires --dataset")
        cols = resolve_channels(proto, args.dataset)
        print(
            json.dumps(
                {"dataset": args.dataset, "n_channels": len(cols), "channels": cols}, indent=2
            )
        )
        return
    if args.command == "count-params":
        if args.V_in is None or args.V_out is None:
            parser.error("count-params requires --V-in and --V-out")
        B_in = p18.V_to_B(int(args.V_in))
        B_out = p18.V_to_B(int(args.V_out))
        hf_model, _, _ = configure_decoder_pipeline(
            proto["architecture"], B_in=B_in, B_out=B_out, seed=0, device="cpu"
        )
        n = int(sum(p.numel() for p in hf_model.parameters()))
        print(
            json.dumps(
                {
                    "V_in": int(args.V_in),
                    "V_out": int(args.V_out),
                    "V_total": int(p18.total_vocab_size(B_in, B_out)),
                    "params": n,
                },
                indent=2,
            )
        )
        return
    if args.command == "preflight":
        preflight(proto, output, args.device)
    elif args.command == "run-shard":
        if not args.dataset:
            parser.error("run-shard requires --dataset")
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_shard(proto, output, args.dataset, args.shard_index, args.num_shards, args.device)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        queue = pd.read_csv(output / "p18arch_queue.csv")
        row = queue[queue["job_id"] == args.job_id]
        if len(row) != 1:
            raise RuntimeError(f"unknown or ambiguous job_id: {args.job_id}")
        record = row.iloc[0].to_dict()
        info = run_task(proto, record, args.device, output)
        print(json.dumps(info, indent=2))
    elif args.command == "adjudicate":
        adjudicate(proto, output)


if __name__ == "__main__":
    main()
