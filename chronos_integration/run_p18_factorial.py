#!/usr/bin/env python3
"""Dual-vocabulary factorial on ETTh1 (Table 1; experiment p18): V_in x V_out.

Signal P18 (protocol p18_factorial.yaml, status
preregistered_frozen_before_any_result): a 3x3 grid over independent input and
output vocabularies. Descriptive experiment -- no pass/fail line; the
result is the surface itself.

Dual-vocab layout (see protocol):
  token id 0            = pad
  token id 1            = eos
  token ids [2, 2+B_in)              = input segment (B_in bins)
  token ids [2+B_in, 2+B_in+B_out)   = output segment (B_out bins)
  V_total = 2 + B_in + B_out

Bin math for each segment mirrors chronos.MeanScaleUniformBins:
  centers    = torch.linspace(-R, +R, B)
  boundaries = [-1e20, midpoints_between_centers, +1e20]   (length B+1)
  bucketize(x, boundaries, right=True) returns integers in {1..B}

This runner reuses run_e8_chronos for split_indices, selected_train_endpoints,
evaluation_endpoints, sample_crps, and metadata helpers, but replaces the
single-vocab tokenizer, training loop, and evaluation loop with dual-vocab
equivalents. It does NOT modify the frozen e8 module.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen module: imported, never modified

PROTOCOL_PATH = HERE / "p18_factorial.yaml"
FAMILY = "scratch"
N_SPECIAL_TOKENS = 2
PAD_ID = 0
EOS_ID = 1
R_OUT_SCALED = 15.0  # matches e8_preregistered.yaml theory_selection.R_out_scaled


# ---------------------------------------------------------------------------
# protocol loading + validation
# ---------------------------------------------------------------------------


def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_result":
        raise RuntimeError("P18 protocol is not frozen before results")
    base = proto["base"]
    if e8.sha256(HERE / base["config_file"]) != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run P18")
    if e8.sha256(HERE / base["runner_file"]) != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run P18")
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
        raise RuntimeError("train_fraction drifted from 1.0 (P18 uses full pool)")
    if float(data["value_range_scaled_R_out"]) != R_OUT_SCALED:
        raise RuntimeError("value_range_scaled_R_out drifted from 15.0")
    if int(data["context_length"]) != 128:
        raise RuntimeError("context_length drifted from 128")
    if data["datasets"][0]["name"] != "ETTh1":
        raise RuntimeError("only ETTh1 is supported in P18")
    boot = proto["summarization"]["bootstrap"]
    if int(boot["replicates"]) != 10000 or int(boot["seed"]) != 918281:
        raise RuntimeError("bootstrap parameters drifted from 10000 / 918281")
    if float(boot["confidence"]) != 0.95:
        raise RuntimeError("bootstrap confidence drifted from 0.95")
    gpu_pool = list(map(int, proto["execution"]["gpu_pool"]))
    if gpu_pool != [2]:
        raise RuntimeError("GPU pool drifted from frozen [2]")


# ---------------------------------------------------------------------------
# base-config synthesis (feed frozen e8 helpers)
# ---------------------------------------------------------------------------


def build_e8_compatible_base_cfg(proto: dict) -> dict:
    """Return an e8-shaped cfg dict pointing at the P18 ETTh1 config.

    This is only used to feed e8.split_indices, e8.selected_train_endpoints,
    e8.evaluation_endpoints, and e8.load_domains. Nothing here changes the
    frozen e8 file; the object is built in memory each call.
    """
    frozen = e8.read_yaml(HERE / proto["base"]["config_file"])
    cfg = copy.deepcopy(frozen)
    cfg["data"] = copy.deepcopy(frozen["data"])
    cfg["data"]["authoritative_root"] = proto["data"]["authoritative_root"]
    cfg["data"]["datasets"] = list(proto["data"]["datasets"])
    cfg["data"]["split"] = {
        "train": float(proto["data"]["split"]["train"]),
        "dev": float(proto["data"]["split"]["dev"]),
        "test": float(proto["data"]["split"]["test"]),
        "chronology_preserved": True,
    }
    cfg["data"]["train_fraction"] = float(proto["data"]["train_fraction"])
    cfg["data"]["context_length"] = int(proto["data"]["context_length"])
    # evaluation section: e8.evaluate_pipeline reads stage3_test_windows_per_domain
    # but we don't call e8.evaluate_pipeline. We still expose the value so any
    # future reuse of e8.evaluation_endpoints via cfg is consistent.
    cfg["evaluation"] = copy.deepcopy(frozen["evaluation"])
    cfg["evaluation"]["stage3_test_windows_per_domain"] = int(
        proto["evaluation"]["eval_windows_per_channel"]
    )
    return cfg


# ---------------------------------------------------------------------------
# dual-vocab bin math
# ---------------------------------------------------------------------------


def bin_centers(B: int, R: float = R_OUT_SCALED):
    """B evenly spaced centers spanning [-R, R]. Mirrors MeanScaleUniformBins."""
    import torch

    return torch.linspace(-R, R, int(B))


def bin_boundaries(B: int, R: float = R_OUT_SCALED):
    """B+1 boundaries: [-1e20, midpoints, +1e20]. Mirrors MeanScaleUniformBins."""
    import torch

    centers = bin_centers(B, R)
    mid = (centers[1:] + centers[:-1]) / 2.0
    left = torch.tensor([-1e20], device=centers.device)
    right = torch.tensor([1e20], device=centers.device)
    return torch.concat([left, mid, right])


def bucketize_offset_bounds(x, boundaries):
    """torch.bucketize(x, boundaries, right=True) returns ints in {1..B}.

    Note: boundaries has length B+1; extreme sentinel entries (+/-1e20) mean
    finite inputs always fall into an interior bin. The return value 1..B is
    then offset by the segment start externally.
    """
    import torch

    return torch.bucketize(x, boundaries, right=True)


def input_segment_range(B_in: int) -> tuple[int, int]:
    """Half-open ID range [start, end) for the input segment."""
    start = N_SPECIAL_TOKENS  # 2
    end = start + int(B_in)
    return start, end


def output_segment_range(B_in: int, B_out: int) -> tuple[int, int]:
    """Half-open ID range [start, end) for the output segment."""
    start = N_SPECIAL_TOKENS + int(B_in)
    end = start + int(B_out)
    return start, end


def total_vocab_size(B_in: int, B_out: int) -> int:
    return N_SPECIAL_TOKENS + int(B_in) + int(B_out)


def V_to_B(V: int) -> int:
    """Chronos convention: B = V - n_special_tokens - 1."""
    return int(V) - N_SPECIAL_TOKENS - 1


# ---------------------------------------------------------------------------
# dual-vocab tokenizer
# ---------------------------------------------------------------------------


class DualVocabTokenizer:
    """Mean-scale uniform binning with disjoint input and output segments.

    The math for each segment mirrors chronos.MeanScaleUniformBins exactly:
      centers    = linspace(-R, +R, B_seg)
      boundaries = [-1e20, midpoints, +1e20]
      bucket_idx = torch.bucketize(scaled_x, boundaries, right=True)  # {1..B_seg}
      token_id   = seg_start + bucket_idx - 1                          # in [seg_start, seg_start + B_seg)

    Scale is estimated on the context (mean of abs values); the same scale is
    reused for label tokenization to keep the training pair on a common
    numeric footing.
    """

    def __init__(self, B_in: int, B_out: int, R: float = R_OUT_SCALED):
        import torch

        self.B_in = int(B_in)
        self.B_out = int(B_out)
        self.R = float(R)
        self.in_start, self.in_end = input_segment_range(self.B_in)
        self.out_start, self.out_end = output_segment_range(self.B_in, self.B_out)
        self.centers_in = bin_centers(self.B_in, self.R)
        self.centers_out = bin_centers(self.B_out, self.R)
        self.boundaries_in = bin_boundaries(self.B_in, self.R)
        self.boundaries_out = bin_boundaries(self.B_out, self.R)

    # ------------------------------------------------------------------
    def _scale_of(self, context) -> "torch.Tensor":
        import torch

        attention_mask = ~torch.isnan(context)
        scale = torch.nansum(torch.abs(context) * attention_mask, dim=-1) / torch.nansum(
            attention_mask, dim=-1
        )
        scale[~(scale > 0)] = 1.0
        return scale

    def context_input_transform(self, context):
        """Return (input_ids, attention_mask, scale) for a batch of contexts.

        context: (B, L) float tensor.
        input_ids: (B, L) long tensor in the input segment; pad positions get PAD_ID.
        """
        import torch

        context = context.to(dtype=torch.float32)
        attention_mask = ~torch.isnan(context)
        scale = self._scale_of(context)
        scaled = context / scale.unsqueeze(-1)
        bucket = bucketize_offset_bounds(scaled, self.boundaries_in.to(scaled.device))
        token_ids = bucket - 1 + self.in_start
        token_ids = token_ids.clamp_(self.in_start, self.in_end - 1)
        token_ids[~attention_mask] = PAD_ID
        return token_ids, attention_mask, scale

    def label_input_transform(self, label, scale):
        """Map float labels -> output-segment IDs using the caller's scale.

        label: (B, H) float; H must be 1 in this experiment.
        Returns (label_ids, label_mask), both shape (B, H).
        """
        import torch

        label = label.to(dtype=torch.float32)
        attention_mask = ~torch.isnan(label)
        scaled = label / scale.unsqueeze(-1)
        bucket = bucketize_offset_bounds(scaled, self.boundaries_out.to(scaled.device))
        label_ids = bucket - 1 + self.out_start
        label_ids = label_ids.clamp_(self.out_start, self.out_end - 1)
        label_ids[~attention_mask] = PAD_ID
        return label_ids, attention_mask

    def output_transform(self, sample_ids, scale):
        """Map sampled output-segment IDs back to real values.

        sample_ids: (B, S, H) long tensor of sampled token ids.
        scale: (B,) float tensor.
        Returns (B, S, H) float tensor.
        """
        import torch

        idx = torch.clamp(sample_ids - self.out_start, min=0, max=self.B_out - 1)
        centers = self.centers_out.to(sample_ids.device)
        values = centers[idx]
        return values * scale.unsqueeze(-1).unsqueeze(-1)


# ---------------------------------------------------------------------------
# dual-vocab pipeline construction (scratch T5 head with V_total rows)
# ---------------------------------------------------------------------------


def configure_dual_pipeline(cfg: dict, B_in: int, B_out: int, seed: int, device: str):
    """Build a scratch T5 pipeline with vocab_size = 2 + B_in + B_out.

    Reuses the same T5-tiny architecture that Chronos-t5-tiny is derived from,
    but rebuilds the model from scratch (random init) so no pretrained value
    embeddings leak between segments. Returns (hf_model, tokenizer, config).
    """
    import torch
    from chronos import ChronosPipeline, ChronosConfig

    torch.manual_seed(int(seed))
    checkpoint = str(cfg["checkpoint"]["name"])
    local_only = bool(cfg["checkpoint"]["local_files_only"])
    # We only need the T5 config from the checkpoint. Loading the pipeline
    # gives us the transformer class + config in one hop; we do NOT keep the
    # pretrained weights (scratch family).
    pipeline = ChronosPipeline.from_pretrained(checkpoint, device_map="cpu", local_files_only=local_only)
    wrapper = pipeline.model
    hf_model = wrapper.model
    hf_config = type(hf_model.config).from_dict(hf_model.config.to_dict())
    V_total = total_vocab_size(B_in, B_out)
    hf_config.vocab_size = V_total
    hf_model = type(hf_model)(hf_config)
    hf_model = hf_model.to(device)

    tokenizer = DualVocabTokenizer(B_in=int(B_in), B_out=int(B_out), R=R_OUT_SCALED)

    # A minimal ChronosConfig for bookkeeping only; used for context length,
    # generation defaults, and pad/eos ids. Not used for value binning.
    chronos_config = ChronosConfig(
        tokenizer_class="MeanScaleUniformBins",  # placeholder; unused
        tokenizer_kwargs={"low_limit": -R_OUT_SCALED, "high_limit": R_OUT_SCALED},
        context_length=int(cfg["data"]["context_length"]),
        prediction_length=1,
        n_tokens=int(V_total),
        n_special_tokens=int(N_SPECIAL_TOKENS),
        pad_token_id=int(PAD_ID),
        eos_token_id=int(EOS_ID),
        use_eos_token=True,
        model_type="seq2seq",
        num_samples=int(cfg["evaluation"]["forecast_samples"]),
        temperature=1.0,
        top_k=50,
        top_p=1.0,
    )
    return hf_model, tokenizer, chronos_config


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------


def _left_pad_and_stack_1D(tensors):
    import torch

    max_len = max(int(t.shape[-1]) for t in tensors)
    padded = []
    for t in tensors:
        if t.dim() != 1:
            t = t.reshape(-1)
        pad = torch.full((max_len - int(t.shape[-1]),), float("nan"), dtype=t.dtype)
        padded.append(torch.cat([pad, t], dim=-1))
    return torch.stack(padded, dim=0)


def train_dual_vocab(
    hf_model,
    tokenizer: DualVocabTokenizer,
    chronos_config,
    contexts: np.ndarray,
    targets: np.ndarray,
    proto: dict,
    seed: int,
    device: str,
) -> list[float]:
    import torch

    steps = int(proto["training"]["steps"])
    batch_size = int(proto["training"]["batch_size"])
    lr = float(proto["training"]["learning_rate"])
    wd = float(proto["training"]["weight_decay"])
    clip = float(proto["training"]["gradient_clip_norm"])
    optimizer = torch.optim.AdamW(hf_model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(int(seed))
    losses = []
    hf_model.train()
    use_eos = bool(chronos_config.use_eos_token)
    for _ in range(steps):
        indices = rng.integers(0, len(contexts), size=batch_size)
        context_t = torch.as_tensor(contexts[indices])
        target_t = torch.as_tensor(targets[indices])
        input_ids, attention_mask, scale = tokenizer.context_input_transform(context_t)
        if use_eos:
            eos_col = torch.full(
                (input_ids.shape[0], 1), fill_value=int(EOS_ID), dtype=input_ids.dtype
            )
            eos_mask = torch.full((input_ids.shape[0], 1), True, dtype=attention_mask.dtype)
            input_ids = torch.cat([input_ids, eos_col], dim=1)
            attention_mask = torch.cat([attention_mask, eos_mask], dim=1)
        label_ids, label_mask = tokenizer.label_input_transform(target_t, scale)
        if use_eos:
            eos_col = torch.full(
                (label_ids.shape[0], 1), fill_value=int(EOS_ID), dtype=label_ids.dtype
            )
            eos_mask = torch.full((label_ids.shape[0], 1), True, dtype=label_mask.dtype)
            label_ids = torch.cat([label_ids, eos_col], dim=1)
            label_mask = torch.cat([label_mask, eos_mask], dim=1)
        labels = label_ids.to(device)
        labels = labels.masked_fill(~label_mask.to(device), -100)
        output = hf_model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels,
        )
        optimizer.zero_grad()
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(hf_model.parameters(), clip)
        optimizer.step()
        losses.append(float(output.loss.detach().cpu()))
    return losses


# ---------------------------------------------------------------------------
# generation: sample from the OUTPUT segment only
# ---------------------------------------------------------------------------


def _output_only_logits_processor(out_start: int, out_end: int, eos_id: int):
    """Return a HF LogitsProcessor that masks all logits outside the output
    segment (except EOS, which is allowed so seq2seq generation can end).
    """
    from transformers import LogitsProcessor
    import torch

    class OutputSegmentOnly(LogitsProcessor):
        def __init__(self, out_start: int, out_end: int, eos_id: int):
            self.out_start = int(out_start)
            self.out_end = int(out_end)
            self.eos_id = int(eos_id)

        def __call__(self, input_ids, scores):
            mask = torch.full_like(scores, float("-inf"))
            mask[:, self.out_start:self.out_end] = 0.0
            mask[:, self.eos_id] = 0.0
            return scores + mask

    return OutputSegmentOnly(out_start, out_end, eos_id)


def sample_from_dual_vocab(
    hf_model,
    tokenizer: DualVocabTokenizer,
    chronos_config,
    context_tensor,
    num_samples: int,
    device: str,
) -> "torch.Tensor":
    """Sample num_samples one-step forecasts. Returns (B, num_samples, 1)."""
    import torch
    from transformers import GenerationConfig, LogitsProcessorList

    input_ids, attention_mask, scale = tokenizer.context_input_transform(context_tensor)
    if bool(chronos_config.use_eos_token):
        eos_col = torch.full((input_ids.shape[0], 1), fill_value=int(EOS_ID), dtype=input_ids.dtype)
        eos_mask = torch.full((input_ids.shape[0], 1), True, dtype=attention_mask.dtype)
        input_ids = torch.cat([input_ids, eos_col], dim=1)
        attention_mask = torch.cat([attention_mask, eos_mask], dim=1)
    processors = LogitsProcessorList(
        [_output_only_logits_processor(tokenizer.out_start, tokenizer.out_end, EOS_ID)]
    )
    hf_model.eval()
    with torch.no_grad():
        preds = hf_model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            generation_config=GenerationConfig(
                min_new_tokens=1,
                max_new_tokens=1,
                do_sample=True,
                num_return_sequences=int(num_samples),
                eos_token_id=int(EOS_ID),
                pad_token_id=int(PAD_ID),
                temperature=1.0,
                top_k=50,
                top_p=1.0,
            ),
            logits_processor=processors,
        )
    if chronos_config.model_type == "seq2seq":
        preds = preds[..., 1:]  # remove decoder start token
    else:
        preds = preds[..., -1:]
    # Reshape into (B, num_samples, H) with H=1.
    reshaped = preds.reshape(input_ids.size(0), int(num_samples), -1)
    values = tokenizer.output_transform(reshaped.to(scale.device), scale)
    return values.detach().cpu()


# ---------------------------------------------------------------------------
# window and evaluation helpers
# ---------------------------------------------------------------------------


def make_all_training_windows(proto: dict, base_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full train pool over the seven ETTh1 channels using the frozen e8 helpers."""
    domains = e8.load_domains(base_cfg)
    contexts, targets, channel_ids = [], [], []
    context_length = int(base_cfg["data"]["context_length"])
    for domain, values in domains.items():
        endpoints = e8.selected_train_endpoints(values, base_cfg)
        for endpoint in endpoints:
            contexts.append(values[endpoint - context_length:endpoint])
            targets.append(values[endpoint:endpoint + 1])
            channel_ids.append(domain)
    return (
        np.asarray(contexts, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(channel_ids),
    )


def evaluate_dual_vocab(
    hf_model,
    tokenizer: DualVocabTokenizer,
    chronos_config,
    proto: dict,
    base_cfg: dict,
    device: str,
) -> pd.DataFrame:
    """Per-channel normalized CRPS on the test split with the frozen limit."""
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
            context_tensor = _left_pad_and_stack_1D(context_tensors)
            samples = sample_from_dual_vocab(
                hf_model, tokenizer, chronos_config, context_tensor, forecast_samples, device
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
# job manifest
# ---------------------------------------------------------------------------


def all_tasks(proto: dict) -> pd.DataFrame:
    rows = []
    design = proto["design"]
    for V_in in map(int, design["V_in_grid"]):
        for V_out in map(int, design["V_out_grid"]):
            for seed in map(int, design["seeds"]):
                B_in = V_to_B(V_in)
                B_out = V_to_B(V_out)
                V_total = total_vocab_size(B_in, B_out)
                job_id = f"p18__ETTh1__Vin{V_in}__Vout{V_out}__seed{seed}"
                rows.append(
                    {
                        "job_id": job_id,
                        "dataset": "ETTh1",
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
        raise RuntimeError("duplicate job ids in P18 manifest")
    return frame


def queue_ordered_tasks(tasks: pd.DataFrame) -> pd.DataFrame:
    """FROZEN order: (V_in asc, V_out asc, seed asc)."""
    return tasks.sort_values(["V_in", "V_out", "seed"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# preregister + per-task runner
# ---------------------------------------------------------------------------


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("jobs/*/metrics.csv")):
        raise RuntimeError("cannot preregister after P18 results exist")
    tasks = all_tasks(proto)
    queue = queue_ordered_tasks(tasks)
    tasks.to_csv(output / "p18_tasks.csv", index=False)
    queue.to_csv(output / "p18_queue.csv", index=False)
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
        "expected_tasks_total": int(len(tasks)),
        "gpu_pool": list(map(int, proto["execution"]["gpu_pool"])),
        "num_shards": int(proto["execution"]["num_shards"]),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p18_manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "expected_tasks": len(tasks)}, indent=2))


def run_task(proto: dict, base_cfg: dict, task: dict, device: str, output: Path) -> dict:
    """Train + evaluate one cell of the 3x3 grid; idempotent on DONE."""
    import torch

    job_dir = output / "jobs" / task["job_id"]
    if (job_dir / "DONE").exists():
        return {"job_id": task["job_id"], "status": "already_complete"}
    job_dir.mkdir(parents=True, exist_ok=True)
    V_in = int(task["V_in"])
    V_out = int(task["V_out"])
    seed = int(task["seed"])
    B_in = V_to_B(V_in)
    B_out = V_to_B(V_out)
    contexts, targets, channel_ids = make_all_training_windows(proto, base_cfg)
    torch.manual_seed(seed)
    hf_model, tokenizer, chronos_config = configure_dual_pipeline(
        base_cfg, B_in=B_in, B_out=B_out, seed=seed, device=device
    )
    embedding = hf_model.get_input_embeddings().weight
    V_total = total_vocab_size(B_in, B_out)
    if int(embedding.shape[0]) != V_total:
        raise RuntimeError(
            f"EXECUTION_FAILURE: embedding rows {embedding.shape[0]} != V_total {V_total}"
        )
    train_start = time.monotonic()
    losses = train_dual_vocab(
        hf_model, tokenizer, chronos_config, contexts, targets, proto, seed=seed, device=device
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
    }
    if not training_gates["losses_all_finite"] or not training_gates["steps_match_1200"]:
        raise RuntimeError(f"EXECUTION_FAILURE: training gate failed for {task['job_id']}: {training_gates}")
    eval_seed = 700000 + seed
    torch.manual_seed(eval_seed)
    eval_start = time.monotonic()
    metrics = evaluate_dual_vocab(hf_model, tokenizer, chronos_config, proto, base_cfg, device)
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
            f"EXECUTION_FAILURE: {task['job_id']} produced {len(metrics)} rows, expected {len(np.unique(channel_ids))}"
        )
    metrics.to_csv(job_dir / "metrics.csv", index=False)
    pd.DataFrame({"step": np.arange(len(losses_arr)), "loss": losses_arr}).to_csv(
        job_dir / "training_loss.csv", index=False
    )
    metadata = {
        "job_id": task["job_id"],
        "dataset": "ETTh1",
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
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    (job_dir / "DONE").write_text("COMPLETE\n", encoding="ascii")
    return {
        "job_id": task["job_id"],
        "train_seconds": round(train_wallclock, 1),
        "eval_seconds": round(eval_wallclock, 1),
        "median_normalized_CRPS": float(metrics["normalized_CRPS"].median()),
    }


# ---------------------------------------------------------------------------
# shard runner (single GPU serial in P18)
# ---------------------------------------------------------------------------


def run_shard(proto: dict, base_cfg: dict, output: Path, shard_index: int, num_shards: int, device: str) -> None:
    queue_path = output / "p18_queue.csv"
    if not queue_path.exists():
        raise RuntimeError("run preregister before any shard")
    queue = pd.read_csv(queue_path)
    selected = queue.iloc[shard_index::num_shards].to_dict("records")
    print(f"[shard {shard_index}/{num_shards}] running {len(selected)} tasks on device {device}", flush=True)
    for task in selected:
        try:
            info = run_task(proto, base_cfg, task, device, output)
            print(json.dumps({"shard": shard_index, **info}), flush=True)
        except Exception as exc:
            print(f"[shard {shard_index}] FAILURE on {task['job_id']}: {exc}", flush=True)
            raise


# ---------------------------------------------------------------------------
# preflight (single-cell probe)
# ---------------------------------------------------------------------------


def preflight(proto: dict, base_cfg: dict, output: Path, device: str) -> dict:
    pf = proto["preflight"]
    V_in = int(pf["V_in"])
    V_out = int(pf["V_out"])
    seed = int(pf["seed"])
    B_in = V_to_B(V_in)
    B_out = V_to_B(V_out)
    V_total = total_vocab_size(B_in, B_out)
    job_id = f"p18_preflight__ETTh1__Vin{V_in}__Vout{V_out}__seed{seed}"
    task = {
        "job_id": job_id,
        "dataset": "ETTh1",
        "V_in": V_in,
        "V_out": V_out,
        "B_in": B_in,
        "B_out": B_out,
        "V_total": V_total,
        "seed": seed,
    }
    preflight_dir = output / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    (preflight_dir / "task.json").write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")
    info = run_task(proto, base_cfg, task, device, preflight_dir)
    job_dir = preflight_dir / "jobs" / job_id
    metadata = json.loads((job_dir / "metadata.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(job_dir / "metrics.csv")
    lo = float(pf["gates"]["normalized_crps_in_expected_range_low"])
    hi = float(pf["gates"]["normalized_crps_in_expected_range_high"])
    crps = metrics["normalized_CRPS"].to_numpy(dtype=float)
    in_range = bool(np.all((crps >= lo) & (crps <= hi)))
    report = {
        "task": task,
        "training_gates": metadata["training_gates"],
        "train_wallclock_seconds": metadata["train_wallclock_seconds"],
        "eval_wallclock_seconds": metadata["eval_wallclock_seconds"],
        "t_job_seconds": float(metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"]),
        "n_channels": int(metadata["n_channels"]),
        "n_training_windows": int(metadata["n_training_windows"]),
        "V_total_expected": V_total,
        "metrics_row_count": int(len(metrics)),
        "metrics_row_count_matches_channels": bool(len(metrics) == metadata["n_channels"]),
        "normalized_CRPS_min": float(crps.min()),
        "normalized_CRPS_max": float(crps.max()),
        "normalized_CRPS_median": float(np.median(crps)),
        "normalized_CRPS_all_finite_positive": bool(np.all(np.isfinite(crps)) and np.all(crps > 0)),
        "normalized_CRPS_all_within_expected_range": in_range,
        "expected_range": [lo, hi],
        "metrics_columns": list(metrics.columns),
        "eta_seconds_45_tasks": float(45.0 * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"])),
        "eta_hours_45_tasks": float(45.0 * (metadata["train_wallclock_seconds"] + metadata["eval_wallclock_seconds"]) / 3600.0),
        "device": device,
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (preflight_dir / "preflight_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in [
        "training_gates", "train_wallclock_seconds", "eval_wallclock_seconds",
        "metrics_row_count", "metrics_row_count_matches_channels",
        "normalized_CRPS_median", "normalized_CRPS_all_finite_positive",
        "normalized_CRPS_all_within_expected_range", "eta_hours_45_tasks",
    ]}, indent=2))
    return report


# ---------------------------------------------------------------------------
# adjudication (descriptive: no pass/fail)
# ---------------------------------------------------------------------------


def _cluster_bootstrap(values: np.ndarray, replicates: int, seed: int, confidence: float) -> tuple[float, float, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(values), size=(int(replicates), len(values)))
    boot = np.median(values[indices], axis=1)
    alpha = 1.0 - float(confidence)
    lower, upper = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper), boot


def adjudicate(proto: dict, output: Path) -> dict:
    tasks = pd.read_csv(output / "p18_tasks.csv")
    frames = []
    missing = []
    for task in tasks.itertuples(index=False):
        metrics_path = output / "jobs" / str(task.job_id) / "metrics.csv"
        done_path = output / "jobs" / str(task.job_id) / "DONE"
        if not metrics_path.exists() or not done_path.exists():
            missing.append(str(task.job_id))
            continue
        frames.append(pd.read_csv(metrics_path))
    if missing:
        (output / "missing_jobs.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    if not frames:
        raise RuntimeError("no completed jobs found; nothing to adjudicate")
    metrics = pd.concat(frames, ignore_index=True)
    # semantic invariant: within one cell, different seeds must produce
    # non-identical CRPS (otherwise the training / eval sampling is broken)
    for (V_in, V_out, channel), group in metrics.groupby(["V_in", "V_out", "channel"]):
        if group["seed"].nunique() > 1 and group["normalized_CRPS"].nunique() < 2:
            raise RuntimeError(
                f"identical CRPS across seeds for Vin{V_in}/Vout{V_out}/{channel}"
            )
    # seed-mean per (cell, channel)
    seed_mean = (
        metrics.groupby(["V_in", "V_out", "channel"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    # per-cell descriptive summary
    boot = proto["summarization"]["bootstrap"]
    per_cell_rows = []
    per_cell_bootstraps = {}
    for (V_in, V_out), group in seed_mean.groupby(["V_in", "V_out"]):
        values = group["mean_normalized_CRPS_over_seeds"].to_numpy(dtype=float)
        lower, upper, boot_samples = _cluster_bootstrap(
            values, int(boot["replicates"]), int(boot["seed"]),
            float(boot["confidence"])
        )
        per_cell_rows.append(
            {
                "V_in": int(V_in),
                "V_out": int(V_out),
                "n_channels": int(len(values)),
                "median_across_channels": float(np.median(values)),
                "mean_across_channels": float(np.mean(values)),
                "ci95_low": lower,
                "ci95_high": upper,
            }
        )
        per_cell_bootstraps[(int(V_in), int(V_out))] = boot_samples
    per_cell = pd.DataFrame(per_cell_rows).sort_values(["V_in", "V_out"]).reset_index(drop=True)
    per_cell.to_csv(output / "p18_per_cell_summary.csv", index=False)
    # relative deltas vs baseline (V_in=4096, V_out=4096) and vs argmin
    baseline_key = (4096, 4096)
    if baseline_key not in per_cell_bootstraps:
        raise RuntimeError("baseline cell (V_in=4096, V_out=4096) missing from adjudication")
    baseline_median = per_cell.set_index(["V_in", "V_out"]).loc[baseline_key, "median_across_channels"]
    argmin_row = per_cell.sort_values(["median_across_channels", "V_in", "V_out"]).iloc[0]
    argmin_key = (int(argmin_row["V_in"]), int(argmin_row["V_out"]))
    argmin_median = float(argmin_row["median_across_channels"])
    delta_rows = []
    for (V_in, V_out), boot_samples in per_cell_bootstraps.items():
        median_cell = per_cell.set_index(["V_in", "V_out"]).loc[(V_in, V_out), "median_across_channels"]
        rel_vs_baseline = float((median_cell - baseline_median) / baseline_median) if baseline_median != 0.0 else float("nan")
        rel_vs_argmin = float((median_cell - argmin_median) / argmin_median) if argmin_median != 0.0 else float("nan")
        # CI for rel_vs_baseline via bootstrap pairing (independent resamples;
        # both cells use the same seed=918281 stream, so paired indices match).
        base_boot = per_cell_bootstraps[baseline_key]
        argmin_boot = per_cell_bootstraps[argmin_key]
        rel_boot_baseline = (boot_samples - base_boot) / np.where(base_boot != 0.0, base_boot, np.nan)
        rel_boot_argmin = (boot_samples - argmin_boot) / np.where(argmin_boot != 0.0, argmin_boot, np.nan)
        alpha = 1.0 - float(boot["confidence"])
        lo_b, hi_b = np.nanquantile(rel_boot_baseline, [alpha / 2.0, 1.0 - alpha / 2.0])
        lo_a, hi_a = np.nanquantile(rel_boot_argmin, [alpha / 2.0, 1.0 - alpha / 2.0])
        delta_rows.append(
            {
                "V_in": int(V_in),
                "V_out": int(V_out),
                "median_across_channels": float(median_cell),
                "rel_delta_vs_baseline_4096_4096": rel_vs_baseline,
                "rel_delta_vs_baseline_ci95_low": float(lo_b),
                "rel_delta_vs_baseline_ci95_high": float(hi_b),
                "rel_delta_vs_argmin_cell": rel_vs_argmin,
                "rel_delta_vs_argmin_ci95_low": float(lo_a),
                "rel_delta_vs_argmin_ci95_high": float(hi_a),
            }
        )
    delta = pd.DataFrame(delta_rows).sort_values(["V_in", "V_out"]).reset_index(drop=True)
    delta.to_csv(output / "p18_relative_deltas.csv", index=False)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "status": "DESCRIPTIVE_NO_PASS_FAIL",
        "n_cells_expected": 9,
        "n_cells_present": int(per_cell.shape[0]),
        "missing_jobs_count": int(len(missing)),
        "baseline_cell": {"V_in": 4096, "V_out": 4096, "median": float(baseline_median)},
        "argmin_cell": {
            "V_in": int(argmin_row["V_in"]),
            "V_out": int(argmin_row["V_out"]),
            "median": float(argmin_row["median_across_channels"]),
        },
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
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p18_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["validate", "preregister", "list-tasks", "list-queue", "preflight", "run-shard", "run-job", "adjudicate"],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--job-id")
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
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
    base_cfg = build_e8_compatible_base_cfg(proto)
    if args.command == "preflight":
        preflight(proto, base_cfg, output, args.device)
    elif args.command == "run-shard":
        if args.shard_index is None or args.num_shards is None:
            parser.error("run-shard requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        run_shard(proto, base_cfg, output, args.shard_index, args.num_shards, args.device)
    elif args.command == "run-job":
        if not args.job_id:
            parser.error("run-job requires --job-id")
        queue = pd.read_csv(output / "p18_queue.csv")
        row = queue[queue["job_id"] == args.job_id]
        if len(row) != 1:
            raise RuntimeError(f"unknown or ambiguous job_id: {args.job_id}")
        record = row.iloc[0].to_dict()
        info = run_task(proto, base_cfg, record, args.device, output)
        print(json.dumps(info, indent=2))
    elif args.command == "adjudicate":
        adjudicate(proto, output)


if __name__ == "__main__":
    main()
