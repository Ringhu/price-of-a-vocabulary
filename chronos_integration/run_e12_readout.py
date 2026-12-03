#!/usr/bin/env python3
"""Preregistered e12: frozen-backbone readout dual-grid experiment.

Two preregistered questions:
(a) fine-output-grid noninferiority under a fixed 5% practice tolerance, and
(b) input/output resolution relative asymmetry on a single preregistered
64<->1024 contrast, both on frozen chronos-t5-tiny decoder features.

Two-phase protocol: phase 1 extracts features and fits heads (engineering
diagnostics only; no CRPS code path executes); phase 2 evaluates exact
discrete CRPS on the full test split after all phase-1 gates pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e8_chronos as e8  # frozen module: imported, never modified

PROTOCOL_PATH = HERE / "e12_readout.yaml"
VALUE_LOW, VALUE_HIGH = -15.0, 15.0
FEATURE_DIM = 256
EXTRACT_BATCH = 256
EVAL_CHUNK = 4096


# ----------------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------------

def load_protocol(path: Path) -> dict:
    return e8.read_yaml(path)


def validate_protocol(proto: dict) -> None:
    if proto["status"] != "preregistered_frozen_before_any_p13_result":
        raise RuntimeError("e12 protocol was not fixed before the runs")
    base = proto["base"]
    if e8.sha256(HERE / base["config_file"]) != base["config_sha256"]:
        raise RuntimeError("frozen E-8 base config drifted; refusing to run e12")
    if e8.sha256(HERE / base["runner_file"]) != base["runner_sha256"]:
        raise RuntimeError("frozen E-8 runner drifted; refusing to run e12")
    design = proto["design"]
    if list(map(int, design["B_out_grid"])) != [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        raise RuntimeError("B_out grid drifted")
    expected_b_in = ["8", "16", "32", "64", "128", "256", "512", "1024", "native"]
    if [str(v) for v in design["B_in_grid"]] != expected_b_in:
        raise RuntimeError("B_in grid drifted")
    if list(map(int, design["n_values_core"])) != [512, 2048, 8192] or int(design["n_judgment"]) != 8192:
        raise RuntimeError("n grid drifted")
    seeds = list(map(int, design["seeds"]))
    if seeds != list(range(7201, 7211)):
        raise RuntimeError("seed set drifted")
    fit = proto["fit"]
    if (
        int(fit["lbfgs_max_iter"]) != 350
        or int(fit["lbfgs_history_size"]) != 50
        or float(fit["lbfgs_tolerance_grad"]) != 1e-9
        or float(fit["lbfgs_tolerance_change"]) != 1e-12
        or float(fit["probability_floor"]) != 1e-12
    ):
        raise RuntimeError("LBFGS hyperparameters drifted from the fixed E-4 setting")
    judgment = proto["judgment"]
    if int(judgment["bootstrap"]["seed"]) != 918276 or int(judgment["bootstrap"]["replicates"]) != 10000:
        raise RuntimeError("bootstrap parameters drifted")
    if float(judgment["p13a"]["margin_delta"]) != 0.05:
        raise RuntimeError("e12-a margin drifted")
    if list(map(int, judgment["p13a"]["pairs_B_out"])) != [512, 1024, 2048, 4096] or int(judgment["p13a"]["reference_B_out"]) != 256:
        raise RuntimeError("e12-a pair set drifted")
    b_cfg = judgment["p13b"]
    if (
        int(b_cfg["base_cell"]["B_in"]) != 1024 or int(b_cfg["base_cell"]["B_out"]) != 1024
        or int(b_cfg["input_contrast_cell"]["B_in"]) != 64 or int(b_cfg["input_contrast_cell"]["B_out"]) != 1024
        or int(b_cfg["output_contrast_cell"]["B_in"]) != 1024 or int(b_cfg["output_contrast_cell"]["B_out"]) != 64
    ):
        raise RuntimeError("e12-b contrast cells drifted")


# ----------------------------------------------------------------------------
# binning / quantization
# ----------------------------------------------------------------------------

def bin_boundaries(B: int) -> np.ndarray:
    return np.linspace(VALUE_LOW, VALUE_HIGH, int(B) + 1)


def bin_centers(B: int) -> np.ndarray:
    boundaries = bin_boundaries(B)
    return (boundaries[:-1] + boundaries[1:]) / 2.0


def bin_index(x: np.ndarray, B: int) -> np.ndarray:
    idx = np.searchsorted(bin_boundaries(B), np.asarray(x, dtype=np.float64), side="right") - 1
    return np.clip(idx, 0, int(B) - 1)


def quantize_dequantize(x: np.ndarray, B: int) -> np.ndarray:
    return bin_centers(B)[bin_index(x, B)]


def clip_fraction(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean((x < VALUE_LOW) | (x > VALUE_HIGH)))


# ----------------------------------------------------------------------------
# exact discrete CRPS (O(B); audited against the O(NB) pairwise reference)
# ----------------------------------------------------------------------------

def crps_pmf_rows(support: np.ndarray, pmf: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Exact CRPS of a discrete distribution per row; support must ascend."""
    support = np.asarray(support, dtype=np.float64)
    pmf = np.asarray(pmf, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    cumulative = np.cumsum(pmf, axis=1)
    point_term = np.sum(pmf * np.abs(support - targets[:, None]), axis=1)
    self_term = np.sum(pmf * support * (2.0 * cumulative - pmf - 1.0), axis=1)
    return point_term - self_term


def crps_pairwise_reference(support: np.ndarray, pmf: np.ndarray, target: float) -> float:
    """O(NB) reference implementation (B3-audited formula) for unit-test auditing."""
    support = np.asarray(support, dtype=np.float64)
    pmf = np.asarray(pmf, dtype=np.float64)
    point = float(np.sum(pmf * np.abs(support - target)))
    pair = float(np.sum(pmf[:, None] * pmf[None, :] * np.abs(support[:, None] - support[None, :])))
    return point - 0.5 * pair


# ----------------------------------------------------------------------------
# windows and features
# ----------------------------------------------------------------------------

def base_config(proto: dict) -> dict:
    return e8.read_yaml(HERE / proto["base"]["config_file"])


def build_windows(base_cfg: dict, split: str) -> dict:
    domains = e8.load_domains(base_cfg)
    context_length = int(base_cfg["data"]["context_length"])
    domain_list, endpoints_list = [], []
    contexts = []
    for domain, values in domains.items():
        train_end, _ = e8.split_indices(len(values), base_cfg)
        if split == "train":
            endpoints = np.arange(context_length, train_end, dtype=np.int64)
        elif split == "test":
            endpoints = e8.evaluation_endpoints(values, base_cfg, "test", "all")
        else:
            raise RuntimeError(f"unknown split {split}")
        for endpoint in endpoints:
            contexts.append(values[endpoint - context_length:endpoint])
        domain_list.extend([domain] * len(endpoints))
        endpoints_list.append(endpoints)
    contexts = np.asarray(contexts, dtype=np.float32)
    domain_arr = np.asarray(domain_list)
    endpoint_arr = np.concatenate(endpoints_list)
    y_raw = np.empty(len(domain_arr), dtype=np.float64)
    offset = 0
    for domain, values in domains.items():
        count = int(np.sum(domain_arr == domain))
        y_raw[offset:offset + count] = values[endpoint_arr[offset:offset + count]]
        offset += count
    scale = np.mean(np.abs(contexts.astype(np.float64)), axis=1)
    scale[~(scale > 0)] = 1.0
    return {
        "domain": domain_arr,
        "endpoint": endpoint_arr,
        "contexts": contexts,
        "scale": scale,
        "y_raw": y_raw,
        "y_scaled": y_raw / scale,
    }


def save_windows(output: Path, split: str, windows: dict) -> None:
    features_dir = output / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        features_dir / f"windows_{split}.npz",
        domain=windows["domain"],
        endpoint=windows["endpoint"],
        scale=windows["scale"],
        y_raw=windows["y_raw"],
        y_scaled=windows["y_scaled"],
    )
    per_domain = {}
    for domain in np.unique(windows["domain"]):
        mask = windows["domain"] == domain
        per_domain[str(domain)] = {
            "n_windows": int(np.sum(mask)),
            "target_clip_fraction_scaled": clip_fraction(windows["y_scaled"][mask]),
        }
    meta = {"split": split, "n_windows": int(len(windows["domain"])), "per_domain": per_domain}
    (features_dir / f"windows_{split}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_windows(output: Path, split: str) -> dict:
    data = np.load(output / "features" / f"windows_{split}.npz", allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_frozen_pipeline(base_cfg: dict, device: str):
    import torch
    from chronos import ChronosPipeline

    pipeline = ChronosPipeline.from_pretrained(
        base_cfg["checkpoint"]["name"],
        device_map="cpu",
        local_files_only=bool(base_cfg["checkpoint"]["local_files_only"]),
    )
    hf = pipeline.model.model
    hf.to(device)
    hf.eval()
    centers = pipeline.tokenizer.centers.detach().cpu().numpy().astype(np.float64)
    n_special = int(base_cfg["checkpoint"]["n_special_tokens"])
    expected = int(base_cfg["checkpoint"]["original_V"]) - n_special - 1
    if len(centers) != expected:
        raise RuntimeError(f"native center count {len(centers)} != expected {expected}")
    return pipeline, hf, centers


def export_anchor_head(hf, centers: np.ndarray, n_special: int, output: Path) -> Path:
    import torch

    path = output / "features" / "anchor_head.npz"
    if path.exists():
        return path
    with torch.no_grad():
        weight = hf.lm_head.weight.detach().cpu().numpy().astype(np.float64)
    if bool(hf.config.tie_word_embeddings):
        weight = weight * float(hf.model_dim) ** -0.5
    W_value = weight[n_special:n_special + len(centers)]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, W=W_value, centers=centers)
    return path


def feature_path(output: Path, split: str, b_in: str) -> Path:
    return output / "features" / f"feat_{split}__bin{b_in}.npy"


def extract_features(proto: dict, base_cfg: dict, output: Path, split: str, b_in: str, device: str) -> dict:
    import torch

    path = feature_path(output, split, b_in)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    windows_path = output / "features" / f"windows_{split}.npz"
    if not windows_path.exists():
        save_windows(output, split, build_windows(base_cfg, split))
    windows = load_windows(output, split)
    contexts = build_windows(base_cfg, split)["contexts"]
    scale = windows["scale"]
    start = time.monotonic()
    context_clip = {}
    if b_in != "native":
        B_in = int(b_in)
        scaled = contexts.astype(np.float64) / scale[:, None]
        for domain in np.unique(windows["domain"]):
            mask = windows["domain"] == domain
            context_clip[str(domain)] = clip_fraction(scaled[mask])
        contexts = (quantize_dequantize(scaled, B_in) * scale[:, None]).astype(np.float32)
    pipeline, hf, centers = load_frozen_pipeline(base_cfg, device)
    export_anchor_head(hf, centers, int(base_cfg["checkpoint"]["n_special_tokens"]), output)
    decoder_start = int(hf.config.decoder_start_token_id)
    features = np.empty((len(contexts), FEATURE_DIM), dtype=np.float32)
    with torch.no_grad():
        for begin in range(0, len(contexts), EXTRACT_BATCH):
            batch = torch.as_tensor(contexts[begin:begin + EXTRACT_BATCH])
            input_ids, attention_mask, _ = pipeline.tokenizer.context_input_transform(batch)
            decoder_input_ids = torch.full((len(batch), 1), decoder_start, dtype=torch.long)
            outputs = hf(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                decoder_input_ids=decoder_input_ids.to(device),
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = outputs.decoder_hidden_states[-1][:, 0, :]
            features[begin:begin + len(batch)] = hidden.detach().cpu().numpy().astype(np.float32)
    wallclock = time.monotonic() - start
    if not np.all(np.isfinite(features)):
        raise RuntimeError(f"EXECUTION_FAILURE: non-finite features for {split}/bin{b_in}")
    np.save(path, features)
    meta = {
        "split": split,
        "b_in": b_in,
        "n_rows": int(len(features)),
        "feature_dim": FEATURE_DIM,
        "all_finite": True,
        "wallclock_seconds": float(wallclock),
        "context_clip_fraction_per_domain": context_clip,
        "created_at_utc": e8.utc_now(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": split, "b_in": b_in, "rows": meta["n_rows"], "seconds": round(wallclock, 1)}))
    return meta


# ----------------------------------------------------------------------------
# fit manifest
# ----------------------------------------------------------------------------

def judgment_relevant(b_in: str, B_out: int, n: int) -> bool:
    if n != 8192:
        return False
    if b_in == "native" and B_out in {256, 512, 1024, 2048, 4096}:
        return True
    return (b_in, B_out) in {("1024", 1024), ("64", 1024), ("1024", 64)}


def all_fits(proto: dict) -> pd.DataFrame:
    design = proto["design"]
    rows = []
    n_all = [(int(n), "core") for n in design["n_values_core"]]
    n_all += [(int(n), "optional_n32768") for n in design["n_descriptive_optional"]]
    for b_in in [str(v) for v in design["B_in_grid"]]:
        for B_out in map(int, design["B_out_grid"]):
            for n, tier in n_all:
                for seed in map(int, design["seeds"]):
                    rows.append(
                        {
                            "fit_id": f"main__bin{b_in}__bout{B_out}__n{n}__seed{seed}",
                            "arm": "main", "b_in": b_in, "B_out": B_out, "n": n, "seed": seed,
                            "tier": tier, "judgment_relevant": judgment_relevant(b_in, B_out, n),
                        }
                    )
    for B_out in map(int, design["B_out_grid"]):
        for seed in map(int, design["seeds"]):
            rows.append(
                {
                    "fit_id": f"rank16__binnative__bout{B_out}__n8192__seed{seed}",
                    "arm": "rank16", "b_in": "native", "B_out": B_out, "n": 8192, "seed": seed,
                    "tier": "core", "judgment_relevant": False,
                }
            )
            rows.append(
                {
                    "fit_id": f"marginal__bout{B_out}__n8192__seed{seed}",
                    "arm": "marginal", "b_in": "none", "B_out": B_out, "n": 8192, "seed": seed,
                    "tier": "core", "judgment_relevant": False,
                }
            )
    for b_in in [str(v) for v in design["B_in_grid"]]:
        rows.append(
            {
                "fit_id": f"anchor__bin{b_in}", "arm": "anchor", "b_in": b_in,
                "B_out": -1, "n": 0, "seed": 0, "tier": "core", "judgment_relevant": False,
            }
        )
    frame = pd.DataFrame(rows)
    if frame["fit_id"].duplicated().any():
        raise RuntimeError("duplicate fit ids")
    return frame


def load_eta_decision(output: Path) -> dict:
    path = output / "eta_decision.json"
    if not path.exists():
        raise RuntimeError("run preflight before formal fits (eta_decision.json missing)")
    return json.loads(path.read_text(encoding="utf-8"))


def active_fits(manifest: pd.DataFrame, decision: dict) -> pd.DataFrame:
    keep = manifest.copy()
    if not decision["include_n32768"]:
        keep = keep[keep["tier"] != "optional_n32768"]
    kept_b_in = decision["descriptive_b_in_kept"]
    if kept_b_in != "all":
        allowed = {str(v) for v in kept_b_in} | {"native", "none"}
        keep = keep[keep["judgment_relevant"] | keep["b_in"].astype(str).isin(allowed)]
    return keep.reset_index(drop=True)


def preregister(proto: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("fits/*/metrics.csv")):
        raise RuntimeError("cannot preregister after e12 results exist")
    manifest = all_fits(proto)
    manifest.to_csv(output / "p13_fits.csv", index=False)
    info = {
        "schema_version": 1,
        "run_id": proto["run_id"],
        "signal": proto["signal"],
        "status": "PREREGISTERED",
        "preregistered_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
        "base_config_sha256": proto["base"]["config_sha256"],
        "n_fit_rows": int(len(manifest)),
        "n_lbfgs_fits_with_optional": int(len(manifest[manifest["arm"].isin(["main", "rank16"])])),
        "host": socket.gethostname(),
        "python": sys.version,
    }
    (output / "p13_manifest.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "fit_rows": len(manifest)}, indent=2))


# ----------------------------------------------------------------------------
# fitting (phase 1: no CRPS code path)
# ----------------------------------------------------------------------------

def subsample_indices(seed: int, n: int, pool_size: int) -> np.ndarray:
    if n > pool_size:
        raise RuntimeError(f"subsample n={n} exceeds pool size {pool_size}")
    rng = np.random.default_rng([int(seed), int(n)])
    return np.sort(rng.choice(pool_size, size=int(n), replace=False))


def lbfgs_options(proto: dict) -> dict:
    fit = proto["fit"]
    return {
        "max_iter": int(fit["lbfgs_max_iter"]),
        "history_size": int(fit["lbfgs_history_size"]),
        "tolerance_grad": float(fit["lbfgs_tolerance_grad"]),
        "tolerance_change": float(fit["lbfgs_tolerance_change"]),
        "line_search_fn": str(fit["line_search_fn"]),
    }


def fit_linear_head(proto: dict, features: np.ndarray, target_bins: np.ndarray, B_out: int, device: str, rank16_seed: int | None = None) -> tuple[dict, dict]:
    """Fixed-budget LBFGS fit of the frozen mean-NLL objective.

    Optimization runs in per-fit standardized feature coordinates and the
    result is mapped back exactly (affine reparametrization; identical objective
    and model class) to the frozen raw-coordinate interface. The unregularized
    multinomial NLL has no finite optimum when buckets are empty, so the
    estimator is defined as the single-round (max_iter 350) LBFGS solution;
    both raw- and standardized-coordinate gradient norms are recorded.
    """
    import torch

    floor = float(proto["fit"]["probability_floor"])
    H_raw = np.asarray(features, dtype=np.float64)
    mu = H_raw.mean(axis=0)
    sigma = H_raw.std(axis=0)
    sigma[sigma < 1e-8] = 1e-8
    H = torch.as_tensor((H_raw - mu) / sigma, device=device)
    t = torch.as_tensor(np.asarray(target_bins, dtype=np.int64), device=device)
    rows = torch.arange(len(t), device=device)
    if rank16_seed is None:
        W = torch.zeros((B_out, FEATURE_DIM), dtype=torch.float64, device=device, requires_grad=True)
        b = torch.zeros(B_out, dtype=torch.float64, device=device, requires_grad=True)
        params = [W, b]

        def logits_fn(features_t, active):
            return features_t @ active[0].T + active[1]
    else:
        generator = torch.Generator().manual_seed(int(rank16_seed))
        U = (torch.randn((B_out, 16), generator=generator, dtype=torch.float64) * 0.02).to(device).requires_grad_(True)
        Vm = (torch.randn((FEATURE_DIM, 16), generator=generator, dtype=torch.float64) * 0.02).to(device).requires_grad_(True)
        b = (torch.randn(B_out, generator=generator, dtype=torch.float64) * 0.02).to(device).requires_grad_(True)
        params = [U, Vm, b]

        def logits_fn(features_t, active):
            return (features_t @ active[1]) @ active[0].T + active[2]

    def mean_nll(features_t, active):
        pmf = torch.softmax(logits_fn(features_t, active), dim=1)
        return -(torch.log(torch.clamp(pmf[rows, t], min=floor))).mean()

    optimizer = torch.optim.LBFGS(params, **lbfgs_options(proto))
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad()
        loss = mean_nll(H, params)
        loss.backward()
        evaluations += 1
        return loss

    with torch.no_grad():
        initial_nll = float(mean_nll(H, params))
    start = time.monotonic()
    optimizer.step(closure)
    wallclock = time.monotonic() - start
    optimizer.zero_grad()
    std_loss = mean_nll(H, params)
    std_loss.backward()
    grad_std = float(max(p.grad.detach().abs().max().item() for p in params))
    sigma_t = torch.as_tensor(sigma, device=device)
    shift_t = torch.as_tensor(mu / sigma, device=device)
    with torch.no_grad():
        if rank16_seed is None:
            raw_params = [
                (params[0] / sigma_t).clone().requires_grad_(True),
                (params[1] - params[0] @ shift_t).clone().requires_grad_(True),
            ]
            head = {"W": raw_params[0].detach().cpu().numpy(), "b": raw_params[1].detach().cpu().numpy()}
        else:
            raw_params = [
                params[0].clone().requires_grad_(True),
                (params[1] / sigma_t[:, None]).clone().requires_grad_(True),
                (params[2] - params[0] @ (params[1].T @ shift_t)).clone().requires_grad_(True),
            ]
            head = {
                "U": raw_params[0].detach().cpu().numpy(),
                "V": raw_params[1].detach().cpu().numpy(),
                "b": raw_params[2].detach().cpu().numpy(),
            }
    H_orig = torch.as_tensor(H_raw, device=device)
    raw_loss = mean_nll(H_orig, raw_params)
    raw_loss.backward()
    grad_raw = float(max(p.grad.detach().abs().max().item() for p in raw_params))
    final_nll = float(raw_loss.detach())
    diagnostics = {
        "initial_mean_nll": initial_nll,
        "final_mean_nll": final_nll,
        "final_leq_initial": bool(final_nll <= initial_nll),
        "final_finite": bool(np.isfinite(final_nll)),
        "grad_inf_norm_mean_nll": grad_raw,
        "grad_inf_norm_mean_nll_std_coords": grad_std,
        "feature_standardization_mapped_back_exactly": True,
        "closure_evaluations": int(evaluations),
        "fit_wallclock_seconds": float(wallclock),
    }
    return head, diagnostics


class FeatureCache:
    def __init__(self, output: Path, split: str):
        self.output = output
        self.split = split
        self._cache: dict[str, np.ndarray] = {}

    def get(self, b_in: str) -> np.ndarray:
        if b_in not in self._cache:
            path = feature_path(self.output, self.split, b_in)
            if not path.exists():
                raise RuntimeError(f"missing features {path}; run extract-features first")
            self._cache[b_in] = np.load(path)
        return self._cache[b_in]


def run_fit_task(proto: dict, output: Path, task: dict, cache: FeatureCache, windows_train: dict, device: str) -> None:
    fit_dir = output / "fits" / task["fit_id"]
    if (fit_dir / "DONE_FIT").exists():
        return
    fit_dir.mkdir(parents=True, exist_ok=True)
    arm = str(task["arm"])
    diag: dict = {
        "fit_id": task["fit_id"], "arm": arm, "b_in": str(task["b_in"]),
        "B_out": int(task["B_out"]), "n": int(task["n"]), "seed": int(task["seed"]),
    }
    if arm == "anchor":
        if not (output / "features" / "anchor_head.npz").exists():
            raise RuntimeError("anchor head missing; run extract-features on a native split first")
        diag.update({"no_fit_required": True, "gates_pass": True})
    else:
        pool_size = len(windows_train["y_scaled"])
        indices = subsample_indices(int(task["seed"]), int(task["n"]), pool_size)
        y_scaled = windows_train["y_scaled"][indices]
        target_bins = bin_index(y_scaled, int(task["B_out"]))
        diag["subsample_sha256"] = hashlib.sha256(indices.tobytes()).hexdigest()
        diag["target_clip_fraction"] = clip_fraction(y_scaled)
        if arm == "marginal":
            counts = np.bincount(target_bins, minlength=int(task["B_out"])).astype(np.float64)
            pmf = counts / counts.sum()
            np.savez(fit_dir / "head.npz", pmf=pmf)
            diag.update({"head_type": "marginal_histogram", "gates_pass": True})
        else:
            features = cache.get(str(task["b_in"]))[indices]
            rank_seed = int(task["seed"]) if arm == "rank16" else None
            head, fit_diag = fit_linear_head(
                proto, features, target_bins, int(task["B_out"]), device, rank16_seed=rank_seed
            )
            np.savez(fit_dir / "head.npz", **head)
            diag.update(fit_diag)
            diag["parameter_count"] = (
                int(task["B_out"]) * (FEATURE_DIM + 1)
                if arm == "main"
                else int(task["B_out"]) * 17 + FEATURE_DIM * 16
            )
            diag["gates_pass"] = bool(diag["final_finite"] and diag["final_leq_initial"])
    diag["completed_at_utc"] = e8.utc_now()
    (fit_dir / "fit_diag.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    (fit_dir / "DONE_FIT").write_text("COMPLETE\n", encoding="ascii")
    print(json.dumps({"fit_id": task["fit_id"], "gates_pass": diag["gates_pass"], "seconds": round(diag.get("fit_wallclock_seconds", 0.0), 2)}))


def run_fit_shard(proto: dict, output: Path, shard_index: int, num_shards: int, device: str) -> None:
    manifest = pd.read_csv(output / "p13_fits.csv")
    decision = load_eta_decision(output)
    active = active_fits(manifest, decision)
    windows_train = load_windows(output, "train")
    cache = FeatureCache(output, "train")
    for task in active.iloc[shard_index::num_shards].to_dict("records"):
        run_fit_task(proto, output, task, cache, windows_train, device)


def check_phase1(proto: dict, output: Path) -> dict:
    manifest = pd.read_csv(output / "p13_fits.csv")
    decision = load_eta_decision(output)
    active = active_fits(manifest, decision)
    failed = []
    for task in active.itertuples(index=False):
        fit_dir = output / "fits" / str(task.fit_id)
        if not (fit_dir / "DONE_FIT").exists() or not (fit_dir / "fit_diag.json").exists():
            raise RuntimeError(f"EXECUTION_FAILURE: incomplete fit {task.fit_id}")
        diag = json.loads((fit_dir / "fit_diag.json").read_text(encoding="utf-8"))
        if not diag["gates_pass"]:
            failed.append(str(task.fit_id))
    report = {
        "all_pass": not failed,
        "n_fits": int(len(active)),
        "failed_fits": failed,
        "checked_at_utc": e8.utc_now(),
    }
    (output / "phase1_gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failed:
        raise RuntimeError(f"EXECUTION_FAILURE: fit gates failed for {failed}")
    print(json.dumps(report, indent=2))
    return report


# ----------------------------------------------------------------------------
# evaluation (phase 2)
# ----------------------------------------------------------------------------

def domain_normalizers(base_cfg: dict) -> dict[str, float]:
    normalizers = {}
    for domain, values in e8.load_domains(base_cfg).items():
        train_end, _ = e8.split_indices(len(values), base_cfg)
        train_values = values[:train_end]
        center = float(np.mean(train_values))
        mad = float(np.mean(np.abs(train_values - center)))
        normalizers[domain] = mad if mad > 0 else 1.0
    return normalizers


def head_logits(task: dict, head: dict, features: np.ndarray) -> np.ndarray:
    H = np.asarray(features, dtype=np.float64)
    if str(task["arm"]) == "rank16":
        return (H @ head["V"]) @ head["U"].T + head["b"]
    return H @ head["W"].T + head["b"]


def evaluate_fit(proto: dict, base_cfg: dict, output: Path, task: dict, cache: FeatureCache, windows_test: dict, normalizers: dict) -> None:
    fit_dir = output / "fits" / str(task["fit_id"])
    if (fit_dir / "DONE_EVAL").exists():
        return
    arm = str(task["arm"])
    scale = windows_test["scale"]
    y_raw = windows_test["y_raw"]
    domains = windows_test["domain"]
    n_windows = len(y_raw)
    if arm == "anchor":
        anchor = np.load(output / "features" / "anchor_head.npz")
        centers = anchor["centers"]
        weight = anchor["W"]
        features = cache.get(str(task["b_in"]))
    elif arm == "marginal":
        head = np.load(fit_dir / "head.npz")
        centers = bin_centers(int(task["B_out"]))
        pmf_row = head["pmf"]
        features = None
    else:
        data = np.load(fit_dir / "head.npz")
        head = {key: data[key] for key in data.files}
        centers = bin_centers(int(task["B_out"]))
        features = cache.get(str(task["b_in"]))
    crps = np.empty(n_windows, dtype=np.float64)
    max_rowsum_dev = 0.0
    start = time.monotonic()
    for begin in range(0, n_windows, EVAL_CHUNK):
        end = min(begin + EVAL_CHUNK, n_windows)
        if arm == "marginal":
            pmf = np.broadcast_to(pmf_row, (end - begin, len(centers)))
        else:
            if arm == "anchor":
                logits = np.asarray(features[begin:end], dtype=np.float64) @ weight.T
            else:
                logits = head_logits(task, head, features[begin:end])
            logits = logits - logits.max(axis=1, keepdims=True)
            pmf = np.exp(logits)
            pmf /= pmf.sum(axis=1, keepdims=True)
            max_rowsum_dev = max(max_rowsum_dev, float(np.abs(pmf.sum(axis=1) - 1.0).max()))
        support = centers[None, :] * scale[begin:end, None]
        crps[begin:end] = crps_pmf_rows(support, pmf, y_raw[begin:end])
    wallclock = time.monotonic() - start
    if not np.all(np.isfinite(crps)):
        raise RuntimeError(f"EXECUTION_FAILURE: non-finite CRPS in {task['fit_id']}")
    rows = []
    for domain in sorted(set(map(str, domains))):
        mask = domains == domain
        rows.append(
            {
                "fit_id": task["fit_id"], "arm": arm, "b_in": str(task["b_in"]),
                "B_out": int(task["B_out"]), "n": int(task["n"]), "seed": int(task["seed"]),
                "cluster_id": domain,
                "dataset": domain.split("/", 1)[0], "domain": domain.split("/", 1)[1],
                "split": "test", "horizon": 1,
                "n_eval_windows": int(np.sum(mask)),
                "normalized_CRPS": float(np.mean(crps[mask]) / normalizers[domain]),
            }
        )
    pd.DataFrame(rows).to_csv(fit_dir / "metrics.csv", index=False)
    eval_diag = {
        "fit_id": task["fit_id"],
        "max_pmf_rowsum_abs_deviation": max_rowsum_dev,
        "eval_wallclock_seconds": float(wallclock),
        "completed_at_utc": e8.utc_now(),
    }
    (fit_dir / "eval_diag.json").write_text(json.dumps(eval_diag, indent=2) + "\n", encoding="utf-8")
    (fit_dir / "DONE_EVAL").write_text("COMPLETE\n", encoding="ascii")


def run_eval_shard(proto: dict, base_cfg: dict, output: Path, shard_index: int, num_shards: int) -> None:
    gate_path = output / "phase1_gate_report.json"
    if not gate_path.exists() or not json.loads(gate_path.read_text(encoding="utf-8"))["all_pass"]:
        raise RuntimeError("phase-1 gates missing or failed; phase 2 is forbidden")
    manifest = pd.read_csv(output / "p13_fits.csv")
    decision = load_eta_decision(output)
    active = active_fits(manifest, decision)
    windows_test = load_windows(output, "test")
    normalizers = domain_normalizers(base_cfg)
    cache = FeatureCache(output, "test")
    selected = active.iloc[shard_index::num_shards]
    for task in selected.to_dict("records"):
        evaluate_fit(proto, base_cfg, output, task, cache, windows_test, normalizers)
    print(json.dumps({"shard": shard_index, "evaluated": int(len(selected))}))


# ----------------------------------------------------------------------------
# preflight (results-blind)
# ----------------------------------------------------------------------------

def preflight(proto: dict, base_cfg: dict, output: Path, device: str) -> None:
    import torch

    pf = proto["preflight"]
    gates_cfg = pf["gates"]
    output.mkdir(parents=True, exist_ok=True)
    extract_times = []
    for b_in in [str(v) for v in pf["corner_matrix"]["B_in"]]:
        for split in ("train", "test"):
            meta = extract_features(proto, base_cfg, output, split, b_in, device)
            extract_times.append(float(meta["wallclock_seconds"]))
    windows_train = load_windows(output, "train")
    windows_test = load_windows(output, "test")
    expected_rows = {"train": len(windows_train["y_raw"]), "test": len(windows_test["y_raw"])}
    checks = {}
    for b_in in [str(v) for v in pf["corner_matrix"]["B_in"]]:
        for split in ("train", "test"):
            arr = np.load(feature_path(output, split, b_in))
            checks[f"rows_match__{split}__bin{b_in}"] = bool(len(arr) == expected_rows[split])
            checks[f"finite__{split}__bin{b_in}"] = bool(np.all(np.isfinite(arr)))
    B_small = int(min(int(v) for v in pf["corner_matrix"]["B_in"] if str(v) != "native"))
    probe_low = np.array([VALUE_LOW - 1.0, VALUE_LOW])
    probe_high = np.array([VALUE_HIGH, VALUE_HIGH + 1.0])
    checks["quantization_boundary_probe_low"] = bool(np.all(bin_index(probe_low, B_small) == 0))
    checks["quantization_boundary_probe_high"] = bool(np.all(bin_index(probe_high, B_small) == B_small - 1))
    contexts = build_windows(base_cfg, "train")["contexts"].astype(np.float64)
    scaled = contexts / windows_train["scale"][:, None]
    occupied = np.unique(bin_index(scaled.ravel(), B_small))
    occupied_diagnostic = {
        "b_in": B_small,
        "occupied_bucket_min": int(occupied.min()),
        "occupied_bucket_max": int(occupied.max()),
        "note": "recorded diagnostic only: extreme-bucket occupancy is a data property, not an implementation check",
    }
    pipeline, hf, centers = load_frozen_pipeline(base_cfg, device)
    anchor_path = export_anchor_head(hf, centers, int(base_cfg["checkpoint"]["n_special_tokens"]), output)
    anchor = np.load(anchor_path)
    probe = torch.as_tensor(build_windows(base_cfg, "test")["contexts"][:64])
    input_ids, attention_mask, _ = pipeline.tokenizer.context_input_transform(probe)
    decoder_input_ids = torch.full((len(probe), 1), int(hf.config.decoder_start_token_id), dtype=torch.long)
    with torch.no_grad():
        outputs = hf(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
            decoder_input_ids=decoder_input_ids.to(device), output_hidden_states=True, return_dict=True,
        )
        model_logits = outputs.logits[:, 0, :].detach().cpu().numpy().astype(np.float64)
        hidden = outputs.decoder_hidden_states[-1][:, 0, :].detach().cpu().numpy().astype(np.float64)
    n_special = int(base_cfg["checkpoint"]["n_special_tokens"])
    reproduced = hidden @ anchor["W"].T
    anchor_gap = float(np.abs(reproduced - model_logits[:, n_special:n_special + len(centers)]).max())
    checks["anchor_logits_match"] = bool(anchor_gap <= float(gates_cfg["anchor_logits_match_model_logits_max_abs"]))
    pool_size = len(windows_train["y_scaled"])
    fit_reports = []
    fit_wallclocks = []
    for b_in in [str(v) for v in pf["corner_matrix"]["B_in"]]:
        features_all = np.load(feature_path(output, "train", b_in))
        test_features = np.load(feature_path(output, "test", b_in))
        for B_out in map(int, pf["corner_matrix"]["B_out"]):
            indices = subsample_indices(int(pf["seed"]), int(pf["n"]), pool_size)
            target_bins = bin_index(windows_train["y_scaled"][indices], B_out)
            head, diag = fit_linear_head(proto, features_all[indices], target_bins, B_out, device)
            with torch.no_grad():
                logits = torch.as_tensor(test_features[:2048], dtype=torch.float64) @ torch.as_tensor(head["W"].T) + torch.as_tensor(head["b"])
                pmf = torch.softmax(logits, dim=1).numpy()
            rowsum_dev = float(np.abs(pmf.sum(axis=1) - 1.0).max())
            report = {
                "b_in": b_in, "B_out": B_out, **diag,
                "pmf_rowsum_max_abs_deviation": rowsum_dev,
                "grad_recorded_not_gated": True,
                "rowsum_gate_pass": bool(rowsum_dev <= float(gates_cfg["pmf_row_sum_max_abs_deviation"])),
                "wallclock_gate_pass": bool(diag["fit_wallclock_seconds"] <= float(gates_cfg["single_fit_wallclock_max_seconds"])),
            }
            fit_reports.append(report)
            fit_wallclocks.append(float(diag["fit_wallclock_seconds"]))
    manifest = all_fits(proto)
    lbfgs_mask = manifest["arm"].isin(["main", "rank16"])
    fits_with_optional = int((lbfgs_mask).sum())
    fits_core = int((lbfgs_mask & (manifest["tier"] == "core")).sum())
    G, nvidia_raw = count_free_gpus()
    try:
        free_g = subprocess.check_output(["free", "-g"], text=True)
    except (OSError, subprocess.CalledProcessError):
        free_g = "unavailable"
    t_max_fit = max(fit_wallclocks)
    per_bin_extract = float(np.mean(extract_times)) * 2.0  # train+test per B_in
    t_extract_total = per_bin_extract * 9.0
    budget = float(pf["eta_gate_seconds"])

    def eta(count: int) -> float:
        return count / G * t_max_fit + t_extract_total + 600.0

    include_n32768 = bool(eta(fits_with_optional) <= budget)
    active_count = fits_with_optional if include_n32768 else fits_core
    descriptive_b_in_kept: object = "all"
    if not include_n32768 and eta(fits_core) > budget:
        descriptive_b_in_kept = [8, 64, 256, 1024, "native"]
        shrunk = active_fits(manifest, {"include_n32768": False, "descriptive_b_in_kept": descriptive_b_in_kept})
        active_count = int(shrunk["arm"].isin(["main", "rank16"]).sum())
        if eta(active_count) > budget:
            raise RuntimeError("ETA gate exceeded after all preregistered degradations; stop and escalate")
    decision = {
        "include_n32768": include_n32768,
        "descriptive_b_in_kept": descriptive_b_in_kept,
        "active_lbfgs_fits": int(active_count),
        "eta_seconds_active": float(eta(active_count)),
        "reason": "preregistered degradation order applied mechanically from measured preflight timings",
    }
    (output / "eta_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    gate_pass = bool(
        all(checks.values())
        and all(
            r["final_finite"] and r["final_leq_initial"] and r["rowsum_gate_pass"] and r["wallclock_gate_pass"]
            for r in fit_reports
        )
    )
    report = {
        "seed": int(pf["seed"]),
        "checks": checks,
        "occupied_bucket_range_diagnostic": occupied_diagnostic,
        "anchor_logits_max_abs_gap": anchor_gap,
        "corner_fits": fit_reports,
        "extract_wallclocks_seconds": extract_times,
        "t_max_fit_seconds": float(t_max_fit),
        "t_extract_total_estimate_seconds": float(t_extract_total),
        "G_free_gpus": int(G),
        "nvidia_smi_raw": nvidia_raw,
        "free_g_raw": free_g,
        "fits_with_optional": fits_with_optional,
        "fits_core": fits_core,
        "eta_decision": decision,
        "gates_all_pass": gate_pass,
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "note": "results-blind preflight: no CRPS or science quantity is computed or persisted",
    }
    (output / "preflight_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gates_all_pass": gate_pass, "t_max_fit": t_max_fit, "eta_decision": decision}, indent=2))
    if not gate_pass:
        raise RuntimeError("EXECUTION_FAILURE: preflight gates failed")


def count_free_gpus() -> tuple[int, str]:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return 1, "nvidia-smi unavailable; assuming G=1"
    free = 0
    for line in raw.strip().splitlines():
        _, mem, util = [item.strip() for item in line.split(",")]
        if float(mem) < 1024 and float(util) < 5:
            free += 1
    return max(free, 1), raw


# ----------------------------------------------------------------------------
# adjudication
# ----------------------------------------------------------------------------

def collect_metrics(output: Path, active: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for task in active.itertuples(index=False):
        fit_dir = output / "fits" / str(task.fit_id)
        if not (fit_dir / "metrics.csv").exists() or not (fit_dir / "DONE_EVAL").exists():
            raise RuntimeError(f"EXECUTION_FAILURE: missing evaluation for {task.fit_id}")
        frames.append(pd.read_csv(fit_dir / "metrics.csv"))
    return pd.concat(frames, ignore_index=True)


def shared_bootstrap_indices(proto: dict) -> np.ndarray:
    boot = proto["judgment"]["bootstrap"]
    rng = np.random.default_rng(int(boot["seed"]))
    return rng.integers(0, int(proto["judgment"]["n_clusters"]), size=(int(boot["replicates"]), int(proto["judgment"]["n_clusters"])))


def ci_from_indices(values: np.ndarray, indices: np.ndarray, confidence: float) -> tuple[float, float]:
    bootstrap = np.median(values[indices], axis=1)
    alpha = 1.0 - confidence
    lower, upper = np.quantile(bootstrap, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lower), float(upper)


def adjudicate(proto: dict, base_cfg: dict, output: Path) -> dict:
    judgment = proto["judgment"]
    manifest = pd.read_csv(output / "p13_fits.csv")
    decision = load_eta_decision(output)
    active = active_fits(manifest, decision)
    metrics = collect_metrics(output, active)
    if not np.all(np.isfinite(metrics["normalized_CRPS"])) or not np.all(metrics["normalized_CRPS"] > 0):
        raise RuntimeError("non-finite or non-positive normalized CRPS encountered")
    main = metrics[metrics["arm"] == "main"].copy()
    main["b_in"] = main["b_in"].astype(str)
    judged = active[active["judgment_relevant"] & (active["arm"] == "main")]
    for cell in judged[["b_in", "B_out", "n"]].drop_duplicates().itertuples(index=False):
        block = main[(main["b_in"] == str(cell.b_in)) & (main["B_out"] == int(cell.B_out)) & (main["n"] == int(cell.n))]
        if block["seed"].nunique() != 10 or len(block) != 70:
            raise RuntimeError(f"judgment cell coverage drifted: {cell}")
        for _, per_domain in block.groupby("cluster_id"):
            if per_domain["normalized_CRPS"].nunique() != 10:
                raise RuntimeError(f"identical CRPS across seeds in judgment cell {cell} (semantic invariant violated)")
    seed_mean = (
        main.groupby(["b_in", "B_out", "n", "cluster_id"], as_index=False)["normalized_CRPS"]
        .mean()
        .rename(columns={"normalized_CRPS": "mean_normalized_CRPS_over_seeds"})
    )
    surface = (
        seed_mean.groupby(["b_in", "B_out", "n"], as_index=False)["mean_normalized_CRPS_over_seeds"]
        .agg(["median", "mean"])
        .reset_index()
        .rename(columns={"median": "median_across_domains", "mean": "mean_across_domains"})
    )
    surface.to_csv(output / "p13_descriptive_surface.csv", index=False)
    control = metrics[metrics["arm"] != "main"]
    control_summary = (
        control.groupby(["arm", "b_in", "B_out", "n"], as_index=False)["normalized_CRPS"]
        .agg(["median", "mean"])
        .reset_index()
    )
    control_summary.to_csv(output / "p13_control_arms_summary.csv", index=False)
    indices = shared_bootstrap_indices(proto)
    confidence = float(judgment["bootstrap"]["confidence"])
    a_cfg = judgment["p13a"]
    margin = float(a_cfg["margin_delta"])
    slice_a = seed_mean[(seed_mean["b_in"] == "native") & (seed_mean["n"] == 8192)]
    pivot_a = slice_a.pivot(index="cluster_id", columns="B_out", values="mean_normalized_CRPS_over_seeds").sort_index()
    reference = int(a_cfg["reference_B_out"])
    pair_results = []
    delta_rows = []
    for B in map(int, a_cfg["pairs_B_out"]):
        deltas = ((pivot_a[B] - pivot_a[reference]) / pivot_a[reference]).to_numpy(dtype=float)
        lower, upper = ci_from_indices(deltas, indices, confidence)
        pair_results.append(
            {
                "B_out": B, "reference_B_out": reference,
                "median_delta": float(np.median(deltas)),
                "mean_delta": float(np.mean(deltas)),
                "ci95_median_delta": [lower, upper],
                "ci_upper_lt_plus_margin": bool(upper < margin),
                "two_sided_band_descriptive": bool(lower > -margin and upper < margin),
            }
        )
        for cluster, value in zip(pivot_a.index, deltas):
            delta_rows.append({"contrast": f"p13a_{B}_vs_{reference}", "cluster_id": cluster, "delta": float(value)})
    p13a_pass = bool(all(r["ci_upper_lt_plus_margin"] for r in pair_results))
    b_cfg = judgment["p13b"]
    cells = {
        "base": ("1024", 1024),
        "input_contrast": ("64", 1024),
        "output_contrast": ("1024", 64),
    }
    per_domain = {}
    for name, (b_in, B_out) in cells.items():
        block = seed_mean[(seed_mean["b_in"] == b_in) & (seed_mean["B_out"] == B_out) & (seed_mean["n"] == 8192)]
        per_domain[name] = block.set_index("cluster_id")["mean_normalized_CRPS_over_seeds"].sort_index()
    delta_in = (per_domain["input_contrast"] - per_domain["base"]).to_numpy(dtype=float)
    delta_out = (per_domain["output_contrast"] - per_domain["base"]).to_numpy(dtype=float)
    diff = delta_out - delta_in
    diff_lower, diff_upper = ci_from_indices(diff, indices, confidence)
    in_lower, in_upper = ci_from_indices(delta_in, indices, confidence)
    out_lower, out_upper = ci_from_indices(delta_out, indices, confidence)
    for cluster, d_in, d_out in zip(per_domain["base"].index, delta_in, delta_out):
        delta_rows.append({"contrast": "p13b_delta_in", "cluster_id": cluster, "delta": float(d_in)})
        delta_rows.append({"contrast": "p13b_delta_out", "cluster_id": cluster, "delta": float(d_out)})
    pd.DataFrame(delta_rows).to_csv(output / "p13_cluster_deltas.csv", index=False)
    p13b_eligible = p13a_pass
    p13b_pass = bool(diff_lower > 0.0)
    verdict = {
        "signal": proto["signal"],
        "experiment": proto["experiment"],
        "judgment_eligible": True,
        "post_hoc_planning_disclosed": True,
        "p13a": {
            "name": a_cfg["name"],
            "status": "CONFIRMED" if p13a_pass else "NOT_CONFIRMED",
            "margin_delta": margin,
            "margin_anchor": a_cfg["margin_anchor"],
            "pairs": pair_results,
            "criterion": a_cfg["pass_rule"],
            "claim_boundary": a_cfg["claim_boundary"],
        },
        "p13b": {
            "name": b_cfg["name"],
            "judgment_eligible": p13b_eligible,
            "status": ("CONFIRMED" if p13b_pass else "NOT_CONFIRMED") if p13b_eligible else "DESCRIPTIVE_ONLY",
            "median_delta_out_minus_delta_in": float(np.median(diff)),
            "ci95_median_diff": [diff_lower, diff_upper],
            "descriptive_components": {
                "delta_in_median": float(np.median(delta_in)),
                "delta_in_ci95": [in_lower, in_upper],
                "delta_out_median": float(np.median(delta_out)),
                "delta_out_ci95": [out_lower, out_upper],
            },
            "criterion": b_cfg["pass_rule"],
            "claim_boundary": b_cfg["claim_boundary"],
        },
        "gatekeeping": judgment["gatekeeping"],
        "interpretation": judgment["interpretation"],
        "no_cross_experiment_aggregation_with_P12": True,
        "bootstrap": {
            "replicates": int(judgment["bootstrap"]["replicates"]),
            "seed": int(judgment["bootstrap"]["seed"]),
            "confidence": confidence,
            "shared_domain_resample_indices": True,
        },
        "eta_decision": decision,
        "created_at_utc": e8.utc_now(),
        "source_git_hash": e8.git_hash(),
        "protocol_sha256": e8.sha256(PROTOCOL_PATH),
    }
    (output / "p13_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    return verdict


# ----------------------------------------------------------------------------
# cli
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "validate", "preregister", "list-fits", "extract-features", "preflight",
            "run-fit-shard", "check-phase1", "run-eval-shard", "adjudicate",
        ],
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", choices=["train", "test"])
    parser.add_argument("--b-in")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    args = parser.parse_args()
    proto = load_protocol(args.protocol.resolve())
    validate_protocol(proto)
    base_cfg = base_config(proto)
    e8.validate_config(base_cfg)
    output = (args.output or Path(proto["execution"]["output_root"])).resolve()
    if args.command == "validate":
        print(json.dumps({"valid": True, "protocol_sha256": e8.sha256(args.protocol.resolve())}, indent=2))
    elif args.command == "preregister":
        preregister(proto, output)
    elif args.command == "list-fits":
        print(all_fits(proto).to_csv(index=False), end="")
    elif args.command == "extract-features":
        if not args.split or not args.b_in:
            parser.error("extract-features requires --split and --b-in")
        extract_features(proto, base_cfg, output, args.split, str(args.b_in), args.device)
    elif args.command == "preflight":
        preflight(proto, base_cfg, output, args.device)
    elif args.command in {"run-fit-shard", "run-eval-shard"}:
        if args.shard_index is None or args.num_shards is None:
            parser.error(f"{args.command} requires --shard-index and --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("shard index must be in [0, num-shards)")
        if args.command == "run-fit-shard":
            run_fit_shard(proto, output, args.shard_index, args.num_shards, args.device)
        else:
            run_eval_shard(proto, base_cfg, output, args.shard_index, args.num_shards)
    elif args.command == "check-phase1":
        check_phase1(proto, output)
    elif args.command == "adjudicate":
        adjudicate(proto, base_cfg, output)


if __name__ == "__main__":
    main()
