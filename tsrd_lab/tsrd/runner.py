"""
Single-run harness: the atom that every sweep iterates.

run_single(cfg) does the full pipeline for ONE (process, tokenizer, model, n) point:
    1. sample train + eval sequences from the process
    2. fit the tokenizer on train (calibrate scale + bin edges)
    3. fit the model (CountEstimator by default; TorchGPT if cfg.model.kind=="gpt")
    4. on the eval sequence, for each step produce the dequantized predictive
       distribution and score it against the TRUE conditional law (W1) and the
       realized value (CRPS); also record token utilization
    5. also compute the sandwich edges + theory terms for the same setting

Returns a flat dict (one row of the results dataframe).
"""
from __future__ import annotations
import numpy as np

from .processes import build_process
from .tokenizers import (build_tokenizer, CompandingBinner, PowerCompandingBinner,
                         DigitTokenizer, PatchMeanTokenizer, fit_scale)
from .estimators import CountEstimator
from . import metrics, theory


def _scaled_pdf_factory(process, scale):
    """marginal pdf in SCALED coordinates: f_s(u) = scale * f(scale*u)."""
    def f_s(u):
        u = np.atleast_1d(u)
        return scale * np.asarray(process.stationary_pdf(scale * u), float)
    return f_s


def _eval_predictions(centers, prob_matrix, contexts_values, target_values_raw,
                      process, scale, max_eval=4000):
    """Score a categorical forecast against the TRUE one-step conditional.
    `target_values_raw` MUST be the realized continuous values x_{t+1} (raw units),
    NOT token ids — CRPS measures distance from the forecast to the actual value."""
    centers_raw = centers * scale
    N = min(len(prob_matrix), max_eval)
    sel = np.linspace(0, len(prob_matrix) - 1, N).astype(int)
    w1s = np.empty(N)
    floors = np.empty(N)
    for i, j in enumerate(sel):
        cond = process.true_conditional(contexts_values[j])
        if cond.is_continuous:
            w1s[i] = metrics.w1_discrete_vs_analytic(centers_raw, prob_matrix[j], cond)
        else:
            w1s[i] = metrics.w1_discrete_vs_discrete(
                centers_raw, prob_matrix[j], cond.support, cond.probs)
        # representation floor: W1 of the nearest-center (Voronoi) pushforward of the
        # TRUE conditional onto these centers — a valid lower bound on w1s[i] (the
        # model's masses are one feasible assignment; nearest-center is W1-optimal).
        floors[i] = metrics.representation_floor(centers_raw, cond)
    crps = metrics.crps_mean(centers_raw, prob_matrix[sel], target_values_raw[sel])
    return float(np.mean(w1s)), float(crps), float(np.mean(floors))


def run_single(cfg: dict, rng=None):
    rng = rng or np.random.default_rng(cfg.get("seed", 0))
    proc = build_process(cfg["process"])
    n = int(cfg["n"])
    n_eval = int(cfg.get("n_eval", 5000))
    k = cfg.get("order", proc.order)

    x_train = proc.sample(n, rng)
    x_eval = proc.sample(n_eval, rng)

    # ----- tokenizer (companding needs the scaled marginal pdf) -----
    tok_spec = dict(cfg["tokenizer"])
    use_analytic = tok_spec.pop("analytic_pdf", False)   # hook: fit companding from analytic density
    tok = build_tokenizer(tok_spec)
    if isinstance(tok, (CompandingBinner, PowerCompandingBinner)):
        pdf_s = None
        if use_analytic:
            s0 = fit_scale(x_train, tok.scale_method)
            pdf_s = lambda u: s0 * np.asarray(proc.stationary_pdf(s0 * np.atleast_1d(u)), float)
        tok.fit(x_train, pdf_scaled=pdf_s)   # pdf_s=None -> KDE on the sample (default)
    else:
        tok.fit(x_train)
    scale = getattr(tok, "scale", 1.0)
    B = getattr(tok, "B", None)

    row = {
        "process": cfg["process"]["kind"], "tokenizer": tok_spec["kind"],
        "n": n, "k": k, "B": B, "R": getattr(tok, "R", None),
        "seed": cfg.get("seed", 0), "scale": scale,
    }
    # record swept scalar process params (df, phi, ...) so analyses can group by them
    for pk, pv in cfg["process"].items():
        if pk != "kind" and np.isscalar(pv):
            row[pk] = pv
    # record swept scalar tokenizer params (alpha, ...) so analyses can group by them
    for tk, tv in tok_spec.items():
        if tk not in ("kind", "B", "R") and np.isscalar(tv):
            row[f"tok_{tk}"] = tv

    # ----- digit / patch cost bookkeeping for the budget-allocation analysis -----
    row["cost_per_value"] = getattr(tok, "cost_per_value", 1)

    # ----- encode -----
    if isinstance(tok, DigitTokenizer):
        # effective-cell path: treat the digit string as a fine scalar grid
        z_train = tok.encode_effective(x_train)
        z_eval = tok.encode_effective(x_eval)
        centers = (np.arange(tok._levels) / (tok._levels - 1) * 2 * tok.R - tok.R)
        B_eff = tok._levels
        row["B"] = B_eff
        contexts = [x_eval[t - k:t] for t in range(k, len(x_eval))]
        est = CountEstimator(B_eff, order=k, alpha=cfg.get("alpha", 1.0)).fit(z_train)
        P, targets = est.predict_proba(z_eval)
        w1, crps, _ = _eval_predictions(centers, P, contexts, x_eval[k:], proc, scale)
        row.update(util=metrics.token_utilization(z_eval, B_eff),
                   w1=w1, crps=crps, n_ctx=est.n_visited_contexts(),
                   delta=tok.delta)
        return row

    if isinstance(tok, PatchMeanTokenizer):
        z_train = tok.encode(x_train)
        z_eval = tok.encode(x_eval)
        centers = tok.centers
        # patch path: context/target alignment is in patch space (coarse-and-long)
        est = CountEstimator(B, order=k, alpha=cfg.get("alpha", 1.0)).fit(z_train)
        P, targets = est.predict_proba(z_eval)
        # crude value contexts for true-conditional scoring (use patch-mean history)
        xp = tok._patch_means(x_eval)
        contexts = [xp[t - k:t] for t in range(k, len(xp))]
        w1, crps, _ = _eval_predictions(centers, P, contexts, xp[k:], proc, scale)
        row.update(util=metrics.token_utilization(z_eval, B), w1=w1, crps=crps,
                   n_ctx=est.n_visited_contexts())
        return row

    # ----- standard scalar binner path -----
    z_train = tok.encode(x_train)
    z_eval = tok.encode(x_eval)
    centers = tok.centers
    contexts = [x_eval[t - k:t] for t in range(k, len(x_eval))]

    model_kind = cfg.get("model", {}).get("kind", "count")
    if model_kind == "count":
        est = CountEstimator(B, order=k, alpha=cfg.get("alpha", 1.0)).fit(z_train)
        P, targets = est.predict_proba(z_eval)
        n_ctx = est.n_visited_contexts()
    elif model_kind == "gpt":
        from .model_torch import TorchGPT       # lazy import (torch optional)
        model_args = dict(cfg["model"].get("args", {}))
        model_args.pop("seed", None)
        model_args.setdefault("ctx_len", k)
        gpt = TorchGPT(B=B, seed=cfg.get("seed", 0), **model_args)
        gpt.fit(z_train)
        P, targets = gpt.predict_proba(z_eval, order=k)
        n_ctx = None
        row.update(n_params=gpt.n_params,
                   ctx_len=gpt.cfg["ctx_len"],
                   n_layers=gpt.cfg["n_layers"],
                   d_model=gpt.cfg["d_model"],
                   steps=gpt.cfg["steps"],
                   train_ce=gpt.train_ce,
                   device=gpt.device,
                   torch_seed=gpt.cfg["seed"],
                   init_fingerprint=gpt.init_fingerprint,
                   checkpoint=None)
    elif model_kind == "lstm":
        from .model_torch import TorchLSTM      # lazy import (torch optional)
        model_args = dict(cfg["model"].get("args", {}))
        model_args.pop("seed", None)
        model_args.setdefault("ctx_len", k)
        lstm = TorchLSTM(B=B, seed=cfg.get("seed", 0), **model_args)
        lstm.fit(z_train)
        P, targets = lstm.predict_proba(z_eval, order=k)
        n_ctx = None
        row.update(n_params=lstm.n_params,
                   ctx_len=lstm.cfg["ctx_len"],
                   n_layers=lstm.cfg["n_layers"],
                   d_model=lstm.cfg["d_model"],
                   steps=lstm.cfg["steps"],
                   train_ce=lstm.train_ce,
                   device=lstm.device,
                   torch_seed=lstm.cfg["seed"],
                   init_fingerprint=lstm.init_fingerprint,
                   checkpoint=None)
    elif model_kind == "ssm":
        from .model_torch import TorchSelectiveSSM  # lazy import (torch optional)
        model_args = dict(cfg["model"].get("args", {}))
        model_args.pop("seed", None)
        model_args.setdefault("ctx_len", k)
        ssm = TorchSelectiveSSM(B=B, seed=cfg.get("seed", 0), **model_args)
        ssm.fit(z_train)
        P, targets = ssm.predict_proba(z_eval, order=k)
        n_ctx = None
        row.update(n_params=ssm.n_params,
                   ctx_len=ssm.cfg["ctx_len"],
                   n_layers=ssm.cfg["n_layers"],
                   d_model=ssm.cfg["d_model"],
                   steps=ssm.cfg["steps"],
                   train_ce=ssm.train_ce,
                   device=ssm.device,
                   torch_seed=ssm.cfg["seed"],
                   init_fingerprint=ssm.init_fingerprint,
                   checkpoint=None)
    else:
        raise ValueError(model_kind)

    if len(P) != len(contexts) or len(targets) != len(contexts):
        raise RuntimeError(
            f"prediction alignment mismatch: len(P)={len(P)}, "
            f"len(targets)={len(targets)}, len(contexts)={len(contexts)}"
        )
    if not np.array_equal(np.asarray(targets, np.int64), z_eval[k:]):
        raise RuntimeError("prediction targets are not aligned to z_eval[k:]")
    if model_kind in ("gpt", "lstm", "ssm"):
        p_true = np.clip(P[np.arange(len(targets)), np.asarray(targets, np.int64)],
                         1e-12, 1.0)
        row["val_ce"] = float(-np.mean(np.log(p_true)))

    w1, crps, repr_floor = _eval_predictions(centers, P, contexts, x_eval[k:], proc, scale)

    # ----- theory terms + sandwich edges for this setting -----
    f_s = _scaled_pdf_factory(proc, scale)
    qd = theory.quantization_distortion(tok, f_s) * scale        # raw units
    est_up = theory.estimation_term(B, n, k, R=getattr(tok, "R", 1.0) * scale)
    # Sandwich LOWER edge = representation floor (exact per-conditional fixed-support
    # W1 projection; a valid lower bound on w1). The old minimax_lower placeholder
    # (const*R*sqrt(B^{k+1}/n)) is kept for reference only — it is NOT a valid lower
    # bound (it exceeds the achievable count W1 at large B).
    lb_legacy = theory.minimax_lower_bound(B, n, k, R=getattr(tok, "R", 1.0) * scale)

    row.update(
        util=metrics.token_utilization(z_eval, B),
        w1=w1, crps=crps, n_ctx=n_ctx,
        theory_quant_distortion=qd,
        theory_estimation_upper=est_up,
        theory_total_upper=qd + est_up,
        repr_floor=repr_floor,
        minimax_lower=repr_floor,          # sandwich lower edge now = representation floor
        minimax_lower_legacy=lb_legacy,    # deprecated placeholder, kept for reference
        model=model_kind,
    )
    return row
