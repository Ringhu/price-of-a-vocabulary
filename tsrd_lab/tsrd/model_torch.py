"""
Optional neural backends for the Layer-2 sandwich sweep.

Each model mirrors estimators.CountEstimator:
    fit(token_ids)
    predict_proba(token_ids, order=k) -> (P, targets)

The alignment requirement is strict: P[j] is the one-step predictive distribution
for target token z[k+j], and targets == token_ids[k:].  Neural models may use at
most ctx_len preceding tokens, but they must still return rows indexed from k.
"""
from __future__ import annotations

import math

import numpy as np


def _require_torch():
    try:
        import torch  # noqa
        return torch
    except ImportError as e:
        raise ImportError(
            "model_torch needs PyTorch. Install with `pip install torch`. "
            "The analytic layer and count-estimator path run without it."
        ) from e


def _seed_torch(torch, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _TorchSequenceModel:
    """Shared fit/predict logic for categorical next-token neural models."""

    def __init__(self, B, d_model=128, n_layers=2, ctx_len=128,
                 dropout=0.1, lr=3e-4, batch_size=64, steps=3000, device=None,
                 seed=0, weight_decay=0.01, warmup=200,
                 lr_schedule="constant"):
        self.B = int(B)
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}")
        self.cfg = dict(d_model=int(d_model), n_layers=int(n_layers),
                        ctx_len=int(ctx_len), dropout=float(dropout),
                        lr=float(lr), batch_size=int(batch_size),
                        steps=int(steps), seed=int(seed),
                        weight_decay=float(weight_decay), warmup=int(warmup),
                        lr_schedule=str(lr_schedule))
        self.device = device
        self.model = None
        self.train_ce = np.nan
        self.init_fingerprint = np.nan
        self.n_params = 0

    def _build(self):
        raise NotImplementedError

    def _finish_build(self, torch):
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        with torch.no_grad():
            vals = []
            need = 64
            for p in self.model.parameters():
                flat = p.detach().flatten()
                if flat.numel() == 0:
                    continue
                vals.append(flat[:need].float().cpu())
                need -= min(need, flat.numel())
                if need <= 0:
                    break
            if vals:
                v = torch.cat(vals)
                w = torch.arange(1, v.numel() + 1, dtype=v.dtype)
                self.init_fingerprint = float((v * w).sum().item())
        return torch

    def _training_batch(self, torch, z, N, ctx, batch_size):
        starts = torch.randint(0, N - ctx - 1, (batch_size,), device=self.device)
        xb = torch.stack([z[s:s + ctx] for s in starts])
        yb = torch.stack([z[s + 1:s + ctx + 1] for s in starts])
        return xb, yb

    def fit(self, token_ids):
        torch = self._build()
        c = self.cfg
        z = torch.tensor(np.asarray(token_ids, np.int64), device=self.device)
        ctx = c["ctx_len"]
        if ctx < 1:
            raise ValueError("ctx_len must be >= 1 for neural sequence models")
        if len(z) <= ctx + 1:
            raise ValueError(f"need more than ctx_len+1 tokens; got {len(z)} for ctx_len={ctx}")

        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"],
                                weight_decay=c["weight_decay"])
        warmup = max(1, c["warmup"])
        steps = max(1, c["steps"])

        def lr_lambda(s):
            if s < warmup:
                return min(1.0, (s + 1) / warmup)
            if c["lr_schedule"] == "constant":
                return 1.0
            decay_steps = max(1, steps - warmup)
            progress = min(1.0, max(0.0, (s - warmup + 1) / decay_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        lossf = torch.nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(c["steps"]):
            xb, yb = self._training_batch(torch, z, len(z), ctx, c["batch_size"])
            logits = self.model(xb)
            loss = lossf(logits.reshape(-1, self.B), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            sched.step()
        self.train_ce = float(loss.detach().cpu().item())
        return self

    @np.errstate(all="ignore")
    def predict_proba(self, token_ids, order=1):
        """Return distributions aligned to z[order:].

        For target index t, the model receives the available preceding window
        z[max(0, t-ctx_len):t].  This fixes the old ctx_len alignment bug while
        preserving long-context exploratory runs when ctx_len > order.
        """
        torch = _require_torch()
        if self.model is None:
            raise RuntimeError("call fit() before predict_proba()")
        c = self.cfg
        ctx = c["ctx_len"]
        k = int(order)
        z_np = np.asarray(token_ids, np.int64)
        z = torch.tensor(z_np, device=self.device)
        self.model.eval()
        probs = []
        with torch.no_grad():
            for t in range(k, len(z)):
                start = max(0, t - ctx)
                window = z[start:t]
                if window.numel() == 0:
                    raise ValueError("neural predict_proba requires at least one context token")
                logits = self.model(window[None])[0, -1]
                probs.append(torch.softmax(logits, -1).cpu().numpy())
        return np.asarray(probs), z_np[k:]


class TorchGPT(_TorchSequenceModel):
    def __init__(self, B, d_model=128, n_layers=2, n_heads=4, ctx_len=128,
                 dropout=0.1, lr=3e-4, batch_size=64, steps=3000, device=None,
                 seed=0, weight_decay=0.01, warmup=200,
                 lr_schedule="constant"):
        super().__init__(B, d_model=d_model, n_layers=n_layers, ctx_len=ctx_len,
                         dropout=dropout, lr=lr, batch_size=batch_size,
                         steps=steps, device=device, seed=seed,
                         weight_decay=weight_decay, warmup=warmup,
                         lr_schedule=lr_schedule)
        self.cfg["n_heads"] = int(n_heads)

    def _build(self):
        torch = _require_torch()
        import torch.nn as nn

        c = self.cfg
        B = self.B

        class Block(nn.Module):
            def __init__(s):
                super().__init__()
                s.ln1 = nn.LayerNorm(c["d_model"])
                s.attn = nn.MultiheadAttention(c["d_model"], c["n_heads"],
                                               dropout=c["dropout"], batch_first=True)
                s.ln2 = nn.LayerNorm(c["d_model"])
                s.mlp = nn.Sequential(
                    nn.Linear(c["d_model"], 4 * c["d_model"]),
                    nn.GELU(),
                    nn.Linear(4 * c["d_model"], c["d_model"]),
                    nn.Dropout(c["dropout"]),
                )

            def forward(s, x, mask):
                h = s.ln1(x)
                a, _ = s.attn(h, h, h, attn_mask=mask, need_weights=False)
                x = x + a
                x = x + s.mlp(s.ln2(x))
                return x

        class GPT(nn.Module):
            def __init__(s):
                super().__init__()
                s.tok = nn.Embedding(B, c["d_model"])
                s.pos = nn.Embedding(c["ctx_len"], c["d_model"])
                s.blocks = nn.ModuleList([Block() for _ in range(c["n_layers"])])
                s.lnf = nn.LayerNorm(c["d_model"])
                s.head = nn.Linear(c["d_model"], B, bias=False)

            def forward(s, idx):
                Tn = idx.shape[1]
                if Tn > c["ctx_len"]:
                    raise ValueError(f"sequence length {Tn} exceeds ctx_len={c['ctx_len']}")
                pos = torch.arange(Tn, device=idx.device)
                x = s.tok(idx) + s.pos(pos)[None]
                mask = torch.triu(torch.full((Tn, Tn), float("-inf"),
                                             device=idx.device), diagonal=1)
                for blk in s.blocks:
                    x = blk(x, mask)
                return s.head(s.lnf(x))

        _seed_torch(torch, c["seed"])
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GPT().to(self.device)
        return self._finish_build(torch)


class TorchLSTM(_TorchSequenceModel):
    def __init__(self, B, d_model=128, hidden_size=192, n_layers=2, ctx_len=128,
                 dropout=0.1, lr=3e-4, batch_size=64, steps=3000, device=None,
                 seed=0, weight_decay=0.01, warmup=200,
                 lr_schedule="constant"):
        super().__init__(B, d_model=d_model, n_layers=n_layers, ctx_len=ctx_len,
                         dropout=dropout, lr=lr, batch_size=batch_size,
                         steps=steps, device=device, seed=seed,
                         weight_decay=weight_decay, warmup=warmup,
                         lr_schedule=lr_schedule)
        self.cfg["hidden_size"] = int(hidden_size)

    def _build(self):
        torch = _require_torch()
        import torch.nn as nn

        c = self.cfg
        B = self.B

        class LSTMModel(nn.Module):
            def __init__(s):
                super().__init__()
                s.tok = nn.Embedding(B, c["d_model"])
                s.rnn = nn.LSTM(c["d_model"], c["hidden_size"],
                                num_layers=c["n_layers"], batch_first=True,
                                dropout=c["dropout"] if c["n_layers"] > 1 else 0.0)
                s.head = nn.Linear(c["hidden_size"], B)

            def forward(s, idx):
                x = s.tok(idx)
                y, _ = s.rnn(x)
                return s.head(y)

        _seed_torch(torch, c["seed"])
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMModel().to(self.device)
        return self._finish_build(torch)


class TorchSelectiveSSM(_TorchSequenceModel):
    def __init__(self, B, d_model=128, d_state=4, n_layers=2, ctx_len=128,
                 dropout=0.1, lr=3e-4, batch_size=64, steps=3000, device=None,
                 seed=0, weight_decay=0.01, warmup=200,
                 lr_schedule="constant"):
        super().__init__(B, d_model=d_model, n_layers=n_layers, ctx_len=ctx_len,
                         dropout=dropout, lr=lr, batch_size=batch_size,
                         steps=steps, device=device, seed=seed,
                         weight_decay=weight_decay, warmup=warmup,
                         lr_schedule=lr_schedule)
        self.cfg["d_state"] = int(d_state)

    def _build(self):
        torch = _require_torch()
        import torch.nn as nn
        import torch.nn.functional as F

        c = self.cfg
        B = self.B

        class SelectiveSSMBlock(nn.Module):
            def __init__(s):
                super().__init__()
                d = c["d_model"]
                st = c["d_state"]
                s.norm = nn.LayerNorm(d)
                s.u_proj = nn.Linear(d, d)
                s.delta_proj = nn.Linear(d, d)
                s.param_proj = nn.Linear(d, 3 * d * st)
                s.gate_proj = nn.Linear(d, d)
                s.out_proj = nn.Linear(d, d)
                s.dropout = nn.Dropout(c["dropout"])
                s.A_base = nn.Parameter(torch.randn(d, st) * 0.02)
                s.D = nn.Parameter(torch.ones(d))

            def forward(s, x):
                h = s.norm(x)
                u = s.u_proj(h)
                delta = F.softplus(s.delta_proj(h)) + 1e-3
                raw = s.param_proj(h).view(h.shape[0], h.shape[1], 3,
                                           c["d_model"], c["d_state"])
                b_in = raw[:, :, 0]
                c_out = raw[:, :, 1]
                a_shift = raw[:, :, 2]
                gate = torch.sigmoid(s.gate_proj(h))

                state = torch.zeros(h.shape[0], c["d_model"], c["d_state"],
                                    device=x.device, dtype=x.dtype)
                ys = []
                for t in range(h.shape[1]):
                    # Input-dependent selective transition plus input-dependent B/C.
                    a_t = -F.softplus(s.A_base[None] + a_shift[:, t])
                    decay = torch.exp(torch.clamp(delta[:, t, :, None] * a_t,
                                                  min=-20.0, max=2.0))
                    state = decay * state + b_in[:, t] * u[:, t, :, None]
                    y_t = (state * c_out[:, t]).sum(-1) + s.D[None] * u[:, t]
                    ys.append(y_t)
                y = torch.stack(ys, dim=1)
                return x + s.dropout(s.out_proj(y * gate))

        class SSMModel(nn.Module):
            def __init__(s):
                super().__init__()
                s.tok = nn.Embedding(B, c["d_model"])
                s.blocks = nn.ModuleList([SelectiveSSMBlock()
                                          for _ in range(c["n_layers"])])
                s.norm = nn.LayerNorm(c["d_model"])
                s.head = nn.Linear(c["d_model"], B)

            def forward(s, idx):
                x = s.tok(idx)
                for blk in s.blocks:
                    x = blk(x)
                return s.head(s.norm(x))

        _seed_torch(torch, c["seed"])
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SSMModel().to(self.device)
        return self._finish_build(torch)
