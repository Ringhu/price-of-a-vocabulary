"""P18 occupancy diagnostic (descriptive).

Computes unigram token-occupancy statistics of the P18 ETTh1 training pool
under the exact P18 quantizer, for both the input segment (V_in sweep) and
the output segment (V_out sweep):

  - visited bins / visited fraction
  - K_half = (sum_z sqrt(pi_z))^2            (occupancy mass measure)
  - psi_pool = sum_z pi_z (N_z + 1)^{-1/2}   (realized occupancy functional
                                              at the full-pool counts)
  - envelope_at_n_train = min(1, sqrt(K_half / (n_train + 1)))

No judgment line. Purpose: distinguish "neural smoothing" vs "occupancy
saturation" explanations for the zero input-side effect observed in P18.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_p18_factorial as p18

HERE = Path(__file__).resolve().parent
OUTPUT = Path("/PATH/TO/WORKSPACE/p18_factorial")

V_GRID = [256, 1024, 4096]
TRAIN_STEPS = 1200
BATCH_SIZE = 32
CONTEXT_LENGTH = 128


def occupancy_stats(counts: np.ndarray, n_train_tokens: int) -> dict:
    n_pool = int(counts.sum())
    pi = counts / n_pool
    visited = int((counts > 0).sum())
    k_half = float(np.sqrt(pi).sum() ** 2)
    psi_pool = float(np.sum(pi * (counts + 1.0) ** -0.5))
    envelope = float(min(1.0, np.sqrt(k_half / (n_train_tokens + 1.0))))
    return {
        "n_pool_tokens": n_pool,
        "n_train_tokens": int(n_train_tokens),
        "visited_bins": visited,
        "visited_fraction": visited / len(counts),
        "K_half": k_half,
        "K_half_over_B": k_half / len(counts),
        "psi_pool_realized": psi_pool,
        "envelope_at_n_train": envelope,
    }


def main() -> None:
    proto = p18.load_protocol(HERE / "p18_factorial.yaml")
    base_cfg = p18.build_e8_compatible_base_cfg(proto)
    contexts, targets, _ = p18.make_all_training_windows(proto, base_cfg)
    ctx = torch.as_tensor(contexts, dtype=torch.float32)
    tgt = torch.as_tensor(targets, dtype=torch.float32)
    rows = []
    for V in V_GRID:
        B = p18.V_to_B(V)
        tok = p18.DualVocabTokenizer(B_in=B, B_out=B)
        ids, mask, scale = tok.context_input_transform(ctx)
        in_bins = (ids[mask] - tok.in_start).numpy()
        counts_in = np.bincount(in_bins, minlength=B).astype(np.float64)
        row = {"side": "input", "V": V, "B": B}
        row.update(occupancy_stats(counts_in, TRAIN_STEPS * BATCH_SIZE * CONTEXT_LENGTH))
        rows.append(row)

        label_ids, label_mask = tok.label_input_transform(tgt, scale)
        out_bins = (label_ids[label_mask] - tok.out_start).numpy()
        counts_out = np.bincount(out_bins, minlength=B).astype(np.float64)
        row = {"side": "output", "V": V, "B": B}
        row.update(occupancy_stats(counts_out, TRAIN_STEPS * BATCH_SIZE))
        rows.append(row)

    frame = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT / "occupancy_diagnostic.csv"
    frame.to_csv(out_path, index=False)
    print(json.dumps({"event": "occupancy_diagnostic_done", "rows": len(frame), "path": str(out_path)}))
    pd.set_option("display.width", 220)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
