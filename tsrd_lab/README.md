# tsrd_lab

The theory-checking library and the controlled (non-neural) experiments. See the
repository README for installation and the paper-to-code map in `docs/paper_map.md`.

## Library (`tsrd/`)

| Module | Contents |
|---|---|
| `processes.py` | AR(1), Gaussian AR(p) and seasonal AR, finite-state Markov chains, heavy-tailed (Student-t) AR(1). Each exposes its exact one-step conditional law and, for Gaussian processes, the exact predictive-information curve (Levinson–Durbin). |
| `tokenizers.py` | Uniform, quantile, √f-companding, and power-companding binners; digit and patch-mean tokenizers. |
| `metrics.py` | Exact 1-D Wasserstein-1 distance of a discrete forecast to an analytic conditional law; discrete CRPS; vocabulary utilization. |
| `estimators.py` | Count-based conditional estimator with back-off (the achievable estimator of the theory). |
| `theory.py` | Theorem quantities as functions: distortion terms, the occupancy functional Ψ_n and its cross-fitted estimator, exact token-transition tables of AR(1)/AR(2), truncation radius, companding density, minimax lower bound. |
| `model_torch.py` | Optional small decoder, LSTM, and selective-SSM sequence models (imports torch lazily). |
| `runner.py`, `sweep.py` | Single-setting pipeline and grid driver used by early sweeps. |
| `data_utils.py` | Loaders for the benchmark CSV files (paths set by `tools/configure_paths.py`). |

`theory.py` predates the published form of the theory: the helpers `optimal_vocab` and
`predicted_scaling_exponent` and some docstrings use an early full-support
parameterization. They are not used by the experiments behind the paper.

## Experiments (`experiments/`)

- `run_layer1.py`: analytic self-check (no data, no GPU).
- `run_*.py`: experiment drivers; each takes a protocol from `configs/` and commands such
  as `validate`, `smoke`, `run` (see `--help`).
- `analyze_*.py`: summaries of a finished run.
- `rebuild_*.py`, `build_*.py`, `make_*.py`: table and figure builders that read the
  result files under `results/` and write to `artifacts/`.
- `test_*.py`: unit tests (`pytest tsrd_lab/experiments`).
