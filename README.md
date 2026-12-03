# The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization

Code, experiment protocols, and result artifacts for the AAAI 2027 paper

> Lining Hu, Ting Liu, Yuzhuo Fu. *The Price of a Vocabulary: Finite-Sample Laws for
> Time-Series Tokenization.* AAAI 2027.
> Extended version with all appendices: arXiv link to be added.

Tokenized time-series foundation models quantize continuous values into a finite
vocabulary. The paper gives a finite-sample Wasserstein risk theory for how large that
vocabulary should be, separately for the input side (how finely history is read) and the
output side (how finely forecasts are stated), and tests the resulting laws on synthetic
processes, on trained encoder-decoder and decoder-only forecasters, and on nine
pretrained models.

This repository lets you

1. run the analytic self-check of the theory (CPU, about 15 seconds);
2. rebuild every data table and figure of the paper from the result files shipped here
   (CPU, minutes);
3. rerun the experiments themselves (CPU for the controlled experiments, one 24 GB GPU
   for the neural ones).

Section [What reproduces exactly](#what-reproduces-exactly) states which outputs we
checked byte-for-byte or pixel-for-pixel against the published paper.

## Repository layout

```
tsrd_lab/                theory checks and controlled experiments (no deep learning)
  tsrd/                  library: processes with exact conditional laws, tokenizers,
                         W1/CRPS metrics, count estimator, theorem constants
  experiments/           run_* experiment drivers, analyze_* summaries,
                         rebuild_* / build_* / make_* table and figure builders, tests
  configs/               experiment protocols (YAML)
chronos_integration/     neural experiments: protocols (*.yaml), runners (run_*.py),
                         analyses, and tests
paper_figs/              plotting scripts for Figures 2-3 and the evidence-summary figure
artifacts/               reference outputs of the table and figure builders
results/                 result files of the original runs, one directory per
                         experiment: run manifests, verdicts, summary and per-run tables
envs/                    exact package versions of the environments the runs used
tools/                   data preparation, local path configuration, provenance
PROVENANCE.csv           original and released SHA-256 of every exported file
docs/paper_map.md        paper item -> script -> protocol -> result file, for every
                         table, figure, and numerical claim
```

## 1. Analytic self-check

```bash
conda create -n tsrd python=3.11 -y && conda activate tsrd
pip install -r envs/core.txt
python tsrd_lab/experiments/run_layer1.py
```

The script checks the theorem constants against processes whose conditional laws are
known exactly (structural zeros of the predictive-information curve, the √f companding
density, the 1/B truncation tail, the occupancy functional and its cross-fitted
estimator). It needs no data and no GPU, and ends with `ALL LAYER-1 TESTS PASSED`.

The test suites (run from the repository root; `pytest.ini` puts it on the import path):

```bash
pytest tsrd_lab/experiments    # 19 tests; 2 need torch and are skipped in envs/core.txt
pytest chronos_integration     # 180 tests; needs envs/neural.txt, the data and path
                               # configuration of Section 3, and the chronos-t5-tiny checkpoint
```

## 2. Rebuild the paper's tables and figures

All builders read the result files under `results/` and need no data and no GPU.

```bash
pip install -r envs/core.txt
E=tsrd_lab/experiments

python $E/build_table1.py     > artifacts/camera_ready/TABLE_P18_DUALGRID.tex       # Table 1
python $E/build_table_s_fixed_contrasts.py > artifacts/camera_ready/TABLE_S_FIXED_CONTRASTS.tex  # App. H.1
python $E/rebuild_b1_b3_assets.py      # App. E: occupancy, selector, heavy-tail tables
python $E/rebuild_b5_b6_assets.py             # App. E: dual-grid and fold tables (*)
python $E/make_b5_main_figure.py && python $E/make_b5_split_figures.py   # App. E figures
python $E/rebuild_supplement_tables.py     # App. D summary table
python $E/build_p14_t5_tolerance_table.py     # App. F, Chronos-T5 tolerance table
python $E/build_p15h96_metric_table.py        # App. F, point-metric table
python $E/build_p14_p19_tables.py         # App. F, generated part (see below)
```

Outputs overwrite the committed reference copies under `artifacts/`, so
`git status artifacts` lists anything that did not reproduce byte for byte (we see no
changes). `build_p14_p19_tables.py` writes
`artifacts/supplement/p14_p19_tables.generated.tex`, which is not committed: the
paper's version of that section was edited by hand (see below).

(*) `rebuild_b5_b6_assets.py` also reads `b6_real_psi.csv` (234 MB), which is too large
for the repository; see [Files not in the repository](#files-not-in-the-repository).

Figure 3 was drawn in the core environment; Figure 2 and the evidence-summary figure
(App. H.1) in a separate plotting environment (Python 3.12, matplotlib 3.11.2):

```bash
python paper_figs/make_figure3.py       # Figure 3 (envs/core.txt)

conda create -n tsrd-figures python=3.12 -y && conda activate tsrd-figures
pip install -r envs/figures.txt
python paper_figs/make_figure2.py      # Figure 2
python paper_figs/make_evidence_summary.py  # evidence-summary figure
for f in figure2 figure3 evidence_summary; do
  python tools/compare_figures.py paper_figs/out/$f.pdf artifacts/camera_ready/$f.pdf
done
```

They are written to `paper_figs/out/`; `artifacts/camera_ready/` holds the versions used
in the paper. `tools/compare_figures.py` renders both with poppler's `pdftoppm` and
compares pixels (PDF bytes differ even between identical renderings). Figure 1 is a
hand-drawn schematic and is not generated by code.

## 3. Rerun the experiments

### Data

The experiments use eight public benchmark series: ETTh1, ETTh2, ETTm1, ETTm2,
Electricity, Traffic, Weather, and Exchange-rate. Two directories are needed, because the
neural and the count-estimator experiments read different releases of Electricity and
Exchange-rate:

| Directory | Read by | Contents |
|---|---|---|
| data root | `chronos_integration/` | ETT files from the ETDataset repository; Electricity and Exchange-rate converted from the `multivariate-time-series-data` release (header `col_0, col_1, ...`); Traffic and Weather from the Time-Series-Library bundle |
| LTSF data root | `tsrd_lab/` | ETTh1, ETTh2, Electricity, Traffic, Weather, and `exchange_rate/exchange_rate.csv` from the Time-Series-Library bundle (with a `date` column) |

`tools/prepare_data.py` downloads the ETT files and the two `.txt.gz` files from GitHub,
converts the latter exactly as the original runs did, copies the remaining files from
the Time-Series-Library dataset bundle, and checks every file against the SHA-256 the
runs recorded. Download the bundle by hand from the link in the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) README and unpack it
first.

```bash
python tools/prepare_data.py --data-root data/raw --ltsf-data-root data/ltsf \
    --tslib-dir /path/to/Time-Series-Library/dataset
```

It ends with `all files match the original runs`. The data are not redistributed here;
each dataset is subject to the terms of its original source.

### Point the protocols at your machine

The protocols record where the original runs read data and wrote outputs; in this
repository those locations are placeholders (`/PATH/TO/DATA`, `/PATH/TO/LTSF_DATA`,
`/PATH/TO/WORKSPACE`, `/PATH/TO/BENCHMARKS`, `/PATH/TO/HF_CACHE`). Many protocols also
pin the SHA-256 of the protocols and runners they build on, and the runners refuse to
start when a pin does not match. `tools/configure_paths.py` replaces the placeholders
and refreshes the pins in dependency order:

```bash
python tools/configure_paths.py set --data-root data/raw --ltsf-data-root data/ltsf \
    --workspace runs/
python tools/configure_paths.py check      # 0 stale pins
```

Run outputs are written under the workspace directory (`runs/` is git-ignored); use an
empty directory. `set` replaces each placeholder once; to point the protocols elsewhere
later, start again from a clean checkout (`git checkout -- .`). If you edit a protocol
or a runner afterwards, run `python tools/configure_paths.py repin`.

Several runners write the current git commit into their manifests and stop if there is
none, so run them from a git checkout and commit the configured files first; the
recorded commit then matches the code that ran:

```bash
git add -u && git commit -m "Local data and output paths"
```

### Controlled experiments (CPU)

Drivers in `tsrd_lab/experiments/` take a protocol and a command, e.g.

```bash
python tsrd_lab/experiments/run_b5_dual_grid.py validate
python tsrd_lab/experiments/run_b5_dual_grid.py audit      # numerical audit and calibration cache, ~4 min
python tsrd_lab/experiments/run_b5_dual_grid.py smoke      # 4 cells, seconds
python tsrd_lab/experiments/run_b5_dual_grid.py run --workers 16
```

`python <driver> --help` lists the commands of each driver; `docs/paper_map.md` gives
the driver and protocol behind each result.

### Neural experiments (GPU)

Install `envs/neural.txt` (PyTorch 2.6 with CUDA 12.4, transformers 4.52.2,
chronos-forecasting 2.2.2) into a new Python 3.11 environment. The protocols load
checkpoints from the local HuggingFace cache only (`local_files_only: true`), so
download them first:

```bash
huggingface-cli download amazon/chronos-t5-tiny    # trained-from-scratch experiments, tests
# pretrained-model experiments additionally use:
#   amazon/chronos-t5-{small,base,large}, amazon/chronos-bolt-{small,base}, amazon/chronos-2,
#   google/timesfm-2.0-500m-pytorch, Salesforce/moirai-1.1-R-large
```

The TimesFM and Moirai arms load their models in-process and need their own
environments: run `run_p19_external.py run --only-model timesfm_2_0_500m` with the
interpreter of `envs/timesfm.txt`, and `--only-model moirai_1_1_R_large` with that of
`envs/moirai.txt`. The GIFT-Eval protocol runs in `envs/gift_eval.txt`. The
`python_env` fields in the protocols record which interpreter the original runs used.

The runners share one command sequence. For the dual-grid factorial on ETTh1:

```bash
R=chronos_integration/run_p18_factorial.py
python $R validate                 # protocol and pinned hashes are consistent
python $R preregister              # write the task queue and manifest before any training
python $R list-queue | head        # CSV, one row per (output vocab, input vocab, seed)
python $R run-job --job-id <job_id> --device cuda      # one job, ~75 s on an RTX 3090
python $R run-shard --shard-index 0 --num-shards 1 --device cuda   # all jobs
python $R adjudicate               # summary tables and the pass/fail decision
```

All neural runs in the paper used one RTX 3090 (24 GB) per job. A single job reproduces
a per-seed result; the shipped summaries are medians over seeds and channels, so
compare after `run-shard` and `adjudicate`.

## What reproduces exactly

Checked in December 2026 by rebuilding from this repository in a fresh checkout. Table
checks compare against the LaTeX of the paper, ignoring `%` comment lines (they name the
generating script and source file):

| Output | Check | Result |
|---|---|---|
| Table 1; App. H.1 table of 48 contrasts | text comparison with the paper's LaTeX | identical |
| App. D summary table; App. E tables of occupancy, selector regret, heavy tails; App. F Chronos-T5 tolerance and point-metric tables | same | identical |
| App. E dual-grid and fold tables | same; needs `b6_real_psi.csv` (see below) | identical |
| The five dual-grid figures of App. E; Figure 3 | page rendered at 100 dpi, pixel comparison | identical with `envs/core.txt` (with matplotlib 3.11.2, Figure 3 differs in layout) |
| Figure 2; evidence-summary figure | same | identical with `envs/figures.txt` (with matplotlib 3.9.2 the values are the same, tick placement and label weight differ) |
| Analytic self-check, both test suites | run | all pass |

Tables that were typed into the paper from result files rather than generated, with
their sources:

| Paper item | Source file |
|---|---|
| Table 2 (dense supervision) and the App. F masking table | `results/p20_masking/p20_deltaS_bootstrap.csv`, `p20_per_cell_summary.csv` |
| App. H.2 far-mass table | `results/alpha_diag/summary/slopes.json`, `alpha_hat.csv` |
| App. H.3 data-scale table | `results/p16_vocab_n/p16_verdict.json`, `p16_channel_deltas.csv` |
| App. E tied-diagonal extension table | `results/b5_tied_ext/b5_tied_ext_summary.csv` |
| App. D output-head curve table | `results/e4_ext_scale/grid_curve.csv` |

The App. F section was generated by `build_p14_p19_tables.py` and then edited by
hand for layout and rounding; the script reproduces its dual-grid surfaces, replication,
rollout, and tolerance tables, and writes them to
`artifacts/supplement/p14_p19_tables.generated.tex`.

## Result artifacts

`results/` holds what the original runs wrote, one directory per experiment:

- **Run manifests** (`*manifest*.json|yaml`): package versions, code commit, protocol
  hash, seeds, task counts, and expected row counts.
- **Verdict files** (`*verdict*.json`): the automated decision of an experiment against
  the criterion fixed in its protocol before it ran.
- **Summary and per-run tables** (`*.csv`, `*.json`): the numbers the paper reports and
  the per-run values they are computed from.

Run manifests record SHA-256 values of the files as they were at run time.
`PROVENANCE.csv` lists, for every file, its hash at the time of the runs and its hash
here, so a hash in a manifest can be matched to a file in this repository. The code
commits that manifests record refer to the private development repository, from which
this repository was exported (see Notes).

The appendix refers to results by short labels. Their directories:

| Label in the appendix | Directory under `results/` |
|---|---|
| `p11` | `e1a_tightness` |
| `p7a`, `p7b` | `e3_output_vocab` |
| `p8` | `e4_output_heads` |
| `p8-ext` | `e4_ext_scale` |
| `e4_supplement` | `e4_supplement` |
| `e5_e11_tokenscore` | `e5_e11_tokenscore` |
| `e8_stage3` | `e8_stage3` (earlier stages in `e8_chronos`) |
| `e8_ext_family`, `p12` | `e8_ext_family` |
| `p14a`, `p14b` | `p14_input_tolerance`, `p14_ext_large` |
| `b1a`, `b1b` | `b1` |
| `b2`, `b2_posthoc_audits`, `b3`, `b5`, `b6` | directory of the same name |

The remaining directories hold the experiments behind the main text and Appendices F-H
(`p15_*` to `p20_*`, `alpha_diag`, `table1_tests`); `docs/paper_map.md` lists which
paper item each one supports.

Words used in protocols and result files:

- *preregister*: write the full task list and the protocol hash before any training.
- *frozen*: fixed before the runs and pinned by its hash. Fields such as
  `frozen_verdicts_untouched` or `base_files_must_not_be_modified` record that a later
  experiment reused earlier code or results without changing them.
- *signal*: the number of the prediction an experiment tests (see the identifier table
  in `docs/paper_map.md`).
- *verdict*, *adjudicate*: the automated pass/fail decision against the criterion in the
  protocol; *descriptive* experiments have no such criterion.
- *stage*: the sequential steps of the vocabulary-surgery experiment; the stage-2
  amendment (`e8_stage2_amendment.yaml`) added, after stage 1, a fixed comparison of
  V = 256 against V = 4096 to the surgery arm.
- *gate*: a condition that must hold before a secondary analysis is read;
  *follow-up trigger* (`followup_trigger_*`, b5 and b6): a condition fixed in the
  protocol that would have called for a larger follow-up run. For b5, every
  near-optimal (B_in, B_out) pair has B_in > B_out on at least two processes; for b6, at
  least two datasets meet all three fold-sensitivity conditions. Neither was met.
- *est_W1*: the Wasserstein-1 risk estimated against the analytic conditional law;
  *TokenScore*: the calibrated vocabulary selector of Sec. 4.1.
- Theorem numbers with an `S` (Lemma S5, Theorem S11, ...) refer to the supplementary
  material of the extended version.

## Files not in the repository

| File | Size | Needed by | SHA-256 |
|---|---|---|---|
| `results/b6/b6_real_psi.csv` | 234 MB | `rebuild_b5_b6_assets.py`, `analyze_b6_fold_sensitivity.py` | `0f8e3c7838355792c98f22f032da8c954b5730d44d682c73f737f1e16d6598e2` |
| per-window metrics of the TimesFM/Moirai and Chronos-Bolt/Chronos-2 tolerance runs | 284 MB, 272 MB | re-analysis only; Figure 3 reads the per-dataset curves, which are included | — |
| trained weights and per-task outputs of the neural runs | — | `analyze_table1_tests.py`, `analyze_alpha_diag.py` (recomputing from scratch) | — |

`b6_real_psi.csv` will be attached to the GitHub release of this repository. Its row
count and content hashes are also recorded in
`results/b6/b6_manifest.json`.

## Notes

- `tsrd_lab/tsrd/theory.py` was written before the theory reached its published form.
  A few docstrings and the helpers `optimal_vocab` and `predicted_scaling_exponent` use
  an early full-support parameterization; they are kept for the self-check and are not
  used by the experiments behind the paper. The published law is stated in terms of the
  occupancy dimension (paper, Corollary 6).
- Protocols, runners, and run records are the versions that produced the paper's
  results. For this release, machine-specific paths were replaced by placeholders,
  directories and files were given descriptive names, comments were rewritten for
  outside readers, and fields that pointed to unreleased planning notes were removed;
  the hash pins were refreshed to match. Code logic and numerical settings are
  unchanged. `PROVENANCE.csv` gives the original hash of every file.

## Citation

```bibtex
@inproceedings{hu2027price,
  title     = {The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization},
  author    = {Hu, Lining and Liu, Ting and Fu, Yuzhuo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`). Datasets and pretrained
checkpoints are not included and remain under their original licenses.
