# Paper → code → results

Every table, figure, and numerical experiment claim of the paper, with the script that
produced it, its protocol, and the result files it reads. Paths are relative to the
repository root; `CI` = `chronos_integration`, `E` = `tsrd_lab/experiments`,
`C` = `tsrd_lab/configs`, `R` = `results`.

Last column, how the item can be reproduced: *files* = rebuilt from the result files in
this repository (CPU, seconds to minutes); *CPU* = the experiment itself reruns on CPU;
*GPU* = rerunning the experiment needs a GPU.

Section, table, and figure numbers follow the camera-ready paper (main text) and the
extended version (appendices A–H).

## Main text

| Paper item | Experiment driver | Protocol | Table / figure builder | Result files | Reproduce |
|---|---|---|---|---|---|
| Figure 1 | hand-drawn schematic | — | — | — | — |
| Figure 2 (a): occupancy dimension | `E/run_b1a_occupancy.py` | `C/b1a_occupancy.yaml` | `paper_figs/make_figure2.py` | `R/b1/b1a_*` | files; CPU |
| Figure 2 (b): selection regret, 30/30 seeds, naive count up to 72% | `E/run_b1b_vocab_law.py` | `C/b1b_vocab_law.yaml` | same | `R/b1/b1b_*` | files; CPU |
| Sec. 4.1, calibrated selector: ĉ = 0.1; 107 real series, median regret 3.3% (theoretical constant ≈ 62%) | `E/run_e5_e11_tokenscore.py` (calibration), `E/run_b2_selector_regret.py` | `C/e5_e11_tokenscore.yaml`, `C/b2_selector_regret.yaml` | `E/analyze_b2.py` | `R/e5_e11_tokenscore/calibrated_c.json`, `R/b2/b2_regret_summary.csv` | files; CPU |
| Sec. 4.2, free grids beat the best tied grid by 14.8–37.5% | `E/run_b5_dual_grid.py` | `C/b5_dual_grid.yaml` | `E/analyze_b5_dual_grid.py` | `R/b5/b5_summary.csv` | files; CPU |
| Sec. 4.2, far-cell mass grows as V^0.45 | `CI/run_alpha_diag.py` | `CI/alpha_diag.yaml` | `CI/analyze_alpha_diag.py` | `R/alpha_diag/summary/slopes.json` | files; GPU |
| Table 1 (Sec. 5.1): dual-grid factorial, 3 × 3 vocabularies, 8 datasets, 2 architectures, 5 seeds | `CI/run_p18_factorial.py` (ETTh1), `CI/run_p18_ext_factorial.py` (ETTm1, Traffic), `CI/run_p18_ext2_factorial.py` (other five), `CI/run_p18_arch_decoder.py` (decoder-only) | `CI/p18_*.yaml` | contrast tests `CI/analyze_table1_tests.py`; table `E/build_table1.py` | `R/p18_*/*_per_cell_summary.csv`, `R/table1_tests/contrasts.csv`, `counts.json` | files; GPU |
| Sec. 5.2, sample-budget ledger (input 0.26–1.03% vs output 3.0–11.6% of the envelope) | `CI/p18_occupancy_diagnostic.py` | `CI/p18_factorial.yaml` | `E/build_p14_p19_tables.py` | `R/p18_factorial/occupancy_diagnostic.csv` | files; GPU |
| Table 2 (Sec. 5.2): dense supervision | `CI/run_p20_masking.py` | `CI/p20_masking.yaml` | `CI/analyze_p20_masking.py` (table typed from its output) | `R/p20_masking/p20_deltaS_bootstrap.csv`, `p20_per_cell_summary.csv`, `p20_verdict.json` | files; GPU |
| Sec. 5.3, seven-dataset replication (1024 vs 4096) | `CI/run_p15_replication.py` | `CI/p15_replication.yaml` | `E/build_p14_p19_tables.py` | `R/p15_replication/p15_verdict.json`, `p15_cluster_deltas.csv` | files; GPU |
| Sec. 5.3, earlier ETTh1 pilot (−9.4%, [−11.5%, −6.5%]) | `CI/run_e8_ext_family.py` | `CI/e8_ext_family.yaml` | — | `R/e8_ext_family/p12_verdict.json` | files; GPU |
| Sec. 5.3, long-horizon rollout (H = 96/192/336) | `CI/run_p15_h96_ltsf.py` | `CI/p15_h96_ltsf.yaml` | `E/build_p14_p19_tables.py`, `E/build_p15h96_metric_table.py` | `R/p15_h96_ltsf/p15h96_contrast.csv` | files; GPU |
| Figure 3 (Sec. 5.4): input tolerance of nine pretrained models | `CI/run_p14_input_tolerance.py` (Chronos-T5 ×4), `CI/run_p17_crossarch.py` (Chronos-Bolt ×2, Chronos-2), `CI/run_p19_external.py` (TimesFM, Moirai) | `CI/p14_input_tolerance.yaml`, `p14_ext_large.yaml`, `p17_crossarch.yaml`, `p17_ext_boltbase.yaml`, `p19_external_arch.yaml` | `paper_figs/make_figure3.py` | `R/p14_input_tolerance/`, `p14_ext_large/`, `p17_crossarch/`, `p17_ext_boltbase/`, `p19_external/` (`*_summary_all_models.csv`, `per_dataset_curve.csv`) | files; GPU |
| Sec. 5.5, vocabulary surgery on a pretrained Chronos (median +0.011, [−0.085, +0.072]) | `CI/run_e8_chronos.py` | `CI/e8_preregistered.yaml`, `e8_stage2_amendment.yaml`, `e8_stage3.yaml` | `E/rebuild_supplement_tables.py` | `R/e8_chronos/stage2_verdict.json`, `R/e8_stage3/stage3_summary.json` | files; GPU |
| Sec. 5.5, GIFT-Eval (97 configurations) | `CI/run_e9_gift_eval.py` | `CI/e9_gift_eval.yaml` | `E/summarize_e9_gift_eval.py` | `R/e9_gift_eval/` | files; GPU |
| Sec. 5.5, proportional-odds control (slope −0.019, [−0.028, −0.010]) | `E/run_e4_ext_scale.py` | `C/e4_ext_scale.yaml` | — | `R/e4_ext_scale/exponent_summary.csv`, `verdict.json` | files; CPU |

## Appendices

| Appendix item | Experiment driver | Protocol | Table / figure builder | Result files | Reproduce |
|---|---|---|---|---|---|
| A, B, C: proofs | — | — | — | — | — |
| D, structured output heads (`e4_supplement`) | `E/run_e4_supplement.py` | `C/e4_supplement.yaml` | — | `R/e4_supplement/` | CPU |
| D, output-head scale extension and its curve table (`p8`, `p8-ext`) | `E/run_e4_output_heads.py`, `E/run_e4_ext_scale.py` | `C/e4_output_heads.yaml`, `C/e4_ext_scale.yaml` | table typed from `grid_curve.csv` | `R/e4_output_heads/`, `R/e4_ext_scale/` | CPU |
| D, selector across training fractions, 321 cells (`e5_e11_tokenscore`) | `E/run_e5_e11_tokenscore.py` | `C/e5_e11_tokenscore.yaml` | — | `R/e5_e11_tokenscore/e5_verdict.json`, `e11_result.json` | CPU |
| D, summary table of surgery and GIFT-Eval estimates (`e8_stage3`) | see Sec. 5.5 rows | | `E/rebuild_supplement_tables.py` | `R/e8_chronos/`, `R/e8_stage3/`, `R/e9_gift_eval/` | files; GPU |
| E, numerical verification of the main bound: 27,000 runs, ratios in [0.470, 0.798]; 168 output settings (labels `p11`, `p7a`, `p7b`) | `E/run_count_experiments.py` | `C/e1a_tightness.yaml`, `C/e3_output_vocab.yaml` | — | `R/e1a_tightness/verdict.json`, `R/e3_output_vocab/verdict.json`, `summary.csv` | files; CPU |
| E, occupancy geometry table and figure (`b1a`, `b1b`) | `E/run_b1a_occupancy.py`, `E/run_b1b_vocab_law.py` | `C/b1a_occupancy.yaml`, `C/b1b_vocab_law.yaml` | `E/analyze_b1.py`, `E/rebuild_b1_b3_assets.py` | `R/b1/` | files; CPU |
| E, selector regret on 107 series (`b2`) and post-hoc audits (`b2_posthoc_audits`) | `E/run_b2_selector_regret.py`, `E/run_b2_posthoc_audits.py` | `C/b2_selector_regret.yaml` | `E/analyze_b2.py`, `E/rebuild_b1_b3_assets.py` | `R/b2/`, `b2_posthoc_audits/` | files; CPU |
| E, heavy-tail companding (`b3`) | `E/run_b3_heavytail_e2e.py` | `C/b3_heavytail_e2e.yaml` | `E/analyze_b3.py`, `E/rebuild_b1_b3_assets.py` | `R/b3/` | files; CPU |
| E, dual-grid surfaces, table and four figures (`b5`) | `E/run_b5_dual_grid.py` | `C/b5_dual_grid.yaml` | `E/rebuild_b5_b6_assets.py`, `E/make_b5_main_figure.py`, `E/make_b5_split_figures.py` | `R/b5/` | files; CPU |
| E, tied-diagonal extension | `E/run_b5_tied_ext.py` | `C/b5_dual_grid.yaml` | `E/analyze_b5_tied_ext.py` (table typed from its output) | `R/b5_tied_ext/` | files; CPU |
| E, fold structure (`b6`) | `E/run_b6_fold_sensitivity.py` | `C/b6_fold_sensitivity.yaml` | `E/analyze_b6_fold_sensitivity.py`, `E/rebuild_b5_b6_assets.py` | `R/b6/` (+ `b6_real_psi.csv`, see README) | files; CPU |
| F, sample-budget ledger; full dual-grid surfaces; replication and rollout tables; tolerance tables (`p14a`, `p14b`) | see the Sec. 5 rows | | `E/build_p14_p19_tables.py`, `E/build_p14_t5_tolerance_table.py`, `E/build_p15h96_metric_table.py` | `R/` | files; GPU |
| F, dense-supervision table | `CI/run_p20_masking.py` | `CI/p20_masking.yaml` | table typed from `CI/analyze_p20_masking.py` output | `R/p20_masking/` | files; GPU |
| G: limitations | — | — | — | — | — |
| H.1, 48 fixed contrasts | `CI/analyze_table1_tests.py` | `CI/p18_*.yaml` | `E/build_table_s_fixed_contrasts.py` | `R/table1_tests/` | files; GPU |
| H.1, evidence-summary figure | — | — | `paper_figs/make_evidence_summary.py` | `R/p15_replication/`, `R/e8_ext_family/`, `R/p15_h96_ltsf/`, `R/p20_masking/`, `artifacts/camera_ready/TABLE_P18_DUALGRID.tex` | files |
| H.2, residual prior mass in trained heads | `CI/run_alpha_diag.py` | `CI/alpha_diag.yaml` | `CI/analyze_alpha_diag.py` (table typed from `slopes.json`) | `R/alpha_diag/summary/` | files; GPU |
| H.3, data-scale control | `CI/run_p16_vocab_n.py` | `CI/p16_vocab_n.yaml` | table typed from the verdict file | `R/p16_vocab_n/` | files; GPU |

## Experiment identifiers

File names, protocols, and result files name experiments by short identifiers from the
project's working numbering. `E-n` (or `en` in file names) numbers an experiment; `Pn`
numbers the prediction it tests, and the `signal` field of a protocol or verdict file
holds that prediction number. The numbering has gaps: missing numbers belong to
experiments that are not part of the paper and are not included here.

| Identifier | Experiment |
|---|---|
| E-1a / P11, E-3 / P7 | numerical verification of the upper bound (App. E) and of the output-vocabulary limit |
| E-4 / P8, E-4 ext / P8-ext | output-head experiments (App. D) |
| E-5 / P9, E-11 | calibrated vocabulary selector (Sec. 4.1, App. D) |
| E-8 (stages 1–3) / P10 | vocabulary surgery on a pretrained Chronos (Sec. 5.5) |
| E-9 | GIFT-Eval (Sec. 5.5) |
| E-12 / P13 | frozen-backbone readout of pretrained Chronos models; its helpers are reused by the tolerance runners |
| P12 | ETTh1 pilot of the vocabulary-budget shift (Sec. 5.3) |
| P14, P17, P19 | input tolerance of pretrained models (Chronos-T5; Chronos-Bolt and Chronos-2; TimesFM and Moirai) (Sec. 5.4) |
| P15, P15-H96 | seven-dataset replication; long-horizon rollout (Sec. 5.3) |
| P16 | data-scale control (App. H.3) |
| P18, P18-ext, P18-ext2, P18-arch | dual-grid factorial (ETTh1; ETTm1 and Traffic; the other five datasets; decoder-only) (Table 1) |
| P20 | dense supervision (Table 2) |
| `table1_tests`, `alpha_diag` | fixed-contrast tests behind Table 1 and App. H.1; residual-prior-mass diagnostic (App. H.2) |
| b1–b6 | controlled experiments of Appendix E; `b5_tied_ext` is a post-hoc robustness check that adds tied-diagonal cells at B = 256 and 512 to b5 |
