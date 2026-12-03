#!/usr/bin/env python3
"""Unit tests for the alpha-diagnostic bin-edge mapping, synthetic pool, and parameter-count check."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_p18_arch_decoder as p18arch
import run_p18_factorial as p18
import run_alpha_diag as a2


class BinEdgeTests(unittest.TestCase):
    def test_tokenized_value_falls_inside_its_raw_interval(self):
        tokenizer = p18.DualVocabTokenizer(B_in=p18.V_to_B(256), B_out=p18.V_to_B(1024), R=15.0)
        scale = 2.5
        edges = a2.output_bin_edges_scaled(tokenizer)
        self.assertTrue(math.isinf(edges[0]) and edges[0] < 0)
        self.assertTrue(math.isinf(edges[-1]) and edges[-1] > 0)
        self.assertEqual(len(edges), tokenizer.B_out + 1)
        # Interior point of several cells, plus values that fall in the outer cells.
        probes = []
        for local in (0, 1, 2, tokenizer.B_out // 2, tokenizer.B_out - 2, tokenizer.B_out - 1):
            lo, hi = edges[local], edges[local + 1]
            if math.isinf(lo) and math.isinf(hi):
                scaled = 0.0
            elif math.isinf(lo):
                scaled = hi - 1.0
            elif math.isinf(hi):
                scaled = lo + 1.0
            else:
                scaled = 0.5 * (lo + hi)
            probes.append(scaled * scale)
        probes.extend([-1.0e6, 1.0e6, 0.0])
        for value in probes:
            token_id, raw_lo, raw_hi = a2.tokenize_then_interval(tokenizer, value, scale)
            self.assertGreaterEqual(token_id, tokenizer.out_start)
            self.assertLess(token_id, tokenizer.out_end)
            self.assertGreaterEqual(value, raw_lo)
            self.assertLess(value, raw_hi)

    def test_right_edge_belongs_to_the_next_cell(self):
        tokenizer = p18.DualVocabTokenizer(B_in=p18.V_to_B(256), B_out=p18.V_to_B(256), R=15.0)
        scale = 1.0
        edges = a2.output_bin_edges_scaled(tokenizer)
        boundary = float(edges[3])  # finite interior edge, right=True so it starts cell 3
        token_id, raw_lo, raw_hi = a2.tokenize_then_interval(tokenizer, boundary, scale)
        self.assertEqual(token_id, tokenizer.out_start + 3)
        self.assertEqual(raw_lo, boundary)
        self.assertLess(boundary, raw_hi)

    def test_true_conditional_sums_to_one(self):
        tokenizer = p18.DualVocabTokenizer(B_in=p18.V_to_B(256), B_out=p18.V_to_B(256), R=15.0)
        edges = a2.output_bin_edges_scaled(tokenizer) * 3.0
        probs = a2.true_cell_probs(edges, x_T=1.25)
        self.assertEqual(len(probs), tokenizer.B_out)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=10)
        # Mass far from the conditional mean is below the threshold.
        self.assertGreater(int(np.sum(probs < 1e-6)), 0)
        self.assertLess(int(np.sum(probs < 1e-6)), tokenizer.B_out)


class PoolAndParamTests(unittest.TestCase):
    def test_synthetic_length_gives_exactly_38400_windows(self):
        self.assertEqual(a2.training_pool_size(a2.SYNTH_N), 38400)
        series = a2.generate_ar1()
        self.assertEqual(len(series), a2.SYNTH_N)
        self.assertTrue(np.all(np.isfinite(series)))
        # Stationary variance of this AR(1) is 1/(1-0.36).
        self.assertLess(abs(float(series.var()) - 1.0 / (1.0 - 0.36)), 0.05)

    def test_training_window_helper_matches_formula(self):
        proto = a2.load_protocol()
        a2.validate_protocol(proto)
        path = Path(proto["execution"]["data_root"]) / "ar1_phi0p6.csv"
        if not path.exists():
            a2.write_synthetic_csv(path)
        cfg = a2.dataset_base_cfg(proto, "ar1_phi0p6")
        contexts, targets, channels = p18arch.make_all_training_windows(proto, cfg)
        self.assertEqual(len(contexts), 38400)
        self.assertEqual(contexts.shape[1], 128)
        self.assertEqual(targets.shape, (38400, 1))
        self.assertEqual(len(np.unique(channels)), 1)

    def test_parameter_count_inside_gate(self):
        proto = a2.load_protocol()
        for v_out in (256, 1024, 4096):
            model, _tok, _meta = p18arch.configure_decoder_pipeline(
                proto["architecture"], p18.V_to_B(256), p18.V_to_B(v_out), 0, "cpu"
            )
            n_params = int(sum(param.numel() for param in model.parameters()))
            self.assertGreaterEqual(n_params, 3.0e6)
            self.assertLessEqual(n_params, 6.0e6)

    def test_job_grid_is_105(self):
        frame = a2.all_tasks(a2.load_protocol())
        self.assertEqual(len(frame), 105)
        synth = frame[frame["dataset"] == "ar1_phi0p6"]
        self.assertEqual(len(synth), 45)
        self.assertEqual(int(((synth["mask"] == "last") & (synth["steps"] == 4800)).sum()), 15)
        self.assertEqual(len(frame[frame["dataset"].isin(["ETTh1", "traffic"])]), 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
