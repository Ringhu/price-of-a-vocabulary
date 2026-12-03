#!/usr/bin/env python3
"""Unit tests for the e12 readout runner (torch CPU optional; no chronos, no GPU)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_e12_readout as p13

DOMAINS = [f"ETTh1/{c}" for c in ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]]


def test_protocol_validates():
    p13.validate_protocol(p13.load_protocol(p13.PROTOCOL_PATH))


def test_crps_exact_matches_pairwise_reference():
    rng = np.random.default_rng(7)
    for _ in range(100):
        B = int(rng.integers(2, 64))
        centers = np.sort(rng.normal(size=B)) * float(rng.uniform(0.5, 20.0))
        pmf = rng.dirichlet(np.ones(B))
        target = float(rng.normal(scale=5.0))
        fast = p13.crps_pmf_rows(centers[None, :], pmf[None, :], np.array([target]))[0]
        slow = p13.crps_pairwise_reference(centers, pmf, target)
        assert abs(fast - slow) <= 1e-8, (fast, slow)


def test_crps_point_mass():
    centers = np.array([-1.0, 0.0, 2.0])
    pmf = np.array([0.0, 1.0, 0.0])
    value = p13.crps_pmf_rows(centers[None, :], pmf[None, :], np.array([1.5]))[0]
    assert abs(value - 1.5) <= 1e-12


def test_binning_and_quantization():
    B = 8
    boundaries = p13.bin_boundaries(B)
    centers = p13.bin_centers(B)
    assert len(boundaries) == B + 1 and len(centers) == B
    assert boundaries[0] == -15.0 and boundaries[-1] == 15.0
    x = np.array([-100.0, -15.0, -14.9, 0.0, 14.9, 15.0, 100.0])
    idx = p13.bin_index(x, B)
    assert idx[0] == 0 and idx[-1] == B - 1
    assert np.all((idx >= 0) & (idx < B))
    quantized = p13.quantize_dequantize(x, B)
    assert np.all(np.abs(quantized) <= 15.0)
    assert np.allclose(p13.quantize_dequantize(quantized, B), quantized)
    assert p13.clip_fraction(x) == 2.0 / 7.0


def test_subsample_deterministic():
    a = p13.subsample_indices(7201, 512, 70000)
    b = p13.subsample_indices(7201, 512, 70000)
    assert np.array_equal(a, b)
    assert len(np.unique(a)) == 512
    assert np.all(np.diff(a) > 0)
    c = p13.subsample_indices(7202, 512, 70000)
    assert not np.array_equal(a, c)
    d = p13.subsample_indices(7201, 2048, 70000)
    assert len(d) == 2048


def test_manifest_counts():
    proto = p13.load_protocol(p13.PROTOCOL_PATH)
    manifest = p13.all_fits(proto)
    counts = manifest["arm"].value_counts().to_dict()
    assert counts["main"] == 9 * 9 * 4 * 10
    assert counts["rank16"] == 90 and counts["marginal"] == 90 and counts["anchor"] == 9
    assert int(manifest["judgment_relevant"].sum()) == 80
    core = p13.active_fits(manifest, {"include_n32768": False, "descriptive_b_in_kept": "all"})
    assert int((core["arm"] == "main").sum()) == 9 * 9 * 3 * 10
    shrunk = p13.active_fits(
        manifest, {"include_n32768": False, "descriptive_b_in_kept": [8, 64, 256, 1024, "native"]}
    )
    assert int((shrunk["arm"] == "main").sum()) == 5 * 9 * 3 * 10
    assert int(shrunk["judgment_relevant"].sum()) == 80


def test_lbfgs_fit_and_rank16():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (torch unavailable locally; LBFGS test will run on a GPU server)")
        return
    proto = p13.load_protocol(p13.PROTOCOL_PATH)
    rng = np.random.default_rng(3)
    B_out, n = 8, 240
    targets = rng.integers(0, B_out, size=n)
    means = np.zeros((B_out, p13.FEATURE_DIM))
    means[np.arange(B_out), np.arange(B_out)] = 3.0
    features = means[targets] + 0.1 * rng.normal(size=(n, p13.FEATURE_DIM))
    head, diag = p13.fit_linear_head(proto, features, targets, B_out, "cpu")
    assert head["W"].shape == (B_out, p13.FEATURE_DIM) and head["b"].shape == (B_out,)
    assert diag["final_finite"] and diag["final_leq_initial"]
    assert diag["final_mean_nll"] < 0.2
    assert diag["grad_inf_norm_mean_nll"] <= 1e-3
    assert diag["feature_standardization_mapped_back_exactly"] is True
    assert "grad_inf_norm_mean_nll_std_coords" in diag
    head16, diag16 = p13.fit_linear_head(proto, features, targets, B_out, "cpu", rank16_seed=7201)
    assert head16["U"].shape == (B_out, 16) and head16["V"].shape == (p13.FEATURE_DIM, 16)
    assert diag16["final_leq_initial"] and diag16["final_finite"]


def synthetic_cells(fail_a: bool) -> dict:
    cells = {("native", B, 8192): 0.50 for B in [256, 512, 1024, 2048, 4096]}
    if fail_a:
        cells[("native", 4096, 8192)] = 0.60
    cells[("1024", 1024, 8192)] = 0.50
    cells[("64", 1024, 8192)] = 0.52
    cells[("1024", 64, 8192)] = 0.60
    return cells


def build_synthetic_output(tmp: Path, fail_a: bool) -> dict:
    proto = p13.load_protocol(p13.PROTOCOL_PATH)
    cells = synthetic_cells(fail_a)
    rows = []
    for (b_in, B_out, n), _ in cells.items():
        for seed in range(7201, 7211):
            rows.append(
                {
                    "fit_id": f"main__bin{b_in}__bout{B_out}__n{n}__seed{seed}",
                    "arm": "main", "b_in": b_in, "B_out": B_out, "n": n, "seed": seed,
                    "tier": "core", "judgment_relevant": True,
                }
            )
    rows.append(
        {
            "fit_id": "marginal__bout256__n8192__seed7201", "arm": "marginal", "b_in": "none",
            "B_out": 256, "n": 8192, "seed": 7201, "tier": "core", "judgment_relevant": False,
        }
    )
    rows.append(
        {
            "fit_id": "anchor__binnative", "arm": "anchor", "b_in": "native",
            "B_out": -1, "n": 0, "seed": 0, "tier": "core", "judgment_relevant": False,
        }
    )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(tmp / "p13_fits.csv", index=False)
    (tmp / "eta_decision.json").write_text(
        json.dumps({"include_n32768": False, "descriptive_b_in_kept": "all"}) + "\n", encoding="utf-8"
    )
    for row in rows:
        mu = cells.get((str(row["b_in"]), int(row["B_out"]), int(row["n"])), 0.9)
        fit_dir = tmp / "fits" / row["fit_id"]
        fit_dir.mkdir(parents=True, exist_ok=True)
        metric_rows = []
        for i, domain in enumerate(DOMAINS):
            metric_rows.append(
                {
                    "fit_id": row["fit_id"], "arm": row["arm"], "b_in": row["b_in"],
                    "B_out": row["B_out"], "n": row["n"], "seed": row["seed"],
                    "cluster_id": domain,
                    "dataset": domain.split("/")[0], "domain": domain.split("/")[1],
                    "split": "test", "horizon": 1, "n_eval_windows": 3484,
                    "normalized_CRPS": mu * (1.0 + 0.002 * i) + (int(row["seed"]) - 7201) * 1e-5,
                }
            )
        pd.DataFrame(metric_rows).to_csv(fit_dir / "metrics.csv", index=False)
        (fit_dir / "DONE_EVAL").write_text("COMPLETE\n", encoding="ascii")
    return proto


def test_adjudicate_pass_scenario():
    proto = p13.load_protocol(p13.PROTOCOL_PATH)
    base_cfg = p13.base_config(proto)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto = build_synthetic_output(tmp, fail_a=False)
        verdict = p13.adjudicate(proto, base_cfg, tmp)
    assert verdict["p13a"]["status"] == "CONFIRMED"
    assert all(pair["ci_upper_lt_plus_margin"] for pair in verdict["p13a"]["pairs"])
    assert verdict["p13b"]["judgment_eligible"] is True
    assert verdict["p13b"]["status"] == "CONFIRMED"
    assert verdict["p13b"]["ci95_median_diff"][0] > 0.0


def test_adjudicate_fail_gates_p13b():
    proto = p13.load_protocol(p13.PROTOCOL_PATH)
    base_cfg = p13.base_config(proto)
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        proto = build_synthetic_output(tmp, fail_a=True)
        verdict = p13.adjudicate(proto, base_cfg, tmp)
    assert verdict["p13a"]["status"] == "NOT_CONFIRMED"
    assert verdict["p13b"]["judgment_eligible"] is False
    assert verdict["p13b"]["status"] == "DESCRIPTIVE_ONLY"


def main() -> None:
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED {test.__name__}")
    print(f"ALL {len(tests)} E12 TESTS PASSED")


if __name__ == "__main__":
    main()
