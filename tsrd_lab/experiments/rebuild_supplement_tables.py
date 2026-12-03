#!/usr/bin/env python3
"""Rebuild the paper's verdict tables from frozen result artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

INPUTS = {
    "p11": "results/e1a_tightness/verdict.json",
    "p7": "results/e3_output_vocab/verdict.json",
    "p8": "results/e4_output_heads/verdict.json",
    "p8_exponents": "results/e4_output_heads/exponent_summary.csv",
    "p8_ext": "results/e4_ext_scale/verdict.json",
    "p8_ext_exponents": "results/e4_ext_scale/exponent_summary.csv",
    "p10": "results/e8_chronos/stage2_verdict.json",
    "p12": "results/e8_ext_family/p12_verdict.json",
    "p9": "results/e5_e11_tokenscore/e5_verdict.json",
    "e11": "results/e5_e11_tokenscore/e11_result.json",
    "e8_stage3": "results/e8_stage3/stage3_summary.json",
    "e9": "results/e9_gift_eval/postprocess_summary.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(name: str) -> dict:
    return json.loads((ROOT / INPUTS[name]).read_text(encoding="utf-8"))


def validate(results: dict) -> None:
    p11, p7, p8 = results["p11"], results["p7"], results["p8"]
    p9, p10 = results["p9"], results["p10"]
    e11, stage3, e9 = results["e11"], results["e8_stage3"], results["e9"]
    if not (p11["passed"] and p11["points"] == 900 and p11["raw_runs"] == 27000):
        raise RuntimeError("P11 frozen verdict or coverage drifted")
    if not (p7["passed"] and p7["failed_points"] == 0):
        raise RuntimeError("P7 envelope verdict drifted")
    if any(row["within_tolerance"] for row in p7["continuous_limit_slopes"]):
        raise RuntimeError("P7 continuous-limit status drifted")
    if p8["passed"] or p8["signal"] != "P8":
        raise RuntimeError("P8 frozen verdict drifted")
    p8_ext = results["p8_ext"]
    if p8_ext["passed"] or p8_ext["signal"] != "P8_ext":
        raise RuntimeError("P8_ext frozen verdict drifted")
    if not (p9["passed"] and p9["numeric_threshold"] == 0.05):
        raise RuntimeError("P9 frozen verdict or threshold drifted")
    if p10["passed"] or p10["status"] != "NOT_CONFIRMED":
        raise RuntimeError("P10 frozen verdict drifted")
    p12 = results["p12"]
    if p12["signal"] != "P12" or p12["V_star"] != 1024 or p12["baseline_V"] != 4096:
        raise RuntimeError("P12 frozen contrast drifted")
    if p12["primary"]["status"] != "CONFIRMED" or p12["primary"]["family"] != "scratch":
        raise RuntimeError("P12 primary verdict drifted")
    if p12["secondary"]["status"] != "NOT_CONFIRMED":
        raise RuntimeError("P12 secondary verdict drifted")
    if e11["numeric_n0_report_allowed"] or not e11["five_fraction_protocol_complete"]:
        raise RuntimeError("E11 qualitative downgrade drifted")
    if not (
        stage3["status"] == "COMPLETED_DESCRIPTIVE"
        and stage3["n_jobs"] == 20
        and stage3["n_clusters"] == 7
    ):
        raise RuntimeError("E8 Stage-3 descriptive coverage drifted")
    if not (
        e9["status"] == "PASS"
        and e9["classification"] == "COMPLETED_DESCRIPTIVE"
        and e9["judgment_eligible"] is False
        and e9["cannot_reverse_e8_transfer_verdict"] is True
        and e9["coverage"]["expected_jobs"] == 388
        and e9["coverage"]["completed_jobs"] == 388
        and e9["coverage"]["error_jobs"] == 0
        and e9["coverage"]["configurations"] == 97
    ):
        raise RuntimeError("E9 descriptive full-test coverage drifted")


def e9_rows(e9: dict) -> list[tuple[str, float, float, float]]:
    deltas = e9["inference"]["relative_deltas_vs_original"]
    rows = []
    for arm, label in (
        ("scratch", "External benchmark, scratch"),
        ("surgery_finetune", "External benchmark, surgery"),
        ("reset_finetune", "External benchmark, reset"),
    ):
        result = deltas[arm]
        lower, upper = result["ci95_median_relative_delta_vs_original"]
        rows.append(
            (
                label,
                float(result["median_relative_delta_vs_original"]),
                float(lower),
                float(upper),
            )
        )
    return rows


def supplement_table(results: dict, exponent_rows: list[dict], ext_exponent_rows: list[dict]) -> str:
    p9, p10 = results["p9"], results["p10"]
    stage3, e11, e9 = results["e8_stage3"], results["e11"], results["e9"]
    exp = {row["head"]: row for row in exponent_rows}
    ext = {row["head"]: row for row in ext_exponent_rows}
    rows = [
        ("Head separation, saturated softmax", float(exp["A"]["exponent"]), float(exp["A"]["ci_lower"]), float(exp["A"]["ci_upper"])),
        ("Head separation, proportional odds", float(exp["B"]["exponent"]), float(exp["B"]["ci_lower"]), float(exp["B"]["ci_upper"])),
        ("Larger scale, saturated softmax", float(ext["A"]["exponent"]), float(ext["A"]["ci_lower"]), float(ext["A"]["ci_upper"])),
        ("Larger scale, proportional odds", float(ext["B"]["exponent"]), float(ext["B"]["ci_lower"]), float(ext["B"]["ci_upper"])),
        ("Calibrated-selector median regret", float(p9["median_relative_CRPS_regret"]), float(p9["ci95_median_relative_CRPS_regret"][0]), float(p9["ci95_median_relative_CRPS_regret"][1])),
        ("Surgery, theory $V{=}256$ vs.\\ 4096", float(p10["median_delta"]), float(p10["ci95_median_delta"][0]), float(p10["ci95_median_delta"][1])),
        ("Surgery at $V{=}1024$, full test", float(stage3["surgery_vs_original_median_delta"]), float(stage3["surgery_vs_original_ci95_median_delta"][0]), float(stage3["surgery_vs_original_ci95_median_delta"][1])),
    ]
    rows.extend(e9_rows(e9))
    body = "\n".join(
        f"{label} & {estimate:+.5f} & [{lower:+.5f}, {upper:+.5f}] \\\\"
        for label, estimate, lower, upper in rows
    )
    monotone = 100.0 * float(e11["fraction_of_series_with_nondecreasing_oracle_B"])
    return f"""% Generated by tsrd_lab/experiments/rebuild_supplement_tables.py
\\begin{{table}}[!htbp]
\\centering
\\caption{{Selected preregistered and descriptive estimates.  The surgery and external-benchmark rows are descriptive only.}}
\\label{{tab:phase4b-supplement}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{11pt}}
\\begin{{tabular}}{{@{{}}lrr@{{}}}}
\\toprule
Quantity & Estimate & 95\\% interval \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\vspace{{2pt}}
\\parbox{{0.96\\columnwidth}}{{\\footnotesize Across training-set fractions, {monotone:.2f}\\% of series have nondecreasing oracle vocabulary, but the stability rule set in advance forbids a numeric crossover claim.}}
\\end{{table}}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/supplement")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    results = {name: read_json(name) for name in INPUTS if not name.endswith("_exponents")}
    with (ROOT / INPUTS["p8_exponents"]).open(newline="", encoding="utf-8") as handle:
        exponent_rows = list(csv.DictReader(handle))
    with (ROOT / INPUTS["p8_ext_exponents"]).open(newline="", encoding="utf-8") as handle:
        ext_exponent_rows = list(csv.DictReader(handle))
    validate(results)

    generated = {
        "TABLE_SELECTED_ESTIMATES.tex": supplement_table(results, exponent_rows, ext_exponent_rows),
    }
    for name, value in generated.items():
        (output / name).write_text(value, encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "generator": str(Path(__file__).resolve().relative_to(ROOT)),
        "inputs": {
            name: {"path": path, "sha256": sha256(ROOT / path)}
            for name, path in INPUTS.items()
        },
        "outputs": {
            name: {"sha256": sha256(output / name)} for name in generated
        },
        "semantic_checks": {
            "P11_confirmed": True,
            "P7_envelope_confirmed": True,
            "P7_continuous_limit_not_confirmed": True,
            "P8_not_confirmed": True,
            "P8_ext_not_confirmed": True,
            "P9_appendix_confirmed": True,
            "P10_not_confirmed": True,
            "P12_primary_confirmed": True,
            "P12_secondary_not_confirmed": True,
            "E11_numeric_n0_forbidden": True,
            "E8_stage3_descriptive": True,
            "E9_descriptive_full_test": True,
        },
    }
    (output / "rebuild_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "files": sorted(generated), "checks": manifest["semantic_checks"]}, indent=2))


if __name__ == "__main__":
    main()
