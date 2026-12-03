"""tsrd — Time-Series Rate-Distortion lab.

A config-driven harness for testing the tokenization rate-distortion theorems
(the paper's theorems and the scaling laws they predict) on analytically tractable processes
and small models.

Quick start (no torch needed):
    from tsrd.runner import run_single
    row = run_single({
        "process": {"kind": "ar1", "phi": 0.6},
        "tokenizer": {"kind": "uniform", "B": 256},
        "n": 20000,
    })
"""
from .runner import run_single
from . import processes, tokenizers, metrics, theory, estimators

__all__ = ["run_single", "processes", "tokenizers", "metrics", "theory", "estimators"]
__version__ = "0.1.0"
