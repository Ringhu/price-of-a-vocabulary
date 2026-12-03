"""Unified loader for standard time-series forecasting benchmark datasets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

BENCHMARKS_DIR = "/PATH/TO/LTSF_DATA"
EXTRA_DIRS = {
    "exchange": "/PATH/TO/LTSF_DATA/exchange_rate",
}

DATASET_REGISTRY: dict[str, dict] = {
    "ETTh1": {"file": "ETTh1.csv", "column": "OT", "dir": "benchmarks"},
    "ETTh2": {"file": "ETTh2.csv", "column": "OT", "dir": "benchmarks"},
    "Weather": {"file": "weather.csv", "column": "T (degC)", "dir": "benchmarks"},
    "Electricity": {"file": "electricity.csv", "column": "0", "dir": "benchmarks"},
    "Traffic": {"file": "traffic.csv", "column": "0", "dir": "benchmarks"},
    "Exchange": {"file": "exchange_rate.csv", "column": "OT", "dir": "exchange"},
}


def load_dataset(name: str, column: str | None = None) -> np.ndarray:
    """Load a 1D time series from a registered benchmark dataset.

    Parameters
    ----------
    name : str
        Dataset name (case-insensitive match against DATASET_REGISTRY keys).
    column : str, optional
        Override the default column. If None, uses the registry default.

    Returns
    -------
    np.ndarray
        1D float64 array of the time series values.
    """
    key = None
    for k in DATASET_REGISTRY:
        if k.lower() == name.lower():
            key = k
            break
    if key is None:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}"
        )

    spec = DATASET_REGISTRY[key]
    col = column or spec["column"]

    if spec["dir"] == "benchmarks":
        path = Path(BENCHMARKS_DIR) / spec["file"]
    else:
        path = Path(EXTRA_DIRS[spec["dir"]]) / spec["file"]

    df = pd.read_csv(path)
    if col not in df.columns:
        raise ValueError(
            f"Column '{col}' not in {key}. Available: {list(df.columns)}"
        )

    x = df[col].values.astype(np.float64)
    mask = np.isfinite(x)
    if not mask.all():
        n_bad = (~mask).sum()
        print(f"  Warning: {key} has {n_bad} non-finite values; forward-filling.")
        s = pd.Series(x)
        x = s.ffill().bfill().values

    return x


def list_datasets() -> list[str]:
    """Return names of all registered datasets."""
    return list(DATASET_REGISTRY.keys())
