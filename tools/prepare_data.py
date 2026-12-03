#!/usr/bin/env python3
"""Assemble the benchmark CSV files the experiments read, and verify them.

Two directories are expected (see README, "Data"):

  --data-root       read by the neural experiments (chronos_integration/).
                    ETT files and the Time-Series-Library traffic/weather files,
                    plus electricity and exchange_rate converted from the
                    multivariate-time-series-data release (header col_0, col_1, ...).
  --ltsf-data-root  read by the count-estimator experiments (tsrd_lab/).
                    Files from the Time-Series-Library dataset bundle, which carry
                    a date column; exchange_rate stays in its own subdirectory.

The ETT files and the two .txt.gz files are downloaded from GitHub.  The
Time-Series-Library bundle has to be downloaded by hand (link in its README);
pass the unpacked directory with --tslib-dir.

Every file is checked against the SHA-256 recorded for the original runs.
A file that is already present and verified is not touched.

    python tools/prepare_data.py --data-root data/raw --ltsf-data-root data/ltsf \
        --tslib-dir ~/Downloads/dataset
    python tools/prepare_data.py --data-root data/raw --ltsf-data-root data/ltsf --verify-only
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
LAI_URL = (
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/"
    "{name}/{name}.txt.gz"
)

# SHA-256 of the files the original runs read.
RAW_FILES = {
    "ETTh1.csv": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2.csv": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "ETTm1.csv": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    "ETTm2.csv": "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
    "electricity.csv": "cd4da83315c0621255e1f49d7155d363816ff26757e0184fc4b4cc871ad2cf43",
    "exchange_rate.csv": "43230ab1fdecaa7bb35aa332db06211f939b020fcd6ed1a41327367971ddad27",
    "traffic.csv": "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16",
    "weather.csv": "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
}
LTSF_FILES = {
    "ETTh1.csv": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2.csv": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "electricity.csv": "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad",
    "traffic.csv": "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16",
    "weather.csv": "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
    "exchange_rate/exchange_rate.csv": "48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842",
}
# Where each file comes from inside the Time-Series-Library bundle.
TSLIB_SOURCES = {
    "electricity.csv": "electricity/electricity.csv",
    "traffic.csv": "traffic/traffic.csv",
    "weather.csv": "weather/weather.csv",
    "exchange_rate/exchange_rate.csv": "exchange_rate/exchange_rate.csv",
}
LAI_COLUMNS = {"electricity": 321, "exchange_rate": 8}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def download(url: str, target: Path) -> None:
    print(f"  downloading {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(target)


def convert_lai(gz_path: Path, csv_path: Path, n_cols: int) -> None:
    """Add a col_0..col_{n-1} header to the comma-separated .txt.gz release,
    copying the data lines unchanged (the conversion the original runs used)."""
    with gzip.open(gz_path, "rt") as src, csv_path.open("w") as dst:
        dst.write(",".join(f"col_{i}" for i in range(n_cols)) + "\n")
        for line in src:
            dst.write(line if line.endswith("\n") else line + "\n")


def prepare_raw(root: Path, tslib: Path | None) -> None:
    for name in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        target = root / f"{name}.csv"
        if not verified(target, RAW_FILES[target.name]):
            download(ETT_URL.format(name=name), target)
    for name, n_cols in LAI_COLUMNS.items():
        target = root / f"{name}.csv"
        if verified(target, RAW_FILES[target.name]):
            continue
        gz_path = root / f"{name}.txt.gz"
        if not gz_path.is_file():
            download(LAI_URL.format(name=name), gz_path)
        print(f"  converting {gz_path.name}")
        convert_lai(gz_path, target, n_cols)
    for name in ("traffic.csv", "weather.csv"):
        target = root / name
        if verified(target, RAW_FILES[name]) or tslib is None:
            continue
        shutil.copyfile(tslib / TSLIB_SOURCES[name], target)


def prepare_ltsf(root: Path, raw_root: Path, tslib: Path | None) -> None:
    for name in ("ETTh1.csv", "ETTh2.csv"):
        target = root / name
        if not verified(target, LTSF_FILES[name]) and (raw_root / name).is_file():
            root.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_root / name, target)
    if tslib is None:
        return
    for name, source in TSLIB_SOURCES.items():
        target = root / name
        if verified(target, LTSF_FILES[name]):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tslib / source, target)


def report(root: Path, table: dict[str, str], label: str) -> int:
    bad = 0
    print(f"{label}: {root}")
    for name, expected in table.items():
        path = root / name
        if not path.is_file():
            status, bad = "MISSING", bad + 1
        elif sha256(path) != expected:
            status, bad = "HASH MISMATCH", bad + 1
        else:
            status = "ok"
        print(f"  {status:14s} {name}")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ltsf-data-root", type=Path, required=True)
    parser.add_argument("--tslib-dir", type=Path,
                        help="unpacked Time-Series-Library dataset bundle (contains electricity/, traffic/, ...)")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    raw, ltsf = args.data_root.expanduser(), args.ltsf_data_root.expanduser()
    tslib = args.tslib_dir.expanduser() if args.tslib_dir else None
    if tslib is not None and not (tslib / "traffic" / "traffic.csv").is_file():
        print(f"{tslib} does not look like the Time-Series-Library bundle (no traffic/traffic.csv)")
        return 2
    if not args.verify_only:
        raw.mkdir(parents=True, exist_ok=True)
        prepare_raw(raw, tslib)
        prepare_ltsf(ltsf, raw, tslib)
    bad = report(raw, RAW_FILES, "neural experiments (--data-root)")
    bad += report(ltsf, LTSF_FILES, "count-estimator experiments (--ltsf-data-root)")
    if bad:
        print(f"{bad} file(s) missing or different from the original runs")
        if tslib is None and not args.verify_only:
            print("traffic, weather, and the --ltsf-data-root files need --tslib-dir")
        return 1
    print("all files match the original runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
