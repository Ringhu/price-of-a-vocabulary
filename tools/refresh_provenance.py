#!/usr/bin/env python3
"""Recompute the released hashes in PROVENANCE.csv.

PROVENANCE.csv has one row per file exported from the original research
repository: its path here, its SHA-256 at the time of the original runs (the
value that the original run manifests may record), its SHA-256 in this
repository, and whether the two differ. Run this after editing any listed file.
"""
import csv
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "PROVENANCE.csv"


def main() -> int:
    rows = list(csv.DictReader(TABLE.open(encoding="utf-8")))
    missing = [r["path"] for r in rows if not (REPO / r["path"]).is_file()]
    if missing:
        print("listed files that no longer exist:", *missing, sep="\n  ")
        return 1
    for row in rows:
        row["sha256_released"] = hashlib.sha256((REPO / row["path"]).read_bytes()).hexdigest()
        row["modified"] = int(row["sha256_released"] != row["sha256_original"])
    with TABLE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "sha256_original", "sha256_released", "modified"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["path"]))
    print(f"{len(rows)} rows, {sum(r['modified'] for r in rows)} modified relative to the original runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
