#!/usr/bin/env python3
"""Compare two PDF figures pixel by pixel.

Both files are rendered with poppler's ``pdftoppm`` (first page, 100 dpi by
default) and compared in grayscale. Byte comparison is not meaningful for PDFs:
fonts are subset and metadata differ between otherwise identical renderings.

    python tools/compare_figures.py paper_figs/out/figure3.pdf \
        artifacts/camera_ready/figure3.pdf

Exit status 0 when no pixel differs by more than --tolerance grey levels.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def render(pdf: Path, dpi: int, workdir: Path) -> np.ndarray:
    stem = workdir / pdf.stem
    subprocess.run(
        ["pdftoppm", "-r", str(dpi), "-png", "-singlefile", "-f", "1", "-l", "1", str(pdf), str(stem)],
        check=True,
        capture_output=True,
    )
    return np.asarray(Image.open(f"{stem}.png").convert("L"), dtype=np.int16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--tolerance", type=int, default=32)
    args = parser.parse_args()
    if shutil.which("pdftoppm") is None:
        print("pdftoppm not found; install poppler-utils (apt) or poppler (conda-forge)")
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        (tmpdir / "a").mkdir()
        (tmpdir / "b").mkdir()
        a = render(args.candidate, args.dpi, tmpdir / "a")
        b = render(args.reference, args.dpi, tmpdir / "b")
    if a.shape != b.shape:
        print(f"different page size: {a.shape[::-1]} vs {b.shape[::-1]} pixels")
        return 1
    differing = int((np.abs(a - b) > args.tolerance).sum())
    print(f"{differing} of {a.size} pixels differ by more than {args.tolerance} grey levels")
    return 0 if differing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
