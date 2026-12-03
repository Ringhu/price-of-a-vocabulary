#!/usr/bin/env python3
"""Point the protocols at a local installation and keep their hash pins consistent.

The protocol files under ``chronos_integration/`` and ``tsrd_lab/configs/`` record
where the original runs read data and wrote outputs. In this repository those
machine-specific locations are replaced by placeholders:

    /PATH/TO/DATA        benchmark CSV files read by the neural experiments
    /PATH/TO/LTSF_DATA   benchmark CSV files (with a date column) read by the
                         count-estimator experiments under tsrd_lab/
    /PATH/TO/WORKSPACE   directory under which run outputs are written
    /PATH/TO/BENCHMARKS  directory holding a checkout of the GIFT-Eval code
    /PATH/TO/HF_CACHE    HuggingFace cache directory

Several protocols also pin the SHA-256 of the protocols and runners they build
on, and the runners refuse to start when a pin does not match the file on disk.
Editing a path therefore requires refreshing the pins, in dependency order.
This tool does both steps.

    python tools/configure_paths.py set --data-root /data/raw --ltsf-data-root /data/ltsf --workspace /scratch/tsrd
    python tools/configure_paths.py check     # verify every pin against the files on disk
    python tools/configure_paths.py repin     # refresh pins after editing a protocol or runner
    python tools/configure_paths.py show      # list the placeholders still present

``tools/pin_registry.json`` records, for every pinned hash in every protocol,
which file it refers to. Pins that refer to dataset files are left alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "tools" / "pin_registry.json"
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
PLACEHOLDERS = {
    "data_root": "/PATH/TO/DATA",
    "ltsf_data_root": "/PATH/TO/LTSF_DATA",
    "workspace": "/PATH/TO/WORKSPACE",
    "benchmarks": "/PATH/TO/BENCHMARKS",
    "hf_cache": "/PATH/TO/HF_CACHE",
}
# Files whose placeholders are rewritten by ``set``. Result artifacts are records
# of the original runs and are never touched.
CONFIGURABLE_GLOBS = [
    "chronos_integration/*.yaml",
    "chronos_integration/*.py",
    "tsrd_lab/configs/*.yaml",
    "tsrd_lab/experiments/*.py",
    "tsrd_lab/tsrd/*.py",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry() -> dict[str, list[str | None]]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def pin_status(registry: dict[str, list[str | None]]) -> list[tuple[str, int, str, str, str]]:
    """Return (protocol, index, target, pinned, actual) for every stale pin."""
    stale = []
    for protocol, targets in registry.items():
        found = HEX64.findall((REPO / protocol).read_text(encoding="utf-8"))
        if len(found) != len(targets):
            raise SystemExit(
                f"{protocol}: {len(found)} hashes on disk but {len(targets)} in the registry; "
                "the registry must be updated by hand when a pin is added or removed"
            )
        for index, (pinned, target) in enumerate(zip(found, targets)):
            if target is None:
                continue
            actual = sha256(REPO / target)
            if pinned != actual:
                stale.append((protocol, index, target, pinned, actual))
    return stale


def repin(registry: dict[str, list[str | None]]) -> int:
    """Rewrite stale pins until none remain. Returns the number of rewrites."""
    rewrites = 0
    for _ in range(len(registry) + 2):
        stale = pin_status(registry)
        if not stale:
            return rewrites
        by_protocol: dict[str, dict[int, str]] = {}
        for protocol, index, _target, _pinned, actual in stale:
            by_protocol.setdefault(protocol, {})[index] = actual
        for protocol, updates in by_protocol.items():
            path = REPO / protocol
            counter = iter(range(10**9))

            def substitute(match: re.Match[str]) -> str:
                index = next(counter)
                return updates.get(index, match.group(0))

            path.write_text(HEX64.sub(substitute, path.read_text(encoding="utf-8")), encoding="utf-8")
            rewrites += len(updates)
    raise SystemExit("pins did not converge; the registry describes a dependency cycle")


def configurable_files() -> list[Path]:
    files: list[Path] = []
    for pattern in CONFIGURABLE_GLOBS:
        files.extend(sorted(REPO.glob(pattern)))
    return files


def cmd_check(_args: argparse.Namespace) -> int:
    stale = pin_status(load_registry())
    for protocol, _index, target, pinned, actual in stale:
        print(f"STALE {protocol}: pin for {target} is {pinned[:12]}…, file is {actual[:12]}…")
    print(f"{len(stale)} stale pins")
    return 1 if stale else 0


def cmd_repin(_args: argparse.Namespace) -> int:
    print(f"rewrote {repin(load_registry())} pins")
    return 0


def cmd_show(_args: argparse.Namespace) -> int:
    counts = {token: 0 for token in PLACEHOLDERS.values()}
    for path in configurable_files():
        text = path.read_text(encoding="utf-8")
        for token in counts:
            counts[token] += text.count(token)
    for token, count in counts.items():
        print(f"{token:22s} {count} occurrences")
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    replacements = {}
    for name, token in PLACEHOLDERS.items():
        value = getattr(args, name)
        if value is not None:
            replacements[token] = str(Path(value).expanduser().resolve())
    if not replacements:
        print("nothing to set; pass at least one of --data-root, --ltsf-data-root, --workspace, --benchmarks, --hf-cache")
        return 2
    changed = 0
    for path in configurable_files():
        text = path.read_text(encoding="utf-8")
        new = text
        for token in sorted(replacements, key=len, reverse=True):
            new = new.replace(token, replacements[token])
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed += 1
    print(f"rewrote placeholders in {changed} files")
    print(f"rewrote {repin(load_registry())} pins")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("repin").set_defaults(func=cmd_repin)
    sub.add_parser("show").set_defaults(func=cmd_show)
    setter = sub.add_parser("set")
    setter.add_argument("--data-root")
    setter.add_argument("--ltsf-data-root")
    setter.add_argument("--workspace")
    setter.add_argument("--benchmarks")
    setter.add_argument("--hf-cache")
    setter.set_defaults(func=cmd_set)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
