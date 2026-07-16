#!/usr/bin/env python3
"""Validate the companion Python assets from the repository root."""

from __future__ import annotations

import argparse
import py_compile
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def compile_sources() -> int:
    """Compile every tracked Python source and return the file count."""
    files = sorted((ROOT / "code").rglob("*.py"))
    if not files:
        raise RuntimeError("no Python files found under code/")
    for path in files:
        py_compile.compile(str(path), doraise=True)
    return len(files)


def run_pytest() -> None:
    """Run the complete colocated test suite."""
    command = [sys.executable, "-m", "pytest", "code", "-q"]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    """Run syntax validation and, unless skipped, pytest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Compile sources without running pytest",
    )
    args = parser.parse_args()

    count = compile_sources()
    print(f"Compiled {count} Python files.")
    if not args.skip_pytest:
        run_pytest()
    print("Code validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
