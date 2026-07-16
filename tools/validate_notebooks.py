#!/usr/bin/env python3
"""Validate and optionally execute the curated companion notebooks."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_NAMES = (
    "01_prompt_evaluation_lab.ipynb",
    "02_context_and_retrieval_lab.ipynb",
    "03_capstone_replay_lab.ipynb",
)
LOGO_NAME = "tae_logo_white.png"
AI_NOTE = "AI-assisted with different LLMs."


def validate_structure(path: Path) -> nbformat.NotebookNode:
    """Return a notebook after checking the shared presentation contract."""
    notebook = nbformat.read(path, as_version=4)
    if not notebook.cells:
        raise ValueError(f"{path.name}: notebook has no cells")
    first = notebook.cells[0]
    last = notebook.cells[-1]
    for position, cell in (("first", first), ("last", last)):
        if cell.cell_type != "markdown":
            raise ValueError(f"{path.name}: {position} cell must be markdown")
        if f"attachment:{LOGO_NAME}" not in cell.source:
            raise ValueError(f"{path.name}: {position} cell lacks embedded logo")
        if LOGO_NAME not in cell.get("attachments", {}):
            raise ValueError(f"{path.name}: {position} logo is not embedded")
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    if "Dr. Yves J. Hilpisch" not in markdown or AI_NOTE not in markdown:
        raise ValueError(f"{path.name}: author or AI note is missing")
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if cell.get("outputs"):
            raise ValueError(f"{path.name}: committed code output must be empty")
        if cell.get("execution_count") is not None:
            raise ValueError(f"{path.name}: execution counts must be cleared")
    return notebook


def execute_notebook(
    notebook: nbformat.NotebookNode,
    path: Path,
    timeout: int,
) -> None:
    """Execute one notebook in memory from the repository root."""
    with tempfile.TemporaryDirectory(prefix="loops-nb-") as cache_dir:
        old_config = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache_dir
        try:
            client = NotebookClient(
                notebook,
                timeout=timeout,
                kernel_name="python3",
                resources={"metadata": {"path": str(ROOT)}},
            )
            client.execute()
        except Exception as exc:
            raise RuntimeError(f"{path.name}: execution failed") from exc
        finally:
            if old_config is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old_config


def main() -> int:
    """Validate every allowlisted notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-execute",
        action="store_true",
        help="Run structural checks without starting kernels",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Maximum seconds per notebook code cell",
    )
    args = parser.parse_args()

    notebook_dir = ROOT / "notebooks"
    actual = {path.name for path in notebook_dir.glob("*.ipynb")}
    expected = set(NOTEBOOK_NAMES)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"notebook allowlist mismatch: missing={missing}, extra={extra}")

    for name in NOTEBOOK_NAMES:
        path = notebook_dir / name
        notebook = validate_structure(path)
        print(f"Validated structure: {path.relative_to(ROOT)}")
        if not args.skip_execute:
            execute_notebook(notebook, path, args.timeout)
            print(f"Executed cleanly: {path.relative_to(ROOT)}")
    print("Notebook validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
