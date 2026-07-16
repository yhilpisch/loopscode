# The AI Engineering Stack — Code Companion

**Prompt, Context, Harness, and Loop**

**Dr. Yves J. Hilpisch**  
**AI-assisted with different LLMs.**

This repository is the executable companion to the book *The AI Engineering
Stack*. It contains runnable chapter examples, regression tests, and a small
set of optional notebook labs. The book remains complete on its own; this
repository provides a practical environment for reproducing and extending its
engineering patterns.

The canonical source for these assets is the private book project in
`loops/`. This repository is a derived synchronization target and should not
receive hand-written fixes. Changes belong in `loops/` first and are exported
with its synchronization tool.

## Contents

- `code/chapters/` — runnable chapter demonstrations and colocated pytest tests.
- `code/figures/` — generators for data-backed book figures, when present.
- `notebooks/` — three optional, curated labs described below.
- `tools/validate_code.py` — syntax and pytest validation for Python assets.
- `tools/validate_notebooks.py` — notebook structure and clean-kernel execution.
- `requirements.txt` — dependencies for scripts, tests, and notebooks.

## Getting Started

Use Python 3.11 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run a chapter example:

```bash
python code/chapters/ch09_bounded_retrieval_demo.py
```

Run the complete test suite:

```bash
python -m pytest code/ -q
```

Run the repository validators:

```bash
python tools/validate_code.py
python tools/validate_notebooks.py
```

## Optional Notebook Labs

The notebooks are deliberately separate from the book narrative. They are
optional interactive labs, not alternate chapter implementations, and the
book does not require them. Each notebook imports the tested chapter modules
under `code/chapters/`; authoritative logic stays in those modules.

1. `01_prompt_evaluation_lab.ipynb` explores candidate scoring, protected
   slices, held-out promotion gates, and evaluation budgets.
2. `02_context_and_retrieval_lab.ipynb` explores context allocation,
   provenance, quarantine, and bounded iterative retrieval.
3. `03_capstone_replay_lab.ipynb` replays deterministic analytical and
   evaluation stages of the offline capstone without importing an execution
   gateway.

Start Jupyter from the repository root so imports resolve consistently:

```bash
jupyter lab
```

Then open a notebook under `notebooks/` and run it from top to bottom. All
default paths are deterministic and offline. No notebook requires an API key,
loads local credentials, places an order, or exposes a live-account path.

## Validation and Reproducibility

Notebook validation checks branding, metadata, empty committed outputs, and
execution from a fresh kernel. The validator executes notebooks in memory and
does not write generated outputs back to the tracked files.

The examples use recorded fixtures, synthetic data, explicit bounds, and local
random seeds where appropriate. A few chapter scripts contain opt-in API paths,
but those paths remain disabled unless the documented environment switches and
credentials are supplied deliberately.

## Safety Boundary

The Part VII capstone is educational and offline by default. Its autonomous
boundary ends at durable order candidates. Any OANDA material is restricted to
the fxTrade Practice environment, requires explicit operator approval, and is
separate from the notebooks. No live-account implementation exists.

## Disclaimer

These materials are provided for educational purposes on an “as is” basis.
They are not financial, legal, engineering, or other professional advice. You
are responsible for verifying results, applying appropriate safeguards, and
complying with applicable laws and third-party terms. Software and external
services change over time; pin dependencies where strict reproducibility is
required.

Copyright © Dr. Yves J. Hilpisch | The Python Quants GmbH  
AI-assisted with different LLMs.
