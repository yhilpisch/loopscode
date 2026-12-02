<img src="https://theaiengineer.dev/tae_logo_gw_flatter.png" alt="The AI Engineer logo" width="35%" align="right">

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
- `tools/README.md` — validator options and execution details.
- `requirements.txt` — dependencies for scripts, tests, and notebooks.

## Getting Started

Use Python 3.11 or newer. On macOS or Linux, create an environment and install
the dependencies from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In Windows PowerShell, use the following setup commands instead:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run a chapter example:

```bash
python code/chapters/ch09_bounded_retrieval_demo.py
```

Run the bounded graph and intervention example:

```bash
python code/chapters/ch14_graph_engineering_demo.py
```

It demonstrates required evidence joins, artifact lineage, blocked acceptance,
and host-owned stop/correction checks. The example runs offline and sequentially;
it does not add a framework, a concurrent scheduler, or another notebook lab.

Run the complete test suite:

```bash
python -m pytest code/ -q
```

Run the repository validators:

```bash
python tools/validate_code.py
python tools/validate_notebooks.py
```

See [tools/README.md](tools/README.md) for static-only options, timeout
controls, and execution details.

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

The materials in this repository are provided strictly for illustrative and
educational purposes and are supplied on an “as is” and “as available” basis.
To the maximum extent permitted by applicable law:

- No warranties or guarantees of any kind are made, whether express or implied,
  including warranties of accuracy, completeness, non-infringement,
  merchantability, or fitness for a particular purpose.
- The authors and contributors are not liable for any direct, indirect,
  incidental, special, consequential, exemplary, or punitive damages arising
  from or relating to the use of, reliance on, or inability to use these
  materials, even if advised of the possibility of such damages.
- The code and examples are not financial, legal, engineering, or other
  professional advice. You are solely responsible for verifying correctness,
  applying appropriate security, privacy, and safety safeguards, and complying
  with applicable laws and regulations.
- External links, datasets, and third-party libraries are subject to their own
  licenses and terms; availability and behavior may change without notice.
- Product names, logos, and brands are property of their respective owners;
  use here is for identification purposes only and does not imply endorsement.

Software dependencies evolve over time; version changes can affect behavior or
break examples. Pin versions where reproducibility is critical and run tests
appropriate for your use case.

Copyright © Dr. Yves J. Hilpisch | The Python Quants GmbH  
All rights reserved.
AI-assisted with different LLMs.

<img src="https://theaiengineer.dev/tae_logo_gw_flatter.png" alt="The AI Engineer logo" width="35%" align="right">
