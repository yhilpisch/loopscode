# Validation Tools

Run these validators from the companion repository root with the documented
Python 3.11+ environment activated. They use offline defaults and do not
exercise live OpenAI or OANDA integrations.

## Python Code

Validate syntax and run the complete colocated pytest suite:

```bash
python tools/validate_code.py
```

The validator compiles every Python file under `code/` and then runs
`python -m pytest code -q`. To perform only the syntax check:

```bash
python tools/validate_code.py --skip-pytest
```

Compilation may create ignored `__pycache__/` directories. The test suite uses
recorded fixtures and temporary paths for stateful examples.

## Notebooks

Validate and execute every curated notebook from a fresh kernel:

```bash
python tools/validate_notebooks.py
```

The validator checks the exact notebook allowlist, embedded TAE logos, author
and AI-assistance attribution, empty committed outputs, and cleared execution
counts. It executes each notebook in memory from the repository root and does
not write outputs or execution counts back to the tracked files. A temporary
Matplotlib configuration directory keeps execution independent of local GUI
settings.

For structural checks without starting kernels:

```bash
python tools/validate_notebooks.py --skip-execute
```

The default timeout is 180 seconds per notebook code cell. Override it when a
slower environment needs an explicit, bounded allowance:

```bash
python tools/validate_notebooks.py --timeout 300
```

A nonzero exit status indicates a failed check or notebook execution. Runtime
caches, notebook outputs, credentials, and generated state remain excluded by
the repository's `.gitignore`.
