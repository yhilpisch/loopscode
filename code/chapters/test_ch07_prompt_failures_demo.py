"""The AI Engineering Stack.
Chapter 7 - Prompt Failure Modes and Evaluation.

Regression tests for semantic and grounding checks in the prompt-evaluation
harness.

Run from the project root:

    python -m pytest code/chapters/test_ch07_prompt_failures_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch07_prompt_failures_demo as demo  # noqa: E402


def test_sketch_outputs_pass_each_contract():
    contracts = [
        demo.RESEARCH_CONTRACT,
        demo.CODE_FIX_CONTRACT,
        demo.SIGNAL_REVIEW_CONTRACT,
    ]
    for contract in contracts:
        results = demo.evaluate_prompt(contract)
        assert all(not result["checks"] for result in results)


def test_semantic_check_rejects_changed_signal():
    golden = demo.SIGNAL_REVIEW_CONTRACT.golden_set[0]
    output = json.dumps(
        {
            "signal": "sell",
            "confidence": "medium",
            "rationale": "momentum, volatility, and volume",
        }
    )
    failures = demo.check_output(output, golden)
    assert any("field 'signal'" in failure for failure in failures)


def test_grounding_check_rejects_nonverbatim_quote():
    golden = demo.RESEARCH_CONTRACT.golden_set[0]
    output = json.dumps(
        [
            {
                "claim": "The sampling method reduced error by 15%",
                "source_quote": "error fell by fifteen percent",
                "confidence": "high",
            }
        ]
    )
    failures = demo.check_output(output, golden)
    assert any("not verbatim source text" in failure for failure in failures)


def test_item_count_check_accepts_empty_extraction():
    golden = demo.RESEARCH_CONTRACT.golden_set[1]
    assert demo.check_output("[]", golden) == []
