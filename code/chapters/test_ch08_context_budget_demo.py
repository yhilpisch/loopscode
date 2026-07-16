"""The AI Engineering Stack.
Chapter 8 - Context as an Engineered Resource.

Regression tests for context budgeting, quarantine, compression, and explicit
claim-conflict detection.

Run from the project root:

    python -m pytest code/chapters/test_ch08_context_budget_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch08_context_budget_demo as demo  # noqa: E402


def item(source: str, tokens: int, **kwargs) -> demo.ContextItem:
    """Build a candidate with neutral scoring defaults."""
    return demo.ContextItem(
        source=source,
        content=kwargs.pop("content", source * 20),
        tokens=tokens,
        relevance=kwargs.pop("relevance", 0.5),
        recency_hours=kwargs.pop("recency_hours", 1.0),
        trust=kwargs.pop("trust", 0.5),
        **kwargs,
    )


def test_selector_reserves_fixed_input_once_and_skips_quarantine():
    candidates = [
        item("high", 40, relevance=1.0, trust=1.0),
        item("low", 40, relevance=0.1, trust=0.1),
        item("blocked", 10, quarantined=True, relevance=1.0),
    ]
    selected = demo.select_and_budget(
        candidates,
        input_budget=100,
        reserved_tokens=50,
    )
    assert [candidate.source for candidate in selected] == ["high"]


def test_selector_rejects_impossible_reserve():
    with pytest.raises(ValueError, match="exceed"):
        demo.select_and_budget([], input_budget=100, reserved_tokens=101)


def test_compression_rejects_nonpositive_budget_and_preserves_claim():
    candidate = item(
        "paper",
        100,
        claim_key="quarter_revenue",
        claim_value="10",
    )
    with pytest.raises(ValueError, match="positive"):
        demo.compress_item(candidate, max_tokens=0)
    compressed = demo.compress_item(candidate, max_tokens=25)
    assert compressed.tokens == 25
    assert compressed.claim_key == candidate.claim_key
    assert compressed.claim_value == candidate.claim_value


def test_conflicts_require_same_claim_key_and_different_values():
    items = [
        item("a", 10, claim_key="status", claim_value="open"),
        item("b", 10, claim_key="status", claim_value="closed"),
        item("c", 10, claim_key="owner", claim_value="team-a"),
    ]
    warnings = demo.detect_conflicts(items)
    assert len(warnings) == 1
    assert "status" in warnings[0]
