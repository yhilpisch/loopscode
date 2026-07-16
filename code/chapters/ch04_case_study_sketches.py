"""The AI Engineering Stack.
Chapter 4 - The Three Running Case Studies.

Minimal starting-point sketches for each recurring case study.
Each sketch represents the simplest implementation that uses the
building blocks from Chapters 1 through 3: plain model calls,
structured outputs, tools, retrieval, state, and control flow.

Run from the project root:

    python code/chapters/ch04_case_study_sketches.py

The script does not make live API calls by default. Set the
RUN_LIVE environment variable to 1 and ensure OPENAI_API_KEY is
set to exercise the model-backed paths.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

    client: OpenAI | None = OpenAI()
else:
    client = None

MODEL = "gpt-5-nano"
SHORT_WINDOW = 5
LONG_WINDOW = 20

# ------------------------------------------------------------------
# Case Study 1: Research and Knowledge Workflow
# ------------------------------------------------------------------

CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_quote": {"type": "string"},
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                },
                "required": ["claim", "source_quote", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "claims"],
    "additionalProperties": False,
}


def research_starting_point(document: str) -> dict:
    """Summarize a document and extract key claims.

    This is the simplest research workflow: a single structured model
    call that produces a summary plus a list of extracted claims with
    source quotes and confidence labels.
    """
    if not RUN_LIVE or client is None:
        return {
            "summary": "[sketch] Document summary would appear here.",
            "claims": [
                {
                    "claim": "[sketch] First extracted claim.",
                    "source_quote": "[sketch] Supporting quote.",
                    "confidence": "high",
                },
            ],
        }

    response = client.responses.create(
        model=MODEL,
        input=(
            f"Summarize the following document and extract its key "
            f"claims. For each claim, include a short source quote "
            f"and a confidence label (high, medium, low).\n\n"
            f"Document:\n{document}"
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": "claims",
                "schema": CLAIMS_SCHEMA,
                "strict": True,
            }
        },
        max_output_tokens=1000,
    )
    result = json.loads(response.output_text)
    validate_source_quotes(result, document)
    return result


def validate_source_quotes(result: dict, document: str) -> None:
    """Reject extracted quotations that are absent from the source text."""
    for item in result["claims"]:
        if item["source_quote"] not in document:
            raise ValueError(
                "A source quote is not present in the document."
            )


# ------------------------------------------------------------------
# Case Study 2: Software Engineering Workflow
# ------------------------------------------------------------------

CODE_FIX_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "proposed_fix": {"type": "string"},
        "risk_level": {
            "type": "string",
            "enum": ["low", "medium", "high"],
        },
    },
    "required": ["diagnosis", "proposed_fix", "risk_level"],
    "additionalProperties": False,
}


def software_engineering_starting_point(
    file_content: str, issue_description: str
) -> dict:
    """Diagnose a code issue and propose a fix.

    The starting point reads a file's content and asks the model to
    diagnose a reported issue and propose a fix with a risk assessment.
    No tools are called yet; the file content is supplied directly.
    """
    if not RUN_LIVE or client is None:
        return {
            "diagnosis": "[sketch] Diagnosis would appear here.",
            "proposed_fix": "[sketch] Proposed code fix.",
            "risk_level": "low",
        }

    response = client.responses.create(
        model=MODEL,
        input=(
            f"A developer reports the following issue:\n"
            f"{issue_description}\n\n"
            f"Here is the current file content:\n\n"
            f"{file_content}\n\n"
            f"Diagnose the issue, propose a fix, and assess the risk "
            f"level (low, medium, high)."
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": "code_fix",
                "schema": CODE_FIX_SCHEMA,
                "strict": True,
            }
        },
        max_output_tokens=1000,
    )
    return json.loads(response.output_text)


# ------------------------------------------------------------------
# Case Study 3: Quantitative Analysis and Trading-Signal Workflow
# ------------------------------------------------------------------


@dataclass
class SignalState:
    """Working state for the quantitative analysis starting point."""

    prices: list[float] = field(default_factory=list)
    window: int = LONG_WINDOW
    short_ma: float = 0.0
    long_ma: float = 0.0
    signal: str = "neutral"
    interpretation: str = ""


def compute_moving_average(prices: list[float], window: int) -> float:
    """Compute a simple moving average."""
    if window <= 0:
        raise ValueError("window must be positive")
    if len(prices) < window:
        raise ValueError("not enough prices for the requested window")
    return sum(prices[-window:]) / window


def quantitative_starting_point(
    prices: list[float], window: int = LONG_WINDOW
) -> SignalState:
    """Compute a moving-average signal from a price series.

    The starting point is deterministic: it computes short and long
    moving averages and emits a buy, sell, or neutral signal. The
    model is used only for interpretation, not for the computation.
    """
    if window <= SHORT_WINDOW:
        raise ValueError("long window must exceed the short window")
    state = SignalState(prices=prices, window=window)
    state.short_ma = compute_moving_average(prices, window=SHORT_WINDOW)
    state.long_ma = compute_moving_average(prices, window=window)

    if state.short_ma > state.long_ma:
        state.signal = "buy"
    elif state.short_ma < state.long_ma:
        state.signal = "sell"
    else:
        state.signal = "neutral"

    if RUN_LIVE and client is not None:
        response = client.responses.create(
            model=MODEL,
            input=(
                f"A quantitative signal produced the following "
                f"result: short MA = {state.short_ma:.4f}, "
                f"long MA = {state.long_ma:.4f}, "
                f"signal = {state.signal}. "
                f"Provide a one-sentence interpretation."
            ),
            max_output_tokens=200,
        )
        state.interpretation = response.output_text
    else:
        state.interpretation = (
            f"[sketch] Short MA ({state.short_ma:.4f}) vs "
            f"long MA ({state.long_ma:.4f}) yields a "
            f"{state.signal} signal."
        )

    return state


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------

SAMPLE_DOCUMENT = (
    "A 2027 study of transformer-based models found that "
    "structured output schemas reduce parsing failures by 40 percent "
    "compared to free-form text. The study evaluated 500 prompts "
    "across three model sizes and concluded that strict schemas "
    "benefit smaller models most."
)

SAMPLE_CODE = (
    "def calculate_average(values):\n"
    "    total = 0\n"
    "    for v in values:\n"
    "        total += v\n"
    "    return total / len(values)\n"
)

SAMPLE_ISSUE = "The function crashes when given an empty list."

SAMPLE_PRICES = [
    100.0, 101.2, 102.5, 101.8, 103.1, 104.3, 103.9, 105.2,
    106.0, 105.5, 107.1, 108.3, 107.8, 109.0, 110.2, 109.5,
    111.0, 112.3, 111.8, 113.1, 114.0, 113.5, 115.2, 116.0,
]


def main() -> None:
    """Run all three starting-point sketches and print results."""
    print("=" * 60)
    print("Case Study 1: Research and Knowledge Workflow")
    print("=" * 60)
    result = research_starting_point(SAMPLE_DOCUMENT)
    print(json.dumps(result, indent=2))

    print()
    print("=" * 60)
    print("Case Study 2: Software Engineering Workflow")
    print("=" * 60)
    result = software_engineering_starting_point(
        SAMPLE_CODE, SAMPLE_ISSUE
    )
    print(json.dumps(result, indent=2))

    print()
    print("=" * 60)
    print("Case Study 3: Quantitative Analysis Workflow")
    print("=" * 60)
    state = quantitative_starting_point(SAMPLE_PRICES)
    print(f"  Short MA : {state.short_ma:.4f}")
    print(f"  Long MA  : {state.long_ma:.4f}")
    print(f"  Signal   : {state.signal}")
    print(f"  Interpretation: {state.interpretation}")


if __name__ == "__main__":
    main()
