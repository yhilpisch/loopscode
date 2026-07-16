"""The AI Engineering Stack.
Chapter 6 - Prompt Patterns That Generalize.

Demonstrates reusable prompt patterns: decomposition, planning,
critique, self-checking, few-shot prompting, structured reasoning
interfaces, tool-use prompts, and reusable templates.

Run from the project root:

    python code/chapters/ch06_prompt_patterns_demo.py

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
from dataclasses import dataclass
from typing import Any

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


def _call(
    instructions: str,
    input_text: str,
    schema: dict[str, Any] | None = None,
    max_tokens: int = 600,
) -> str | dict[str, Any]:
    """Make a Responses API call with optional structured output."""
    assert client is not None  # noqa: S101  # guarded by RUN_LIVE
    kwargs: dict[str, Any] = {
        "model": MODEL,
        "instructions": instructions,
        "input": input_text,
        "max_output_tokens": max_tokens,
    }
    if schema is not None:
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": schema["name"],
                "schema": schema["schema"],
                "strict": True,
            }
    }
    response = client.responses.create(**kwargs)
    if response.status != "completed":
        reason = getattr(response.incomplete_details, "reason", None)
        raise RuntimeError(f"Response did not complete: {reason}")
    if not response.output_text:
        raise RuntimeError(
            "Response completed without output text; inspect for refusal."
        )
    if schema is not None:
        return json.loads(response.output_text)
    return response.output_text


# ------------------------------------------------------------------
# Schemas used across the pattern demonstrations
# ------------------------------------------------------------------
SIGNAL_REVIEW_SCHEMA = {
    "name": "signal_review",
    "schema": {
        "type": "object",
        "properties": {
            "diagnostics_considered": {
                "type": "array",
                "items": {"type": "string"},
            },
            "anomalies_found": {
                "type": "array",
                "items": {"type": "string"},
            },
            "inference": {"type": "string"},
            "conclusion": {
                "type": "object",
                "properties": {
                    "signal": {
                        "type": "string",
                        "enum": ["buy", "sell", "neutral"],
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": [
                    "signal", "confidence", "rationale",
                ],
                "additionalProperties": False,
            },
        },
        "required": [
            "diagnostics_considered",
            "anomalies_found",
            "inference",
            "conclusion",
        ],
        "additionalProperties": False,
    },
}

CODE_FIX_SCHEMA = {
    "name": "code_fix",
    "schema": {
        "type": "object",
        "properties": {
            "root_cause": {"type": "string"},
            "files_to_change": {
                "type": "array",
                "items": {"type": "string"},
            },
            "test_cases": {
                "type": "array",
                "items": {"type": "string"},
            },
            "risks": {"type": "string"},
            "fix_description": {"type": "string"},
            "risk_level": {
                "type": "string",
                "enum": ["low", "medium", "high"],
            },
        },
        "required": [
            "root_cause", "files_to_change", "test_cases",
            "risks", "fix_description", "risk_level",
        ],
        "additionalProperties": False,
    },
}

CRITIQUE_SCHEMA = {
    "name": "critique",
    "schema": {
        "type": "object",
        "properties": {
            "criteria": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "criterion": {"type": "string"},
                        "verdict": {
                            "type": "string",
                            "enum": [
                                "pass", "fail", "concern",
                            ],
                        },
                        "explanation": {"type": "string"},
                    },
                    "required": [
                        "criterion", "verdict", "explanation",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["criteria"],
        "additionalProperties": False,
    },
}


def validate_signal_review(
    review: dict[str, Any],
    expected_signal: str,
) -> None:
    """Reject a rationale record that changes a computed signal."""
    conclusion = review.get("conclusion")
    signal = conclusion.get("signal") if isinstance(conclusion, dict) else None
    if signal != expected_signal:
        raise ValueError(
            "Review changed the deterministic signal: "
            f"expected {expected_signal!r}, got {signal!r}."
        )


# ------------------------------------------------------------------
# Reusable template system
# ------------------------------------------------------------------
@dataclass
class PromptTemplate:
    """A parameterized prompt template that encodes a pattern."""

    name: str
    instructions: str
    input_template: str
    schema: dict[str, Any] | None = None

    def render(
        self,
        input_text: str,
        **placeholders: str,
    ) -> tuple[str, str]:
        """Render the template with task-specific content."""
        rendered = self.input_template.format(
            input=input_text, **placeholders
        )
        return self.instructions, rendered


# ------------------------------------------------------------------
# Pattern 1: Decomposition
# ------------------------------------------------------------------
DECOMPOSE_INSTR = (
    "You are a research analyst. Identify the main sections of "
    "the document below and return a JSON list of their exact heading "
    "text. Do not summarize. Do not extract claims. Return only "
    "headings that occur verbatim in the document."
)

DECOMPOSE_INPUT = (
    "Document: {input}\n\n"
    "Return a JSON array of heading strings."
)


def decomposition_demo() -> None:
    """Show the decomposition pattern for research extraction."""
    print("\n=== Decomposition ===\n")
    sample_doc = (
        "Abstract: We study MA crossover signals. "
        "Methodology: We backtest 10 years of data. "
        "Results: The Sharpe ratio is 1.2. "
        "Conclusion: The signal has modest predictive value."
    )
    tmpl = PromptTemplate(
        name="decompose_sections",
        instructions=DECOMPOSE_INSTR,
        input_template=DECOMPOSE_INPUT,
    )
    instructions, rendered = tmpl.render(sample_doc)
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(instructions, rendered)
        print(f"\n--- Decomposition output ---\n{result}")
    else:
        print("[sketch] Set RUN_LIVE=1 to see the decomposition.")


# ------------------------------------------------------------------
# Pattern 2: Planning
# ------------------------------------------------------------------
PLAN_INSTR = (
    "You are a senior code reviewer. Before proposing a fix, "
    "produce a plan with: (1) root cause, (2) files to change, "
    "(3) test cases the fix must pass, (4) risks. After the plan, "
    "write the fix as a structured response."
)

PLAN_INPUT = (
    "Issue: {input}\n\n"
    "Code context: {code_context}\n"
    "Produce a structured response with the plan and fix."
)


def planning_demo() -> None:
    """Show the planning pattern for code diagnosis."""
    print("\n=== Planning ===\n")
    issue = (
        "The signal-scoring function returns NaN when the "
        "input array is empty."
    )
    code_ctx = (
        "def score_signals(prices, window):\n"
        "    ma = prices.rolling(window).mean()\n"
        "    return (prices - ma) / ma  # NaN when empty"
    )
    tmpl = PromptTemplate(
        name="plan_code_fix",
        instructions=PLAN_INSTR,
        input_template=PLAN_INPUT,
        schema=CODE_FIX_SCHEMA,
    )
    instructions, rendered = tmpl.render(
        issue, code_context=code_ctx
    )
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(
            instructions, rendered, schema=CODE_FIX_SCHEMA
        )
        print(f"\n--- Planned fix ---\n{json.dumps(result, indent=2)}")
    else:
        print("[sketch] Set RUN_LIVE=1 to see the planned fix.")


# ------------------------------------------------------------------
# Pattern 3: Critique
# ------------------------------------------------------------------
CRITIQUE_INSTR = (
    "You are a skeptical code reviewer. Critique the fix below "
    "against these criteria: (1) Does it address the root cause? "
    "(2) Does it introduce new risks? (3) Are test recommendations "
    "sufficient? (4) Is the risk level accurate? List each "
    "criterion with verdict pass, fail, or concern and a "
    "one-sentence explanation. Do not rewrite the fix."
)

CRITIQUE_INPUT = (
    "Proposed fix:\n{input}\n\n"
    "Original issue: {issue}\n"
    "Produce the critique as a structured response."
)


def critique_demo() -> None:
    """Show the critique pattern: generate then review."""
    print("\n=== Critique ===\n")
    fix = (
        "Root cause: division by NaN when prices is empty. "
        "Fix: add a guard clause returning 0.0 for empty input. "
        "Risk level: low."
    )
    issue = "Signal-scoring returns NaN on empty input."
    tmpl = PromptTemplate(
        name="critique_fix",
        instructions=CRITIQUE_INSTR,
        input_template=CRITIQUE_INPUT,
        schema=CRITIQUE_SCHEMA,
    )
    instructions, rendered = tmpl.render(fix, issue=issue)
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(
            instructions, rendered, schema=CRITIQUE_SCHEMA
        )
        print(f"\n--- Critique ---\n{json.dumps(result, indent=2)}")
    else:
        print("[sketch] Set RUN_LIVE=1 to see the critique.")


# ------------------------------------------------------------------
# Pattern 4: Self-Checking
# ------------------------------------------------------------------
SELF_CHECK_INSTR = (
    "You are a quantitative signal reviewer. Structure your "
    "response as a review record with diagnostics_considered, "
    "anomalies_found, inference, and conclusion fields. Before "
    "returning, verify: (1) signal matches the deterministic "
    "signal, (2) confidence reflects data quality, (3) no "
    "live-trading recommendation. Revise any failing check."
)

SELF_CHECK_INPUT = (
    "Diagnostics: {input}\n"
    "Deterministic signal: {signal}\n"
    "Data quality notes: {data_notes}"
)


def self_checking_demo() -> None:
    """Show the self-checking pattern for signal review."""
    print("\n=== Self-Checking ===\n")
    diagnostics = (
        "short_ma=102.30, long_ma=100.10, data_points=18, "
        "expected_points=20, spread=0.04%"
    )
    tmpl = PromptTemplate(
        name="signal_review_self_check",
        instructions=SELF_CHECK_INSTR,
        input_template=SELF_CHECK_INPUT,
        schema=SIGNAL_REVIEW_SCHEMA,
    )
    instructions, rendered = tmpl.render(
        diagnostics,
        signal="buy",
        data_notes="2 missing data points in lookback window",
    )
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(
            instructions, rendered, schema=SIGNAL_REVIEW_SCHEMA
        )
        if not isinstance(result, dict):
            raise TypeError("Expected a structured signal review.")
        validate_signal_review(result, expected_signal="buy")
        print(f"\n--- Self-checked review ---\n")
        print(json.dumps(result, indent=2))
    else:
        print("[sketch] Set RUN_LIVE=1 to see the review.")


# ------------------------------------------------------------------
# Pattern 5: Few-Shot Prompting
# ------------------------------------------------------------------
FEW_SHOT_INSTR = (
    "You classify research claims by evidence strength. Return a "
    "JSON object with claim, label, and reason.\n\n"
    "Examples:\n"
    "Claim: The model achieves 99% accuracy.\n"
    "Evidence: No passage names a dataset or baseline.\n"
    "Label: unsupported\n"
    "Reason: The evidence does not substantiate the number.\n\n"
    "Claim: Backtests over 10 years show 1.2 Sharpe.\n"
    "Evidence: The result is in-sample with no held-out period.\n"
    "Label: weak\n"
    "Reason: The evidence does not test generalization.\n\n"
    "Claim: Live results over 3 months show 0.8% monthly return.\n"
    "Evidence: Broker statements contain the stated return.\n"
    "Label: supported\n"
    "Reason: The supplied primary record supports the value.\n\n"
    "Now classify the claims below with the same format."
)

FEW_SHOT_INPUT = "Claims:\n{input}"


def few_shot_demo() -> None:
    """Show the few-shot prompting pattern for classification."""
    print("\n=== Few-Shot Prompting ===\n")
    claims = (
        "Claim: The strategy beats the benchmark by 5%.\n"
        "Evidence: No benchmark table is supplied.\n\n"
        "Claim: Results generalize across regimes.\n"
        "Evidence: Testing covers one year and one regime."
    )
    tmpl = PromptTemplate(
        name="few_shot_classify",
        instructions=FEW_SHOT_INSTR,
        input_template=FEW_SHOT_INPUT,
    )
    instructions, rendered = tmpl.render(claims)
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(instructions, rendered)
        print(f"\n--- Few-shot output ---\n{result}")
    else:
        print("[sketch] Set RUN_LIVE=1 to see classification.")


# ------------------------------------------------------------------
# Pattern 6: Structured Reasoning Interface
# ------------------------------------------------------------------
REASONING_INSTR = (
    "You are a quantitative signal reviewer. Structure your "
    "response as a review record with: diagnostics_considered "
    "(list of diagnostic values examined), anomalies_found (list "
    "of anomalies or empty), inference (your interpretation), and "
    "conclusion (final signal, confidence, rationale). The "
    "conclusion must follow logically from the inference."
)

REASONING_INPUT = (
    "Diagnostics:\n{input}\n\n"
    "Produce the rationale record as a structured response."
)


def structured_reasoning_demo() -> None:
    """Show the structured reasoning interface pattern."""
    print("\n=== Structured Reasoning ===\n")
    diagnostics = (
        "deterministic_signal=buy, short_ma=102.30, "
        "long_ma=100.10, rsi=68, "
        "volume_trend=declining, data_points=20/20"
    )
    tmpl = PromptTemplate(
        name="structured_reasoning",
        instructions=REASONING_INSTR,
        input_template=REASONING_INPUT,
        schema=SIGNAL_REVIEW_SCHEMA,
    )
    instructions, rendered = tmpl.render(diagnostics)
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    if RUN_LIVE:
        result = _call(
            instructions, rendered, schema=SIGNAL_REVIEW_SCHEMA
        )
        if not isinstance(result, dict):
            raise TypeError("Expected a structured rationale record.")
        validate_signal_review(result, expected_signal="buy")
        print(f"\n--- Rationale record ---\n")
        print(json.dumps(result, indent=2))
    else:
        print("[sketch] Set RUN_LIVE=1 to see the chain.")


# ------------------------------------------------------------------
# Pattern 7: Tool-Use Prompts
# ------------------------------------------------------------------
TOOL_USE_INSTR = (
    "You have access to a tool called get_market_data that "
    "returns recent price data. Call this tool when the input "
    "does not include recent prices and the review requires them. "
    "Do not call the tool if prices are already provided. After "
    "receiving the result, incorporate the data into your "
    "diagnostics. If the tool call fails, note the failure in "
    "anomalies and return an insufficient-data verdict."
)

TOOL_USE_INPUT = (
    "Review request: {input}\n"
    "Available data: {available_data}"
)


def tool_use_demo() -> None:
    """Show the tool-use prompt pattern."""
    print("\n=== Tool-Use Prompts ===\n")
    review_request = "Review the short-term signal for EUR_USD."
    available_data = "No recent price data in the input."
    tmpl = PromptTemplate(
        name="tool_use_review",
        instructions=TOOL_USE_INSTR,
        input_template=TOOL_USE_INPUT,
    )
    instructions, rendered = tmpl.render(
        review_request, available_data=available_data
    )
    print(f"Instructions:\n{instructions}")
    print(f"\nInput:\n{rendered}")
    print("[sketch] Tool-use requires a tool definition; see Ch3.")


# ------------------------------------------------------------------
# Packaging: Reusable Template System
# ------------------------------------------------------------------
def template_demo() -> None:
    """Show the reusable template system."""
    print("\n=== Reusable Templates ===\n")
    review_template = PromptTemplate(
        name="signal_review_self_check",
        instructions=SELF_CHECK_INSTR,
        input_template=SELF_CHECK_INPUT,
        schema=SIGNAL_REVIEW_SCHEMA,
    )
    print(f"Template name: {review_template.name}")
    print(f"\nInstructions (fixed):\n{review_template.instructions}")
    print("\nInput template (parameterized):")
    print(review_template.input_template)
    print(f"\nSchema: {review_template.schema['name']}")
    instructions, rendered = review_template.render(
        "short_ma=102.3, long_ma=100.1, data_points=20/20",
        signal="buy",
        data_notes="All data points present",
    )
    print(f"\n--- Rendered input ---\n{rendered}")
    print("\nThe template fixes the pattern; the call fills slots.")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main() -> None:
    """Run all prompt-pattern demonstrations."""
    print("Chapter 6 - Prompt Patterns Demo")
    print(f"RUN_LIVE = {RUN_LIVE}")
    print(f"MODEL    = {MODEL}")
    decomposition_demo()
    planning_demo()
    critique_demo()
    self_checking_demo()
    few_shot_demo()
    structured_reasoning_demo()
    tool_use_demo()
    template_demo()
    print("\nDone.")


if __name__ == "__main__":
    main()
