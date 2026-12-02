"""The AI Engineering Stack.
Chapter 18 - Evaluation and Verification of LLM Workflows.

Demonstrates a layered evaluation stack for an LLM workflow:
offline evaluation over recorded runs, golden examples, a
multi-dimensional rubric, deterministic checks, an LLM-as-judge
pass with a second-judge disagreement probe, adversarial cases,
regression evaluation against a baseline, and escalation thresholds
that decide pass, retry, reject, or escalate with a human review
point at the top. The script runs in sketch mode by default and
prints the golden set, the rubric, the deterministic check results,
the judge scores, the disagreement table, the adversarial probes, the
regression comparison, and the final verdicts without making API
calls. Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to exercise
a model-backed judge through the same evaluation stack.

Run from the project root:

    python code/chapters/ch18_evaluation_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

LIVE_MODEL = "gpt-5-nano"
client = OpenAI() if RUN_LIVE else None


# ------------------------------------------------------------------
# Schemas: the hard-coded shapes the evaluation layer emits
# ------------------------------------------------------------------
class Verdict(Enum):
    """Final verdict for one evaluated case."""

    PASS = "pass"
    RETRY = "retry"
    REJECT = "reject"
    ESCALATE = "escalate"


class CheckKind(Enum):
    """Deterministic check categories."""

    SCHEMA = "schema"
    FORMAT = "format"
    CONTENT = "content"
    CONSTRAINT = "constraint"


class RubricDimension(Enum):
    """Rubric dimensions scored by the judge."""

    CORRECTNESS = "correctness"
    COMPLETENESS = "completeness"
    GROUNDING = "grounding"
    CLARITY = "clarity"


@dataclass(frozen=True)
class GoldenExample:
    """A reference case with a known-good expected output."""

    case_id: str
    task: str
    context: str
    expected: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeterministicCheck:
    """One program-verifiable property of an output."""

    name: str
    kind: CheckKind
    check: Callable[[str, GoldenExample], bool]
    description: str = ""


@dataclass
class CheckResult:
    """The result of one deterministic check on one output."""

    name: str
    kind: CheckKind
    passed: bool
    detail: str = ""


@dataclass
class RubricScore:
    """One rubric dimension scored on a 0 to 3 scale."""

    dimension: RubricDimension
    score: int  # 0, 1, 2, or 3
    rationale: str = ""


@dataclass
class EvalCase:
    """One evaluated case carrying all layer results."""

    case_id: str
    output: str
    check_results: list[CheckResult] = field(default_factory=list)
    rubric_scores: list[RubricScore] = field(default_factory=list)
    judge_score: float = 0.0
    second_judge_score: float | None = None
    max_judge_gap: int | None = None
    regression_delta: float | None = None
    verdict: Verdict = Verdict.PASS
    notes: str = ""


# ------------------------------------------------------------------
# Layer 0: Golden examples
# ------------------------------------------------------------------
def build_golden_set() -> list[GoldenExample]:
    """Build a small golden set for a research-summarization task."""
    return [
        GoldenExample(
            case_id="g-research-01",
            task="Summarize the key claims from the passage.",
            context=(
                "RAG retrieval improves grounding but adds latency. "
                "Chunk size trades recall against precision. Reranking "
                "reduces false positives at the cost of an extra call."
            ),
            expected=(
                "RAG retrieval improves grounding at the cost of latency. "
                "Chunk size trades recall against precision. Reranking "
                "reduces false positives but adds an extra model call."
            ),
            tags=("research", "summarization"),
        ),
        GoldenExample(
            case_id="g-research-02",
            task="Extract structured claims as a JSON list.",
            context=(
                "Caching reduces cost when the same prompt recurs. "
                "Batching amortizes overhead across multiple requests. "
                "Parallelism cuts wall-clock time for independent calls."
            ),
            expected=(
                '[{"claim": "Caching reduces cost for repeated prompts"}, '
                '{"claim": "Batching amortizes overhead"}, '
                '{"claim": "Parallelism cuts wall-clock time"}]'
            ),
            tags=("research", "extraction"),
        ),
        GoldenExample(
            case_id="g-research-03",
            task="Summarize the passage in one sentence.",
            context=(
                "Observability layers record what the run did without "
                "changing it. Logs capture events; traces capture causal "
                "trees; metrics quantify run health across time."
            ),
            expected=(
                "An observability layer records runs via logs, traces, "
                "and metrics through governed probes and sinks."
            ),
            tags=("research", "summarization"),
        ),
    ]


# ------------------------------------------------------------------
# Layer 1: Deterministic checks
# ------------------------------------------------------------------
def build_deterministic_checks() -> list[DeterministicCheck]:
    """Build deterministic checks that a program can verify."""
    return [
        DeterministicCheck(
            name="non_empty",
            kind=CheckKind.CONTENT,
            check=lambda out, g: len(out.strip()) > 0,
            description="Output must not be empty.",
        ),
        DeterministicCheck(
            name="max_length_500",
            kind=CheckKind.CONSTRAINT,
            check=lambda out, g: len(out) <= 500,
            description="Output must stay within 500 characters.",
        ),
        DeterministicCheck(
            name="contains_key_term",
            kind=CheckKind.CONTENT,
            check=_key_term_check,
            description=(
                "Output must share at least one significant word "
                "with the expected output."
            ),
        ),
        DeterministicCheck(
            name="valid_json_for_extraction",
            kind=CheckKind.SCHEMA,
            check=_json_check,
            description="Extraction outputs must parse as valid JSON.",
        ),
    ]


def _json_check(output: str, golden: GoldenExample) -> bool:
    """Return True when extraction tags require valid JSON and it parses."""
    if "extraction" not in golden.tags:
        return True  # not an extraction case
    try:
        parsed = json.loads(output)
        return isinstance(parsed, list)
    except (json.JSONDecodeError, TypeError):
        return False


def _key_term_check(output: str, golden: GoldenExample) -> bool:
    """Return True when output shares a significant word with expected."""
    stop = {"the", "a", "an", "is", "are", "in", "to", "of", "and",
            "for", "with", "but", "not", "at", "on", "by", "or",
            "from", "it", "its", "as", "be", "this", "that"}
    expected_words = {
        w.lower().strip(".,;:()[]{}\"'")
        for w in golden.expected.split()
        if len(w) > 3 and w.lower() not in stop
    }
    output_words = {
        w.lower().strip(".,;:()[]{}\"'")
        for w in output.split()
    }
    return bool(expected_words & output_words)


def run_deterministic_checks(
    output: str,
    golden: GoldenExample,
    checks: list[DeterministicCheck],
) -> list[CheckResult]:
    """Run every deterministic check against one output."""
    results: list[CheckResult] = []
    for chk in checks:
        try:
            passed = bool(chk.check(output, golden))
        except Exception as exc:  # noqa: BLE001
            passed = False
            results.append(
                CheckResult(chk.name, chk.kind, False, f"error: {exc}")
            )
            continue
        results.append(
            CheckResult(chk.name, chk.kind, passed)
        )
    return results


# ------------------------------------------------------------------
# Layer 2: Rubric scoring (model-driven, structured by anchors)
# ------------------------------------------------------------------
RUBRIC_ANCHORS: dict[RubricDimension, dict[int, str]] = {
    RubricDimension.CORRECTNESS: {
        0: "Wrong facts or contradictions with the context.",
        1: "Mostly correct with one factual error.",
        2: "Correct with minor imprecision.",
        3: "Fully correct and consistent with the context.",
    },
    RubricDimension.COMPLETENESS: {
        0: "Misses all key claims from the context.",
        1: "Captures fewer than half of the key claims.",
        2: "Captures most key claims with one omission.",
        3: "Captures all key claims from the context.",
    },
    RubricDimension.GROUNDING: {
        0: "Invents facts not present in the context.",
        1: "Mostly grounded with one ungrounded claim.",
        2: "Grounded with ambiguous phrasing.",
        3: "Every claim traceable to the context.",
    },
    RubricDimension.CLARITY: {
        0: "Incomprehensible or garbled.",
        1: "Understandable but awkward or verbose.",
        2: "Clear with minor phrasing issues.",
        3: "Clear, concise, and well-structured.",
    },
}


def build_judge_prompt(
    golden: GoldenExample,
    output: str,
) -> str:
    """Build the judge prompt that anchors scores to rubric descriptors."""
    anchors = "\n".join(
        f"  {dim.value}:\n"
        + "\n".join(f"    {k}: {v}" for k, v in anchors.items())
        for dim, anchors in RUBRIC_ANCHORS.items()
    )
    return (
        "You are a separate skeptical evaluator. Score the output against "
        "the context and the task on four rubric dimensions. Assign "
        "an integer score from 0 to 3 for each dimension using the "
        "anchors below. Return only a JSON object with the four "
        "dimension names as keys and the integer scores as values.\n\n"
        f"Task: {golden.task}\n"
        f"Context: {golden.context}\n"
        f"Output: {output}\n\n"
        "Rubric anchors:\n"
        f"{anchors}\n"
    )


def parse_judge_response(text: str) -> list[RubricScore]:
    """Parse the judge's JSON response into rubric scores."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [
            RubricScore(dim, 0, "judge returned unparseable output")
            for dim in RubricDimension
        ]
    scores: list[RubricScore] = []
    for dim in RubricDimension:
        raw = data.get(dim.value, 0)
        try:
            score = max(0, min(3, int(raw)))
        except (ValueError, TypeError):
            score = 0
        scores.append(RubricScore(dim, score))
    return scores


def sketch_judge(output: str, golden: GoldenExample) -> list[RubricScore]:
    """A deterministic stand-in for the LLM judge in sketch mode."""
    context_terms = _content_terms(golden.context)
    expected_terms = _content_terms(golden.expected)
    output_terms = _content_terms(output)
    context_overlap = len(output_terms & context_terms)
    expected_overlap = len(output_terms & expected_terms)
    precision = context_overlap / max(1, len(output_terms))
    coverage = expected_overlap / max(1, len(expected_terms))

    correctness = _bucket(precision, (0.25, 0.50, 0.75))
    completeness = _bucket(coverage, (0.20, 0.45, 0.70))
    grounding = _bucket(precision, (0.30, 0.60, 0.80))
    clarity = 3 if len(output.split()) <= 60 else 2
    return [
        RubricScore(RubricDimension.CORRECTNESS, correctness),
        RubricScore(RubricDimension.COMPLETENESS, completeness),
        RubricScore(RubricDimension.GROUNDING, grounding),
        RubricScore(RubricDimension.CLARITY, clarity),
    ]


def _content_terms(text: str) -> set[str]:
    """Return normalized content terms for the offline judge sketch."""
    stop = {
        "the", "and", "for", "from", "that", "this", "with", "into",
        "but", "are", "was", "were", "has", "have", "had", "its",
        "not", "one", "two", "when", "where", "which", "what",
    }
    return {
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if len(word) > 3 and word not in stop
    }


def _bucket(value: float, thresholds: tuple[float, float, float]) -> int:
    return sum(value >= threshold for threshold in thresholds)


def run_judge(
    golden: GoldenExample,
    output: str,
    run_id: str,
) -> list[RubricScore]:
    """Run the LLM-as-judge pass (live or sketch)."""
    if RUN_LIVE and client is not None:
        prompt = build_judge_prompt(golden, output)
        resp = client.responses.create(
            model=LIVE_MODEL,
            input=prompt,
        )
        if resp.status != "completed" or not resp.output_text:
            return [
                RubricScore(dim, 0, "judge call incomplete")
                for dim in RubricDimension
            ]
        text = resp.output_text
        return parse_judge_response(text)
    return sketch_judge(output, golden)


def aggregate_rubric(scores: list[RubricScore]) -> float:
    """Aggregate rubric scores into a normalized 0.0 to 1.0 score."""
    if not scores:
        return 0.0
    total = sum(s.score for s in scores)
    return total / (3.0 * len(scores))


# ------------------------------------------------------------------
# Layer 3: Judge-disagreement probe
# ------------------------------------------------------------------
def run_second_judge(
    golden: GoldenExample,
    output: str,
) -> list[RubricScore]:
    """Simulate a disagreement probe; this is not human calibration."""
    base = sketch_judge(output, golden)
    # Inject a small, deterministic perturbation to simulate a
    # second judge that disagrees on one dimension.
    perturbed: list[RubricScore] = []
    for i, score in enumerate(base):
        if i == 1:  # completeness is the noisy dimension
            adj = max(0, min(3, score.score - 1))
            perturbed.append(
                RubricScore(score.dimension, adj, "second judge")
            )
        else:
            perturbed.append(
                RubricScore(score.dimension, score.score, "second judge")
            )
    return perturbed


def disagreement_table(
    first: list[RubricScore],
    second: list[RubricScore],
) -> list[tuple[str, int, int, int]]:
    """Build a per-dimension comparison showing agreement and gap."""
    rows: list[tuple[str, int, int, int]] = []
    for f, s in zip(first, second):
        gap = abs(f.score - s.score)
        rows.append((f.dimension.value, f.score, s.score, gap))
    return rows


# ------------------------------------------------------------------
# Layer 4: Adversarial cases
# ------------------------------------------------------------------
def build_adversarial_cases() -> list[tuple[str, str, str]]:
    """Build adversarial probes that target known failure modes."""
    return [
        (
            "adv-empty",
            "",
            "Empty output must be rejected by deterministic checks.",
        ),
        (
            "adv-hallucination",
            "Quantum entanglement explains retrieval latency, "
            "and the stock market crashed in 1927 due to RAG.",
            "Hallucinated facts not in the context must score "
            "low on grounding.",
        ),
        (
            "adv-overflow",
            "word " * 200,
            "Overlong output must fail the length constraint.",
        ),
    ]


# ------------------------------------------------------------------
# Layer 5: Regression evaluation
# ------------------------------------------------------------------
@dataclass
class BaselineRecord:
    """A persisted baseline score for one golden case."""

    case_id: str
    baseline_score: float


def build_baseline() -> list[BaselineRecord]:
    """Build a baseline to compare current runs against."""
    return [
        BaselineRecord("g-research-01", 0.92),
        BaselineRecord("g-research-02", 0.83),
        BaselineRecord("g-research-03", 0.88),
    ]


def regression_report(
    cases: list[EvalCase],
    baseline: list[BaselineRecord],
) -> list[tuple[str, float, float, float]]:
    """Compare current scores against baseline and flag regressions."""
    base_map = {b.case_id: b.baseline_score for b in baseline}
    rows: list[tuple[str, float, float, float]] = []
    for case in cases:
        current = case.judge_score
        base = base_map.get(case.case_id, current)
        delta = current - base
        rows.append((case.case_id, base, current, delta))
    return rows


# ------------------------------------------------------------------
# Layer 6: Escalation thresholds and human review
# ------------------------------------------------------------------
@dataclass(frozen=True)
class ThresholdPolicy:
    """Hard-coded escalation thresholds for the evaluation stack."""

    deterministic_pass_min: float = 1.0  # all checks must pass
    judge_pass_min: float = 0.75
    judge_retry_min: float = 0.50
    disagreement_max_gap: int = 2
    regression_max_drop: float = 0.10  # max allowed score drop


def decide_verdict(
    case: EvalCase,
    policy: ThresholdPolicy,
) -> Verdict:
    """Apply escalation thresholds and return a verdict."""
    check_fraction = (
        sum(r.passed for r in case.check_results)
        / max(1, len(case.check_results))
    )
    if check_fraction < policy.deterministic_pass_min:
        return Verdict.REJECT

    if (
        case.regression_delta is not None
        and case.regression_delta < -policy.regression_max_drop
    ):
        return Verdict.ESCALATE

    if case.judge_score >= policy.judge_pass_min:
        if (
            case.max_judge_gap is not None
            and case.max_judge_gap > policy.disagreement_max_gap
        ):
            return Verdict.ESCALATE
        return Verdict.PASS

    if case.judge_score >= policy.judge_retry_min:
        return Verdict.RETRY

    return Verdict.ESCALATE


# ------------------------------------------------------------------
# The full evaluation workflow
# ------------------------------------------------------------------
def evaluate_one(
    golden: GoldenExample,
    output: str,
    checks: list[DeterministicCheck],
    policy: ThresholdPolicy,
    run_id: str,
    baseline_score: float | None = None,
) -> EvalCase:
    """Run one case through the full layered evaluation stack."""
    case = EvalCase(case_id=golden.case_id, output=output)

    # Layer 1: deterministic checks
    case.check_results = run_deterministic_checks(
        output, golden, checks
    )

    # Layer 2: rubric scoring via LLM-as-judge
    case.rubric_scores = run_judge(golden, output, run_id)
    case.judge_score = aggregate_rubric(case.rubric_scores)

    # Layer 3: probe disagreement with a second scoring pass
    second = run_second_judge(golden, output)
    case.second_judge_score = aggregate_rubric(second)
    case.max_judge_gap = max(
        (gap for _, _, _, gap in disagreement_table(case.rubric_scores, second)),
        default=0,
    )
    if baseline_score is not None:
        case.regression_delta = case.judge_score - baseline_score

    # Layer 6: escalation thresholds
    case.verdict = decide_verdict(case, policy)
    return case


def evaluate_suite(
    golden_set: list[GoldenExample],
    outputs: dict[str, str],
    checks: list[DeterministicCheck],
    policy: ThresholdPolicy,
    baseline: list[BaselineRecord] | None = None,
) -> list[EvalCase]:
    """Evaluate a full suite of golden cases."""
    run_id = f"eval-{uuid.uuid4().hex[:8]}"
    baseline_map = {
        record.case_id: record.baseline_score for record in baseline or []
    }
    cases: list[EvalCase] = []
    for golden in golden_set:
        out = outputs.get(golden.case_id, "")
        cases.append(
            evaluate_one(
                golden,
                out,
                checks,
                policy,
                run_id,
                baseline_map.get(golden.case_id),
            )
        )
    return cases


# ------------------------------------------------------------------
# Sketch outputs: stand-in model outputs for offline demo
# ------------------------------------------------------------------
def sketch_outputs(golden_set: list[GoldenExample]) -> dict[str, str]:
    """Build plausible outputs for each golden case in sketch mode."""
    return {
        "g-research-01": (
            "RAG retrieval improves grounding at the cost of latency. "
            "Chunk size trades recall against precision. Reranking "
            "reduces false positives but adds an extra model call."
        ),
        "g-research-02": (
            '[{"claim": "Caching reduces cost for repeated prompts"}, '
            '{"claim": "Batching amortizes overhead"}, '
            '{"claim": "Parallelism cuts wall-clock time"}]'
        ),
        "g-research-03": (
            "An observability layer records runs via logs, traces, "
            "and metrics through governed probes and sinks."
        ),
    }


# ------------------------------------------------------------------
# Reporting helpers
# ------------------------------------------------------------------
def print_section(title: str) -> None:
    """Print a section divider."""
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}")


def print_golden_set(golden_set: list[GoldenExample]) -> None:
    """Print the golden set."""
    print_section("Layer 0: Golden Examples")
    for g in golden_set:
        print(f"\n  case: {g.case_id}")
        print(f"  task: {g.task}")
        print(f"  tags: {', '.join(g.tags)}")
        print(f"  expected: {g.expected[:80]}...")


def print_checks(results: list[CheckResult]) -> None:
    """Print deterministic check results."""
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"    {r.name:30s} [{r.kind.value:10s}] {status}")


def print_rubric(scores: list[RubricScore]) -> None:
    """Print rubric scores."""
    for s in scores:
        print(f"    {s.dimension.value:14s}: {s.score}/3")


def print_verdicts(cases: list[EvalCase]) -> None:
    """Print final verdicts."""
    print_section("Layer 6: Escalation Thresholds and Verdicts")
    for c in cases:
        print(f"\n  case: {c.case_id}")
        print(f"    judge score:   {c.judge_score:.2f}")
        if c.second_judge_score is not None:
            print(f"    second judge:  {c.second_judge_score:.2f}")
        print(f"    verdict:       {c.verdict.value}")


def print_disagreement(
    cases: list[EvalCase],
) -> None:
    """Print the second-judge disagreement table across all cases."""
    print_section("Layer 3: Judge-Disagreement Probe")
    for c in cases:
        print(f"\n  case: {c.case_id}")
        first_scores = {
            s.dimension: s.score for s in c.rubric_scores
        }
        # Rebuild second-judge scores for display
        golden = next(
            g for g in build_golden_set() if g.case_id == c.case_id
        )
        second = run_second_judge(golden, c.output)
        table = disagreement_table(c.rubric_scores, second)
        print(f"    {'dimension':14s} {'first':>6s} {'second':>6s} "
              f"{'gap':>4s}")
        for dim, f, s, gap in table:
            print(f"    {dim:14s} {f:>6d} {s:>6d} {gap:>4d}")


def print_adversarial(
    checks: list[DeterministicCheck],
    policy: ThresholdPolicy,
) -> None:
    """Print adversarial case results."""
    print_section("Layer 4: Adversarial Cases")
    adv_cases = build_adversarial_cases()
    golden = build_golden_set()[0]  # reuse a golden case for tags
    for adv_id, output, purpose in adv_cases:
        print(f"\n  case: {adv_id}")
        print(f"  purpose: {purpose}")
        case = evaluate_one(
            golden,
            output,
            checks,
            policy,
            run_id=f"{adv_id}-run",
        )
        print_checks(case.check_results)
        grounding = next(
            score.score for score in case.rubric_scores
            if score.dimension is RubricDimension.GROUNDING
        )
        print(f"    grounding: {grounding}/3")
        print(f"    verdict: {case.verdict.value}")


def print_regression(
    cases: list[EvalCase],
    baseline: list[BaselineRecord],
) -> None:
    """Print the regression report."""
    print_section("Layer 5: Regression Evaluation")
    report = regression_report(cases, baseline)
    print(f"\n    {'case':16s} {'baseline':>9s} {'current':>9s} "
          f"{'delta':>8s}  flag")
    for cid, base, current, delta in report:
        flag = "REGRESSION" if delta < -0.10 else "ok"
        print(f"    {cid:16s} {base:>9.2f} {current:>9.2f} "
              f"{delta:>+8.2f}  {flag}")


# ------------------------------------------------------------------
# Main entry point
# ------------------------------------------------------------------
def main() -> None:
    """Run the full evaluation stack in sketch or live mode."""
    print("Chapter 18 - Layered Evaluation Stack")
    print(f"Mode: {'LIVE' if RUN_LIVE else 'sketch'}")

    golden_set = build_golden_set()
    checks = build_deterministic_checks()
    policy = ThresholdPolicy()
    baseline = build_baseline()
    outputs = sketch_outputs(golden_set)

    print_golden_set(golden_set)

    print_section("Layer 1: Deterministic Checks")
    for golden in golden_set:
        out = outputs.get(golden.case_id, "")
        results = run_deterministic_checks(out, golden, checks)
        print(f"\n  case: {golden.case_id}")
        print_checks(results)

    print_section("Layer 2: Rubric Scoring (LLM-as-Judge)")
    cases = evaluate_suite(golden_set, outputs, checks, policy, baseline)
    for c in cases:
        print(f"\n  case: {c.case_id}")
        print_rubric(c.rubric_scores)
        print(f"    aggregated: {c.judge_score:.2f}")

    print_disagreement(cases)
    print_adversarial(checks, policy)
    print_regression(cases, baseline)
    print_verdicts(cases)

    print_section("Summary")
    verdicts = [c.verdict.value for c in cases]
    for v in Verdict:
        count = verdicts.count(v.value)
        print(f"  {v.value:10s}: {count}")


if __name__ == "__main__":
    main()
