"""The AI Engineering Stack.
Chapter 16 - Cost, Latency, and Model Strategy.

Demonstrates a minimal model-strategy policy with a routing table,
per-call and per-run budget ceilings, a reservation pattern for
parallel calls, a response cache, and a fallback chain. The script
runs in sketch mode by default and prints the routing decisions, the
budget reservations, the cache hits, and the fallback routing without
making API calls. Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set
to exercise a model-backed primary tier.

Run from the project root:

    python code/chapters/ch16_model_strategy_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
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
# Contracts
# ------------------------------------------------------------------
class CallStatus(Enum):
    """Outcome of a model call under the policy."""

    OK = "ok"
    OVER_BUDGET = "over_budget"
    OVER_CALL_CAP = "over_call_cap"
    OVER_DAILY_BUDGET = "over_daily_budget"
    CONCURRENCY_LIMIT = "concurrency_limit"
    PROVIDER_ERROR = "provider_error"
    TIMEOUT = "timeout"
    ALL_FALLBACKS_FAILED = "all_fallbacks_failed"
    CACHE_HIT = "cache_hit"


@dataclass(frozen=True)
class ModelTier:
    """One model in the routing catalog with its cost and SLT profile."""

    name: str
    cost_per_1k_input: float  # dollars per 1k input tokens
    cost_per_1k_output: float  # dollars per 1k output tokens
    latency_p95: float  # seconds on the 95th percentile
    quality_pass_rate: float  # fraction passing the evaluator
    family: str  # provider or model family for fallback diversity

    def __post_init__(self) -> None:
        if min(self.cost_per_1k_input, self.cost_per_1k_output) < 0:
            raise ValueError("prices cannot be negative")
        if self.latency_p95 < 0 or not 0.0 <= self.quality_pass_rate <= 1.0:
            raise ValueError("invalid measured service profile")


@dataclass
class CallRequest:
    """One request to the model-strategy policy."""

    task_type: str
    input_tokens: int
    max_output: int
    payload: str = ""  # the actual prompt body (sketch uses a stub)
    instructions: str = "summarize"
    scope: str = "demo"
    policy_version: str = "v1"

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.max_output < 0:
            raise ValueError("token estimates cannot be negative")
        if not self.scope or not self.policy_version:
            raise ValueError("scope and policy_version cannot be empty")


# ------------------------------------------------------------------
# The model-strategy policy: the hard-coded boundary
# ------------------------------------------------------------------
@dataclass
class ModelPolicy:
    """Hard-coded model-strategy boundary around the model call.

    Owns the routing table, the fallback chains, the budget ceilings,
    the spend ledger, and the response cache. The model decides what
    to generate; the policy decides which model generates it, how much
    it may cost, and what happens when it fails.
    """

    tiers: dict[str, ModelTier]
    routing: dict[str, str]  # task_type -> primary tier name
    fallback: dict[str, tuple[str, ...]]  # primary -> reserve chain
    run_budget: float  # dollars per run
    per_call_cap: float  # dollars per call
    daily_budget: float  # dollars per day
    spent: float = 0.0
    daily_spent: float = 0.0
    max_concurrency: int = 4
    in_flight: int = 0
    cache: dict[str, tuple[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if min(self.run_budget, self.per_call_cap, self.daily_budget) < 0:
            raise ValueError("budgets cannot be negative")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")

    # -- Routing ----------------------------------------------------
    def select(self, task_type: str) -> str:
        """Return the primary tier name the routing table assigns."""
        return self.routing[task_type]

    # -- Cache ------------------------------------------------------
    @staticmethod
    def cache_key(
        tier: str,
        instructions: str,
        payload: str,
        max_output: int,
        scope: str,
        policy_version: str,
    ) -> str:
        """Key identical inputs within one policy and authorization scope."""
        digest = hashlib.sha1(
            (
                f"{scope}|{policy_version}|{tier}|{instructions}|"
                f"{payload}|{max_output}"
            ).encode("utf-8")
        ).hexdigest()
        return digest

    # -- Budget reservation -----------------------------------------
    def estimate(
        self, tier: str, input_tokens: int, max_output: int
    ) -> float:
        """Dollar cost estimate for one call before it is made."""
        model = self.tiers[tier]
        return (
            input_tokens * model.cost_per_1k_input
            + max_output * model.cost_per_1k_output
        ) / 1000.0

    def reserve(
        self, tier: str, input_tokens: int, max_output: int
    ) -> CallStatus | None:
        """Debit a conservative estimate or return the blocking status."""
        estimate = self.estimate(tier, input_tokens, max_output)
        if estimate > self.per_call_cap:
            return CallStatus.OVER_CALL_CAP
        if self.spent + estimate > self.run_budget:
            return CallStatus.OVER_BUDGET
        if self.daily_spent + estimate > self.daily_budget:
            return CallStatus.OVER_DAILY_BUDGET
        if self.in_flight >= self.max_concurrency:
            return CallStatus.CONCURRENCY_LIMIT
        self.spent += estimate  # conservative budget debit
        self.daily_spent += estimate
        self.in_flight += 1
        return None

    def release(self) -> None:
        """Mark a call complete and release the in-flight slot."""
        if self.in_flight <= 0:
            raise RuntimeError("no in-flight call to release")
        self.in_flight -= 1

    # -- Fallback ---------------------------------------------------
    def fallback_chain(self, tier: str) -> tuple[str, ...]:
        """Return the reserve models for a failed primary."""
        return self.fallback.get(tier, ())


# ------------------------------------------------------------------
# Mock model calls and a deterministic evaluator stub
# ------------------------------------------------------------------
def mock_call(
    tier: ModelTier, request: CallRequest
) -> tuple[CallStatus, str]:
    """Pretend to call a model; sketch returns a fixed answer."""
    # The sketch pretends the small tier fails to demonstrate
    # fallback routing without making a real API call.
    if tier.name == "small-fail":
        return CallStatus.PROVIDER_ERROR, ""
    time.sleep(0)  # no real latency in sketch mode
    return CallStatus.OK, f"summary from {tier.name}"


def live_call(
    tier: ModelTier, request: CallRequest
) -> tuple[CallStatus, str]:
    """A model-backed primary tier using the Responses API."""
    if not RUN_LIVE or client is None:
        return mock_call(tier, request)
    try:
        resp = client.responses.create(
            model=LIVE_MODEL,
            instructions=request.instructions,
            input=request.payload,
        )
    except Exception:  # pragma: no cover - network path
        return CallStatus.PROVIDER_ERROR, ""
    if resp.status != "completed" or not resp.output_text:
        return CallStatus.PROVIDER_ERROR, ""
    return CallStatus.OK, resp.output_text


# ------------------------------------------------------------------
# The decision loop that ties routing, budget, and fallback together
# ------------------------------------------------------------------
def run_call(
    policy: ModelPolicy,
    request: CallRequest,
    caller: Callable[[ModelTier, CallRequest], tuple[CallStatus, str]],
) -> tuple[CallStatus, str, str]:
    """Run one request through the policy and return status, output, tier.

    The loop reads the routing table, checks the cache, reserves the
    budget, calls the primary tier, and walks the fallback chain on
    failure. The policy owns every decision; the caller only produces
    the output.
    """
    primary = policy.select(request.task_type)
    chain = (primary,) + policy.fallback_chain(primary)

    # A cache hit avoids a model call; lookup and storage still use resources.
    key = policy.cache_key(
        primary,
        request.instructions,
        request.payload,
        request.max_output,
        request.scope,
        request.policy_version,
    )
    if key in policy.cache:
        output, cached_tier = policy.cache[key]
        return CallStatus.CACHE_HIT, output, cached_tier

    last_status = CallStatus.ALL_FALLBACKS_FAILED
    last_output = ""
    used_tier = ""
    for tier_name in chain:
        blocked = policy.reserve(
            tier_name, request.input_tokens, request.max_output
        )
        if blocked is not None:
            last_status = blocked
            if blocked is CallStatus.CONCURRENCY_LIMIT:
                break
            continue  # try a cheaper reserve if budget blocks this one
        tier = policy.tiers[tier_name]
        status, output = caller(tier, request)
        policy.release()
        if status is CallStatus.OK:
            policy.cache[key] = (output, tier_name)
            return CallStatus.OK, output, tier_name
        last_status = status
        last_output = output
        used_tier = tier_name
    # Every tier failed or was over budget.
    return last_status, (
        last_output or used_tier
    ), used_tier


# ------------------------------------------------------------------
# Policy assembly
# ------------------------------------------------------------------
def make_policy() -> ModelPolicy:
    """Build a policy with three tiers and two task types."""
    tiers = {
        "large": ModelTier(
            name="large",
            cost_per_1k_input=0.015,
            cost_per_1k_output=0.060,
            latency_p95=4.0,
            quality_pass_rate=0.99,
            family="family-a",
        ),
        "small": ModelTier(
            name="small",
            cost_per_1k_input=0.0005,
            cost_per_1k_output=0.002,
            latency_p95=1.2,
            quality_pass_rate=0.94,
            family="family-a",
        ),
        "small-fail": ModelTier(
            name="small-fail",
            cost_per_1k_input=0.0005,
            cost_per_1k_output=0.002,
            latency_p95=1.2,
            quality_pass_rate=0.94,
            family="family-a",
        ),
        "reserve-b": ModelTier(
            name="reserve-b",
            cost_per_1k_input=0.001,
            cost_per_1k_output=0.004,
            latency_p95=1.8,
            quality_pass_rate=0.95,
            family="family-b",
        ),
    }
    routing = {
        "summarize": "small",
        "report": "large",
        "classify": "small-fail",  # demonstrates fallback
    }
    fallback = {
        "large": ("small", "reserve-b"),
        "small": ("reserve-b",),
        "small-fail": ("reserve-b", "small"),
    }
    return ModelPolicy(
        tiers=tiers,
        routing=routing,
        fallback=fallback,
        run_budget=0.50,
        per_call_cap=0.20,
        daily_budget=5.00,
    )


# ------------------------------------------------------------------
# Run the sketch
# ------------------------------------------------------------------
def main() -> None:
    """Run several requests through the policy and print the results."""
    policy = make_policy()

    requests = [
        CallRequest(
            task_type="summarize",
            input_tokens=1200,
            max_output=300,
            payload="passage A ... passage B ...",
        ),
        CallRequest(
            task_type="summarize",  # identical: should hit the cache
            input_tokens=1200,
            max_output=300,
            payload="passage A ... passage B ...",
        ),
        CallRequest(
            task_type="report",
            input_tokens=2000,
            max_output=800,
            payload="draft report inputs ...",
        ),
        CallRequest(
            task_type="classify",  # primary fails: fallback to reserve-b
            input_tokens=400,
            max_output=20,
            payload="label this ...",
        ),
        CallRequest(
            task_type="report",
            input_tokens=600000,  # over the per-call cap on every tier
            max_output=800,
            payload="bloated context ...",
        ),
    ]

    print("Model-strategy policy sketch")
    print("---------------------------")
    for idx, req in enumerate(requests, 1):
        status, output, tier = run_call(
            policy, req, mock_call if not RUN_LIVE else live_call
        )
        print(f"call {idx}: task={req.task_type} "
              f"status={status.value} tier={tier}")
        print(f"  output: {output[:48]!r}")
        print(f"  debited estimate: ${policy.spent:.4f} "
              f"in_flight={policy.in_flight}")
    # Demonstrate the budget ceiling by exhausting the run budget.
    print(f"final run budget debit: ${policy.spent:.4f} "
          f"(cap ${policy.run_budget:.2f})")
    print(f"final daily budget debit: ${policy.daily_spent:.4f} "
          f"(cap ${policy.daily_budget:.2f})")
    print(f"cache entries: {len(policy.cache)}")


if __name__ == "__main__":
    main()
