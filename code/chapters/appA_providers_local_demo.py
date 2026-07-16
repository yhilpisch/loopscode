"""The AI Engineering Stack.
Appendix A - OpenAI-Compatible Providers and Local Models.

Demonstrates adapter patterns for OpenAI-compatible endpoints: how to
point the OpenAI client at a compatible provider or local server, how to
normalize responses across Chat Completions and Responses API surfaces,
and how to select between providers using a lightweight routing helper.

Run from the project root:
    python code/chapters/appA_providers_local_demo.py

The script is deliberately offline-only. It uses mock responses so the
adapter and routing logic is reproducible without credentials or network
access. A real integration must add provider-specific capability probes
and live calls at the adapter boundary.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

@dataclass
class ProviderConfig:
    """Configuration for one OpenAI-compatible provider."""

    name: str
    base_url: str
    api_key_env: str
    api_name: str  # "responses" or "chat"
    default_model: str
    notes: str = ""


PROVIDERS: dict[str, ProviderConfig] = {
    "responses_mock": ProviderConfig(
        name="Responses mock",
        base_url="https://example.invalid/v1",
        api_key_env="MODEL_API_KEY",
        api_name="responses",
        default_model="configured-responses-model",
        notes="Offline Responses-shaped fixture.",
    ),
    "chat_mock": ProviderConfig(
        name="Chat Completions mock",
        base_url="https://example.invalid/v1",
        api_key_env="MODEL_API_KEY",
        api_name="chat",
        default_model="configured-chat-model",
        notes="Offline Chat-Completions-shaped fixture.",
    ),
    "local_chat": ProviderConfig(
        name="Local chat mock",
        base_url="http://localhost:8000/v1",
        api_key_env="MODEL_API_KEY",
        api_name="chat",
        default_model="configured-local-model",
        notes="Offline fixture for a probed local chat surface.",
    ),
}


def get_provider(provider_key: str) -> ProviderConfig:
    """Return the provider configuration or raise a clear error."""

    if provider_key not in PROVIDERS:
        available = ", ".join(sorted(PROVIDERS))
        raise ValueError(
            f"Unknown provider '{provider_key}'. "
            f"Available: {available}"
        )
    return PROVIDERS[provider_key]


def build_client(provider_key: str) -> dict[str, Any]:
    """Build a minimal client configuration dict for the provider.

    In a real application this would return an ``openai.OpenAI`` client.
    Here it returns a configuration dictionary so the demo runs without
    requiring an installed ``openai`` package or live credentials.
    """

    provider = get_provider(provider_key)
    api_key = os.environ.get(provider.api_key_env, "mock-key")
    return {
        "base_url": provider.base_url,
        "api_key": api_key,
        "api_name": provider.api_name,
        "default_model": provider.default_model,
    }


# ---------------------------------------------------------------------------
# Response normalization adapter
# ---------------------------------------------------------------------------

@dataclass
class NormalizedResponse:
    """Common response shape across provider API surfaces."""

    text: str
    model: str
    finish_reason: str
    usage: dict[str, int] = field(default_factory=dict)


def normalize_responses_api(raw: dict[str, Any]) -> NormalizedResponse:
    """Normalize a Responses API response object."""

    output = raw.get("output", [])
    texts: list[str] = []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    texts.append(part.get("text", ""))
    return NormalizedResponse(
        text="".join(texts),
        model=raw.get("model", "unknown"),
        finish_reason=raw.get("status", "unknown"),
        usage=raw.get("usage", {}),
    )


def normalize_chat_completions(raw: dict[str, Any]) -> NormalizedResponse:
    """Normalize a Chat Completions API response object."""

    choices = raw.get("choices", [])
    text = ""
    finish = "unknown"
    if choices:
        message = choices[0].get("message", {})
        text = message.get("content", "")
        finish = choices[0].get("finish_reason", "unknown")
    return NormalizedResponse(
        text=text,
        model=raw.get("model", "unknown"),
        finish_reason=finish,
        usage=raw.get("usage", {}),
    )


def make_normalizer(api_name: str) -> Callable[[dict], NormalizedResponse]:
    """Return the correct normalizer for the provider's API surface."""

    if api_name == "responses":
        return normalize_responses_api
    if api_name == "chat":
        return normalize_chat_completions
    raise ValueError(f"Unsupported API surface: {api_name}")


# ---------------------------------------------------------------------------
# Unified call interface
# ---------------------------------------------------------------------------

def call_model(
    provider_key: str,
    prompt: str,
    *,
    model: str | None = None,
) -> NormalizedResponse:
    """Call a model through any registered provider and normalize the result.

    This function demonstrates the core adapter pattern: build a client
    for the chosen provider, dispatch to the correct API surface, and
    normalize the response so downstream code never needs to know which
    provider answered.
    """

    config = build_client(provider_key)
    provider = get_provider(provider_key)
    chosen_model = model or config["default_model"]

    # In a live deployment the dispatch below would make real API calls.
    # Here we build mock responses so the adapter logic is testable
    # without network access.
    if config["api_name"] == "responses":
        raw = {
            "model": chosen_model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text",
                         "text": f"[{provider.name}] {prompt}"}
                    ],
                }
            ],
            "usage": {"total_tokens": 42},
        }
    else:
        raw = {
            "model": chosen_model,
            "choices": [
                {
                    "message": {"content": f"[{provider.name}] {prompt}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"total_tokens": 37},
        }

    normalizer = make_normalizer(config["api_name"])
    return normalizer(raw)


# ---------------------------------------------------------------------------
# Lightweight routing helper
# ---------------------------------------------------------------------------

def route_by_latency(
    candidates: list[str],
    latency_ms: dict[str, float],
) -> str:
    """Select the provider with the lowest observed latency.

    This is a minimal routing illustration. Chapter 16 covers
    model-strategy routing in depth; the pattern here shows how the
    provider registry supports routing without code changes.
    """

    if not candidates:
        raise ValueError("at least one routing candidate is required")
    measured = [key for key in candidates if key in latency_ms]
    if not measured:
        raise ValueError("no candidate has a latency measurement")
    return min(measured, key=latency_ms.__getitem__)


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the adapter and routing demonstration."""

    print("=== Provider Registry ===")
    for key, provider in PROVIDERS.items():
        print(f"  {key:12s} -> {provider.name}")
        print(f"    base_url : {provider.base_url}")
        print(f"    api      : {provider.api_name}")
        print(f"    model    : {provider.default_model}")

    print("\n=== Unified Call (mock) ===")
    for key in ("responses_mock", "chat_mock", "local_chat"):
        result = call_model(key, "Summarize in one sentence.")
        print(f"  [{key}] model={result.model} "
              f"finish={result.finish_reason} "
              f"tokens={result.usage.get('total_tokens', '?')}")
        print(f"    text: {result.text}")

    print("\n=== Latency Routing ===")
    latency = {"responses_mock": 320, "chat_mock": 510, "local_chat": 90}
    best = route_by_latency(list(latency), latency)
    print(f"  Latencies: {latency}")
    print(f"  Selected : {best} ({PROVIDERS[best].name})")

    print("\n=== Illustrative Endpoint Configuration ===")
    env_url = os.environ.get(
        "MODEL_BASE_URL", "https://example.invalid/v1"
    )
    print(f"  MODEL_BASE_URL = {env_url}")
    print("  A base URL redirects the client; a capability probe must")
    print("  still confirm that the selected API method is supported.")


if __name__ == "__main__":
    main()
