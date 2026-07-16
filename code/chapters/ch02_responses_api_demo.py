"""The AI Engineering Stack.
Chapter 2 - Working with the OpenAI Responses API.

Demonstrates the core Responses API patterns used throughout the book:
basic calls, validated structured outputs, streaming, and an explicit
rate-limit retry policy.

Run from the project root:
    python code/chapters/ch02_responses_api_demo.py

The script requires OPENAI_API_KEY in the environment and uses a
low-cost model by default. Set DEMO_MODEL to change the model.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

import json
import os
import random
import time
from typing import Literal

from openai import OpenAI, RateLimitError
from pydantic import BaseModel, Field

# --- Configuration -------------------------------------------------------

MODEL = os.environ.get("DEMO_MODEL", "gpt-5-nano")
MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0  # seconds


def get_client() -> OpenAI:
    """Return an OpenAI client configured from the environment."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Export it before running this script."
        )
    return OpenAI(api_key=api_key)


# --- 1. Basic call -------------------------------------------------------


def basic_call(client: OpenAI) -> str:
    """Make a minimal Responses API call and return the output text."""
    response = client.responses.create(
        model=MODEL,
        input="Reply with exactly one sentence about Python.",
        max_output_tokens=500,
    )
    print(f"status:  {response.status}")
    print(f"tokens:  {response.usage.total_tokens}")
    if response.status != "completed":
        reason = getattr(response.incomplete_details, "reason", None)
        raise RuntimeError(f"Response did not complete: {reason}")
    return response.output_text


# --- 2. Structured output ------------------------------------------------

SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": ["positive", "neutral", "negative"],
        },
        "confidence": {"type": "number"},
    },
    "required": ["category", "confidence"],
    "additionalProperties": False,
}


class Sentiment(BaseModel):
    """Validated sentiment output."""

    category: Literal["positive", "neutral", "negative"]
    confidence: float = Field(ge=0.0, le=1.0)


def structured_call(client: OpenAI, text: str) -> dict:
    """Request a JSON-structured response and return the parsed dict."""
    response = client.responses.create(
        model=MODEL,
        input=f"Classify the sentiment of this text: {text}",
        text={
            "format": {
                "type": "json_schema",
                "name": "sentiment",
                "schema": SENTIMENT_SCHEMA,
                "strict": True,
            }
        },
        max_output_tokens=2000,
    )
    if response.status != "completed" or not response.output_text:
        raise RuntimeError("Structured response did not complete with text.")
    result = Sentiment.model_validate(json.loads(response.output_text))
    return result.model_dump()


# --- 3. Streaming --------------------------------------------------------


def stream_call(client: OpenAI, prompt: str) -> str:
    """Stream a response token by token and return the full text."""
    stream = client.responses.create(
        model=MODEL,
        input=prompt,
        stream=True,
        max_output_tokens=500,
    )
    chunks: list[str] = []
    completed = False
    for event in stream:
        if event.type == "response.output_text.delta":
            chunks.append(event.delta)
        elif event.type == "error":
            raise RuntimeError(f"Stream error: {event.message}")
        elif event.type == "response.failed":
            raise RuntimeError(f"Response failed: {event.response.error}")
        elif event.type == "response.incomplete":
            reason = event.response.incomplete_details.reason
            raise RuntimeError(f"Response incomplete: {reason}")
        elif event.type == "response.completed":
            completed = True
    if not completed:
        raise RuntimeError("Stream ended without response.completed")
    return "".join(chunks)


# --- 4. Error handling with retry ----------------------------------------


def call_with_retry(
    client: OpenAI,
    input_text: str,
    max_output_tokens: int = 500,
) -> str:
    """Call with a bounded, jittered rate-limit retry policy."""
    request_client = client.with_options(max_retries=0)
    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = request_client.responses.create(
                model=MODEL,
                input=input_text,
                max_output_tokens=max_output_tokens,
            )
            if response.status != "completed":
                reason = getattr(response.incomplete_details, "reason", None)
                raise RuntimeError(f"Response did not complete: {reason}")
            return response.output_text
        except RateLimitError:
            if attempt == MAX_RETRIES:
                raise
            delay = random.uniform(0.0, backoff)
            print(f"  attempt {attempt}: rate limit, "
                  f"retrying in {delay:.1f}s")
            time.sleep(delay)
            backoff *= 2
    raise AssertionError("unreachable")


# --- Main ----------------------------------------------------------------


def main() -> None:
    """Run all four demonstrations in sequence."""
    client = get_client()

    print("=" * 60)
    print("1. BASIC CALL")
    print("=" * 60)
    text = basic_call(client)
    print(f"output:  {text}\n")

    print("=" * 60)
    print("2. STRUCTURED OUTPUT")
    print("=" * 60)
    result = structured_call(
        client, "The delivery was fast and the quality is excellent."
    )
    print(f"parsed:  {result}\n")

    print("=" * 60)
    print("3. STREAMING")
    print("=" * 60)
    text = stream_call(client, "Say exactly: hello world")
    print(f"streamed: {text}\n")

    print("=" * 60)
    print("4. ERROR HANDLING (retry wrapper)")
    print("=" * 60)
    text = call_with_retry(client, "Reply with exactly: ok")
    print(f"output:  {text}\n")


if __name__ == "__main__":
    main()
