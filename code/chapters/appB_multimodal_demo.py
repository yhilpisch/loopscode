"""The AI Engineering Stack.
Appendix B - Multimodal Workflows.

Demonstrates the request shapes, tool definitions, and evaluation
helpers for multimodal LLM workflows: image inputs (URL, Base64, file
ID), PDF and document inputs with detail control, screenshot capture
for computer-use style workflows, audio transcription and speech
generation request shapes, multimodal tool definitions, and a layered
multimodal evaluator with deterministic checks.

Run from the project root:
    python code/chapters/appB_multimodal_demo.py

The script is offline-only. It uses request dictionaries, mock responses,
and synthetic images so the builders and evaluator are reproducible
without credentials. Live integration still requires the appropriate
Responses or Audio API method and a current model.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import base64
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Synthetic image helper (no external files required)
# ---------------------------------------------------------------------------

def make_synthetic_png(width: int = 8, height: int = 8) -> bytes:
    """Return a tiny valid PNG byte string for offline tests.

    The image is a solid-color 8x8 PNG so the demo never depends on a
    real asset file. A production workflow would read a real image from
    disk or capture a screenshot instead.
    """
    if width < 1 or height < 1:
        raise ValueError("PNG dimensions must be positive")

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

    signature = b"\x89PNG\r\n\x1a\n"
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanline = b"\x00" + b"\x33\x66\x99" * width
    pixels = zlib.compress(scanline * height)
    return (
        signature
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def encode_image_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    """Encode raw image bytes as a Base64 data URL for input_image."""
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


# ---------------------------------------------------------------------------
# Image input builders
# ---------------------------------------------------------------------------

def image_input_from_url(url: str, detail: str = "auto") -> dict[str, Any]:
    """Build a Responses API input_image item from a URL."""
    if detail not in {"auto", "low", "high", "original"}:
        raise ValueError(f"unsupported detail level: {detail}")
    return {"type": "input_image", "image_url": url, "detail": detail}


def image_input_from_bytes(
    image_bytes: bytes, mime: str = "image/png", detail: str = "auto"
) -> dict[str, Any]:
    """Build a Responses API input_image item from raw bytes."""
    return {
        "type": "input_image",
        "image_url": encode_image_data_url(image_bytes, mime),
        "detail": detail,
    }


def image_input_from_file_id(file_id: str, detail: str = "auto") -> dict[str, Any]:
    """Build a Responses API input_image item from a Files API file ID."""
    return {"type": "input_image", "file_id": file_id, "detail": detail}


def build_image_prompt(
    instruction: str, image_item: dict[str, Any]
) -> list[dict[str, Any]]:
    """Assemble a multimodal user turn with text plus one image."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": instruction},
                image_item,
            ],
        }
    ]


# ---------------------------------------------------------------------------
# PDF and document input builders
# ---------------------------------------------------------------------------

def file_input_from_url(url: str, detail: str = "auto") -> dict[str, Any]:
    """Build a Responses API input_file item from an external URL."""
    if detail not in {"auto", "low", "high"}:
        raise ValueError(f"unsupported PDF detail level: {detail}")
    return {"type": "input_file", "file_url": url, "detail": detail}


def file_input_from_bytes(
    file_bytes: bytes, filename: str, detail: str = "auto"
) -> dict[str, Any]:
    """Build a Responses API input_file item from raw bytes."""
    mime = "application/pdf" if filename.lower().endswith(".pdf") else "text/plain"
    encoded = base64.b64encode(file_bytes).decode("utf-8")
    return {
        "type": "input_file",
        "filename": filename,
        "file_data": f"data:{mime};base64,{encoded}",
        "detail": detail,
    }


def file_input_from_file_id(file_id: str, detail: str = "auto") -> dict[str, Any]:
    """Build a Responses API input_file item from a Files API file ID."""
    return {"type": "input_file", "file_id": file_id, "detail": detail}


def build_pdf_prompt(
    instruction: str, file_item: dict[str, Any]
) -> list[dict[str, Any]]:
    """Assemble a multimodal user turn with text plus one file."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": instruction},
                file_item,
            ],
        }
    ]


# ---------------------------------------------------------------------------
# Screenshot capture (computer-use style)
# ---------------------------------------------------------------------------

@dataclass
class Screenshot:
    """A captured screenshot with metadata for audit trails."""

    image_bytes: bytes
    source: str
    width: int
    height: int
    captured_at: str = "2027-01-01T00:00:00Z"


def capture_screenshot(source: str = "demo-window") -> Screenshot:
    """Return a synthetic screenshot for offline validation.

    A production computer-use workflow would call a platform capture
    API or a vision-enabled agent's screenshot tool. Here we synthesize
    a deterministic payload so the harness stays verifiable offline.
    """
    return Screenshot(
        image_bytes=make_synthetic_png(16, 16),
        source=source,
        width=16,
        height=16,
    )


def screenshot_to_input(screen: Screenshot, detail: str = "high") -> dict[str, Any]:
    """Convert a Screenshot into an input_image item."""
    return image_input_from_bytes(screen.image_bytes, "image/png", detail)


# ---------------------------------------------------------------------------
# Audio request builders
# ---------------------------------------------------------------------------

def transcribe_request(
    audio_bytes: bytes, filename: str = "clip.wav", language: str | None = None
) -> dict[str, Any]:
    """Build a speech-to-text request body (Whisper-style shape)."""
    body: dict[str, Any] = {"file": filename, "audio": audio_bytes}
    if language is not None:
        body["language"] = language
    return body


def speech_request(
    text: str, voice: str = "alloy", response_format: str = "mp3"
) -> dict[str, Any]:
    """Build the non-model fields of an Audio API speech request."""
    return {
        "input": text,
        "voice": voice,
        "response_format": response_format,
    }


# ---------------------------------------------------------------------------
# Multimodal tool definitions
# ---------------------------------------------------------------------------

def image_generation_tool() -> dict[str, Any]:
    """Define the built-in image_generation tool for the Responses API."""
    return {"type": "image_generation"}


def computer_use_tool(
    display_width: int = 1280, display_height: int = 800
) -> dict[str, Any]:
    """Define the current Responses API computer tool.

    Display dimensions belong to the sandbox implementation, not the GA
    tool declaration. They are validated here to catch bad local setup.
    """
    if display_width < 1 or display_height < 1:
        raise ValueError("display dimensions must be positive")
    return {"type": "computer"}


def vision_search_tool(name: str = "look_up_chart") -> dict[str, Any]:
    """Define a custom function tool that returns an image to the model.

    Custom multimodal tools let a workflow fetch a chart, screenshot, or
    diagram and feed it back into the model's context as an image input.
    The tool contract must declare the image-returning shape so the
    harness can validate the result before injection.
    """
    return {
        "type": "function",
        "name": name,
        "description": "Fetch a chart image for the requested ticker and window.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "window": {"type": "string", "enum": ["1D", "1W", "1M"]},
            },
            "required": ["ticker", "window"],
        },
    }


# ---------------------------------------------------------------------------
# Multimodal evaluator (layered, mock-backed)
# ---------------------------------------------------------------------------

@dataclass
class MultimodalOutput:
    """A multimodal output to be evaluated."""

    text: str
    image_present: bool
    citations: list[str] = field(default_factory=list)
    expected_keys: list[str] = field(default_factory=list)


@dataclass
class Verdict:
    """An evaluator verdict following the four-verdict model."""

    decision: str  # pass, retry, reject, escalate
    reasons: list[str] = field(default_factory=list)


def deterministic_checks(
    output: MultimodalOutput, expected_keys: list[str] | None = None
) -> list[str]:
    """Run hard-coded checks that need no model judgment."""
    failures: list[str] = []
    if not output.text.strip():
        failures.append("empty text output")
    expected = expected_keys or output.expected_keys
    for key in expected:
        if key not in output.text:
            failures.append(f"missing required key: {key}")
    if output.image_present and not output.citations:
        failures.append("image output lacks provenance or caption")
    return failures


def evaluate_multimodal(
    output: MultimodalOutput,
    expected_keys: list[str] | None = None,
    rubric: Callable[[MultimodalOutput], list[str]] | None = None,
) -> Verdict:
    """Evaluate a multimodal output through a layered process.

    Layer 1 runs deterministic checks. Layer 2 runs a rubric (mocked or
    model-driven). Failures at either layer produce retry or reject
    verdicts; ambiguous cases escalate, mirroring the evaluation stack
    from Chapter 18.
    """
    failures = deterministic_checks(output, expected_keys)
    if failures:
        return Verdict(decision="reject", reasons=failures)
    rubric_failures = rubric(output) if rubric is not None else []
    if rubric_failures:
        return Verdict(decision="retry", reasons=rubric_failures)
    return Verdict(decision="pass")


def sample_rubric(output: MultimodalOutput) -> list[str]:
    """A small rubric standing in for an LLM-as-judge pass."""
    failures: list[str] = []
    if len(output.text) > 500:
        failures.append("description exceeds 500 characters")
    if "PLACEHOLDER" in output.text:
        failures.append("placeholder text in description")
    return failures


# ---------------------------------------------------------------------------
# Context-budget helper for mixed-modality inputs
# ---------------------------------------------------------------------------

def estimate_image_tokens(
    width: int, height: int, patch_size: int = 32, multiplier: float = 1.0
) -> int:
    """Compute an illustrative patch-count heuristic for an image.

    This is not an API billing calculation. Image accounting depends on
    the selected model and detail level; production accounting must use
    current model documentation and returned usage data.
    """
    patches = ((width + patch_size - 1) // patch_size) * (
        (height + patch_size - 1) // patch_size
    )
    return int(patches * multiplier)


def budget_for_inputs(
    text_chars: int, images: list[tuple[int, int]], patch_size: int = 32
) -> dict[str, int]:
    """Return a token-budget estimate for a mixed text-plus-image input."""
    text_tokens = max(1, text_chars // 4)  # rough char-to-token estimate
    image_tokens = sum(
        estimate_image_tokens(w, h, patch_size) for w, h in images
    )
    return {
        "text_tokens": text_tokens,
        "image_tokens": image_tokens,
        "total_tokens": text_tokens + image_tokens,
    }


# ---------------------------------------------------------------------------
# Offline demonstration
# ---------------------------------------------------------------------------

def _demo() -> None:
    png = make_synthetic_png()

    # Image input via Base64 data URL.
    img_item = image_input_from_bytes(png, detail="high")
    img_prompt = build_image_prompt("Describe the chart.", img_item)
    assert img_prompt[0]["content"][1]["type"] == "input_image"
    assert img_prompt[0]["content"][1]["detail"] == "high"

    # Image input via URL with detail validation.
    url_item = image_input_from_url("https://example.com/chart.png", "low")
    assert url_item["detail"] == "low"

    # PDF input via file URL.
    pdf_item = file_input_from_url("https://example.com/report.pdf", "high")
    pdf_prompt = build_pdf_prompt("Summarize the key risks.", pdf_item)
    assert pdf_prompt[0]["content"][1]["type"] == "input_file"

    # Screenshot capture and conversion to an image input.
    screen = capture_screenshot("trading-dashboard")
    screen_item = screenshot_to_input(screen, detail="high")
    assert screen_item["detail"] == "high"

    # Audio request shapes.
    assert transcribe_request(b"audio")["file"] == "clip.wav"
    assert speech_request("Hello")["voice"] == "alloy"

    # Multimodal tool definitions.
    assert image_generation_tool()["type"] == "image_generation"
    assert computer_use_tool()["type"] == "computer"
    assert vision_search_tool()["name"] == "look_up_chart"

    # Token budget for mixed text + image input.
    budget = budget_for_inputs(800, [(1024, 1024)])
    assert budget["image_tokens"] == estimate_image_tokens(1024, 1024)
    assert budget["total_tokens"] == budget["text_tokens"] + budget["image_tokens"]

    # Layered multimodal evaluation.
    good = MultimodalOutput(
        text="The chart shows a rising trend with one outlier.",
        image_present=True,
        citations=["fig:ch08"],
        expected_keys=["trend"],
    )
    assert evaluate_multimodal(good, expected_keys=["trend"]).decision == "pass"

    missing_key = MultimodalOutput(
        text="trend missing", image_present=False, expected_keys=["volatility"]
    )
    verdict = evaluate_multimodal(
        missing_key, expected_keys=["volatility"]
    )
    assert verdict.decision == "reject"

    verbose = MultimodalOutput(
        text="trend " + "x" * 600,
        image_present=False,
        expected_keys=["trend"],
    )
    verdict = evaluate_multimodal(
        verbose, expected_keys=["trend"], rubric=sample_rubric
    )
    assert verdict.decision == "retry"
    assert "description exceeds 500 characters" in verdict.reasons

    uncaptioned = MultimodalOutput(
        text="trend",
        image_present=True,
        citations=[],
        expected_keys=["trend"],
    )
    verdict = evaluate_multimodal(
        uncaptioned, expected_keys=["trend"]
    )
    assert verdict.decision == "reject"

    print("Appendix B multimodal demo: all offline checks passed.")
    print(
        "  illustrative patch count for 1024x1024: "
        f"{estimate_image_tokens(1024, 1024)}"
    )
    print(f"  mixed-input budget: {budget}")


if __name__ == "__main__":
    _demo()
