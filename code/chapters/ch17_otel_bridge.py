"""The AI Engineering Stack.
Chapter 17 - Observability for Agentic Systems.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from dataclasses import dataclass

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    from opentelemetry.trace import Status, StatusCode
except ImportError as exc:
    raise SystemExit(
        "Install opentelemetry-api and opentelemetry-sdk to run this demo."
    ) from exc


SERVICE_NAME = "book-observability-demo"
SEMCONV_VERSION = "1.43.0"


def configure_tracer() -> trace.Tracer:
    """Configure a readable local exporter for the teaching example."""
    resource = Resource.create({"service.name": SERVICE_NAME})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(
        SimpleSpanProcessor(ConsoleSpanExporter())
    )
    trace.set_tracer_provider(provider)
    return trace.get_tracer(__name__)


TRACER = configure_tracer()


@dataclass(frozen=True)
class ModelCall:
    """Provider-neutral evidence exported at the model boundary."""

    run_id: str
    provider: str
    model: str
    response_model: str
    input_tokens: int
    output_tokens: int
    verdict: str
    error_type: str | None = None


def record_model_call(call: ModelCall) -> None:
    """Export one normalized model-call record as an OTel span."""
    span_name = f"chat {call.model}"
    with TRACER.start_as_current_span(span_name) as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", call.provider)
        span.set_attribute("gen_ai.request.model", call.model)
        span.set_attribute("gen_ai.response.model", call.response_model)
        span.set_attribute("gen_ai.usage.input_tokens", call.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", call.output_tokens)
        span.set_attribute("workflow.run.id", call.run_id)
        span.set_attribute("workflow.semconv.version", SEMCONV_VERSION)
        span.add_event("evaluation", {"workflow.verdict": call.verdict})

        if call.error_type is not None:
            span.set_status(Status(StatusCode.ERROR, call.error_type))


def main() -> None:
    """Emit a synthetic span without making a model or network call."""
    record_model_call(
        ModelCall(
            run_id="run-2027-04-15-001",
            provider="openai",
            model="configured-model",
            response_model="configured-model-version",
            input_tokens=184,
            output_tokens=63,
            verdict="pass",
        )
    )


if __name__ == "__main__":
    main()
