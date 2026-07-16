"""The AI Engineering Stack.
Chapter 3 - Tools, Retrieval, State, and Control.

Demonstrates the four building blocks that turn isolated model calls into
engineered workflows: tool calling, retrieval, structured state, and
explicit control flow. A mini-workflow at the end combines all four.

Run from the project root:
    python code/chapters/ch03_workflow_blocks_demo.py

The script requires OPENAI_API_KEY in the environment and uses a
low-cost model by default. Set DEMO_MODEL to change the chat model.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

import json
import os
from dataclasses import dataclass, field

from openai import OpenAI

# --- Configuration -------------------------------------------------------

MODEL = os.environ.get("DEMO_MODEL", "gpt-5-nano")
EMBEDDING_MODEL = os.environ.get(
    "DEMO_EMBEDDING_MODEL", "text-embedding-3-small"
)


def get_client() -> OpenAI:
    """Return an OpenAI client configured from the environment."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Export it before running this script."
        )
    return OpenAI(api_key=api_key)


# --- 1. Tool calling -----------------------------------------------------
# The model proposes a tool call; deterministic code validates the
# arguments, executes the function, and returns the result.


WEATHER_DB = {
    "paris": {"temp_c": 18, "condition": "partly cloudy"},
    "london": {"temp_c": 12, "condition": "rain"},
    "tokyo": {"temp_c": 25, "condition": "clear"},
}


def get_weather(city: str) -> dict:
    """Look up weather for a city. Returns a dict with temp_c and condition."""
    key = city.strip().lower()
    if key not in WEATHER_DB:
        return {"error": f"No data for city: {city}"}
    return WEATHER_DB[key]


WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Look up current weather for a given city.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "The city name, for example Paris.",
            },
        },
        "required": ["city"],
        "additionalProperties": False,
    },
}


def tool_calling_demo(client: OpenAI) -> str:
    """Show a single tool-call round trip with the Responses API."""
    response = client.responses.create(
        model=MODEL,
        input="What is the weather in Paris right now?",
        tools=[WEATHER_TOOL],
        max_output_tokens=1000,
    )

    # Find the function call the model produced (if any).
    tool_results = []
    for item in response.output:
        if item.type == "function_call":
            args = json.loads(item.arguments)  # parse untrusted model output
            result = safe_execute(item.name, args)  # validate, then execute
            tool_results.append(
                {
                    "call_id": item.call_id,
                    "output": json.dumps(result),
                }
            )

    if not tool_results:
        return response.output_text

    # Submit the tool result back so the model can produce a final answer.
    follow_up = client.responses.create(
        model=MODEL,
        input=[
            {"role": "user", "content": "What is the weather in Paris?"},
            *response.output,
            {
                "type": "function_call_output",
                "call_id": tool_results[0]["call_id"],
                "output": tool_results[0]["output"],
            },
        ],
        tools=[WEATHER_TOOL],
        max_output_tokens=1000,
    )
    return follow_up.output_text


def safe_execute(tool_name: str, args: dict) -> dict:
    """Validate model-generated arguments before executing a known tool."""
    if tool_name != "get_weather":
        return {"error": f"Unknown tool: {tool_name}"}
    city = args.get("city")
    if not isinstance(city, str) or not city.strip():
        return {"error": "Invalid or missing 'city' argument."}
    return get_weather(city)


# --- 2. Embeddings and retrieval -----------------------------------------
# A minimal retrieval step that grounds the model in external knowledge.


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Return embedding vectors for a list of texts."""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_top_k(
    client: OpenAI,
    query: str,
    documents: list[str],
    k: int = 1,
) -> list[str]:
    """Return the top-k most similar documents to the query."""
    doc_vecs = embed_texts(client, documents)
    query_vec = embed_texts(client, [query])[0]
    scored = [
        (cosine_similarity(query_vec, dv), doc)
        for dv, doc in zip(doc_vecs, documents)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:k]]


# --- 3. Structured state -------------------------------------------------
# A dataclass that carries information between workflow steps.


@dataclass
class WorkflowState:
    """Mutable state passed between the steps of a workflow."""
    user_query: str
    retrieved_context: str = ""
    tool_result: dict = field(default_factory=dict)
    model_output: str = ""
    step: str = "init"


# --- 4. Explicit control flow --------------------------------------------
# Code defines the workflow graph, validates model routing signals,
# and gates the model's suggestions.


CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_search": {"type": "boolean"},
    },
    "required": ["needs_search"],
    "additionalProperties": False,
}


def classify_query(client: OpenAI, query: str) -> dict:
    """Ask the model whether the query needs external search."""
    response = client.responses.create(
        model=MODEL,
        input=f"Does this question need external data to answer? "
        f"Question: {query}",
        text={
            "format": {
                "type": "json_schema",
                "name": "classify",
                "schema": CLASSIFY_SCHEMA,
                "strict": True,
            }
        },
        max_output_tokens=1000,
    )
    return json.loads(response.output_text)


def mini_workflow(client: OpenAI, query: str) -> WorkflowState:
    """Run a four-step workflow combining all building blocks.

    Steps:
      1. Classify the query (model-driven routing signal in a fixed schema).
      2. Map that signal to a predefined path and retrieve if requested.
      3. Call the model with the retrieved context (model + context).
      4. Update and return structured state (state).
    """
    state = WorkflowState(user_query=query, step="classify")

    # Step 1: ask the model for a bounded routing signal
    verdict = classify_query(client, query)
    state.step = "classified"

    # Step 2: map the model's signal into a code-defined branch
    if verdict["needs_search"]:
        docs = [
            "Paris averages 18 degrees Celsius in spring with variable rain.",
            "The Eiffel Tower was completed in 1889 and stands 330 meters.",
            "Python's standard library includes tools for JSON, math, and paths.",
        ]
        top = retrieve_top_k(client, query, docs, k=1)
        state.retrieved_context = top[0] if top else ""
        state.step = "retrieved"
    else:
        state.retrieved_context = ""
        state.step = "no_retrieval"

    # Step 3: model call with whatever context we gathered
    if state.retrieved_context:
        context_line = f"Context: {state.retrieved_context}\n"
    else:
        context_line = ""
    response = client.responses.create(
        model=MODEL,
        input=f"{context_line}Answer this question concisely: {query}",
        max_output_tokens=1000,
    )
    state.model_output = response.output_text
    state.step = "done"

    # Step 4: return the accumulated state
    return state


# --- Main ----------------------------------------------------------------


def main() -> None:
    """Run all demonstrations in sequence."""
    client = get_client()

    print("=" * 60)
    print("1. TOOL CALLING")
    print("=" * 60)
    answer = tool_calling_demo(client)
    print(f"answer: {answer}\n")

    print("=" * 60)
    print("2. EMBEDDINGS AND RETRIEVAL")
    print("=" * 60)
    docs = [
        "Paris averages 18 degrees Celsius in spring with variable rain.",
        "The Eiffel Tower was completed in 1889 and stands 330 meters.",
        "Python's standard library includes tools for JSON, math, and paths.",
    ]
    top = retrieve_top_k(client, "What is the spring weather in Paris?", docs, k=1)
    print(f"top document: {top[0]}\n")

    print("=" * 60)
    print("3 + 4. MINI WORKFLOW (state + control + tools + retrieval)")
    print("=" * 60)
    state = mini_workflow(client, "What is the spring weather in Paris?")
    print(f"step:       {state.step}")
    print(f"context:    {state.retrieved_context}")
    print(f"output:     {state.model_output}\n")


if __name__ == "__main__":
    main()
