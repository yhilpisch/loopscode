"""The AI Engineering Stack.
Chapter 13 - Tool Engineering.

Demonstrates tools as governed interfaces: each tool carries a
contract (name, description, input schema, output schema, permission
level, side-effect class), and a ToolRunner validates input, checks
permissions, executes, validates output, and applies retries with
backoff. The script runs in sketch mode by default and prints the
contract, validation decisions, permission checks, execution
results, and retry logs without making API calls. Set RUN_LIVE to 1
and ensure OPENAI_API_KEY is set to exercise the model-backed tool
selection path.

Run from the project root:

    python code/chapters/ch13_tool_engineering_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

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


# ------------------------------------------------------------------
# Side-effect and permission classification
# ------------------------------------------------------------------


class SideEffect(Enum):
    """Classifies the side-effect profile of a tool.

    READ_ONLY: no external state changes; retries still consume budget.
    IDEMPOTENT: repeated calls with the same input produce the same
        result; safe to retry with an idempotency key.
    NON_IDEMPOTENT: repeated calls may duplicate or compound effects;
        retry requires containment or human approval.
    """

    READ_ONLY = auto()
    IDEMPOTENT = auto()
    NON_IDEMPOTENT = auto()


class Permission(Enum):
    """Permission level required to invoke a tool.

    READ: no external side effects; caller still needs read scope.
    WRITE: modifies external state; requires authorization.
    ELEVATED: irreversible or high-cost action; requires human
        approval before invocation.
    """

    READ = auto()
    WRITE = auto()
    ELEVATED = auto()


# ------------------------------------------------------------------
# Schema definition
# ------------------------------------------------------------------


@dataclass
class FieldSpec:
    """One field in a tool input or output schema.

    The field spec names the field, gives its Python type, states
    whether it is required, and carries an optional validator
    callable that returns True for accepted values.
    """

    name: str
    typ: type
    required: bool = True
    validator: Callable[[Any], bool] | None = None


@dataclass
class Schema:
    """A collection of named fields that defines a tool schema.

    A schema is the declarative contract for what a tool accepts
    (input schema) or returns (output schema). The runner validates
    against the schema before execution and after execution.
    """

    fields: list[FieldSpec] = field(default_factory=list)
    allow_extra: bool = False

    def validate(self, data: dict[str, Any]) -> list[str]:
        """Validate a dictionary against the schema.

        Returns a list of error messages. An empty list means the
        data is valid. The check covers required fields, type
        conformity, and custom validators.
        """
        errors: list[str] = []
        known = {spec.name for spec in self.fields}
        if not self.allow_extra:
            errors.extend(
                f"Unexpected field: {name}"
                for name in sorted(data.keys() - known)
            )
        for spec in self.fields:
            if spec.name not in data:
                if spec.required:
                    errors.append(
                        f"Missing required field: {spec.name}"
                    )
                continue
            value = data[spec.name]
            if not isinstance(value, spec.typ):
                errors.append(
                    f"Field {spec.name} expects "
                    f"{spec.typ.__name__}, got "
                    f"{type(value).__name__}"
                )
                continue
            if spec.validator is not None and not spec.validator(
                value
            ):
                errors.append(
                    f"Field {spec.name} failed custom validation"
                )
        return errors


# ------------------------------------------------------------------
# Tool contract
# ------------------------------------------------------------------


@dataclass
class ToolContract:
    """The full contract for a governed tool.

    The contract binds together the tool's identity (name,
    description), its interface (input and output schemas), its
    authorization level (permission), its side-effect profile, and
    the handler that implements the tool's behavior. The runner
    reads the contract to validate, authorize, execute, and contain.
    """

    name: str
    description: str
    input_schema: Schema
    output_schema: Schema
    permission: Permission
    side_effect: SideEffect
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    max_retries: int = 3
    retryable_errors: tuple[str, ...] = ("timeout", "rate_limit")


# ------------------------------------------------------------------
# Structured tool result and error
# ------------------------------------------------------------------


@dataclass
class ToolResult:
    """The structured result of a tool invocation.

    A successful call sets success to True and fills output. A
    failed call sets success to False and fills error with a
    structured error code and message. The caller never receives a
    raw exception; it receives a structured result it can act on.
    """

    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    error_code: str = ""
    error_message: str = ""
    attempts: int = 0
    side_effect: SideEffect = SideEffect.READ_ONLY


class ToolError(Exception):
    """A structured error raised inside a tool handler.

    The runner catches ToolError, extracts the code and message,
    and converts it into a ToolResult. This lets tool handlers
    signal retryable versus permanent failures without the runner
    parsing exception strings.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ------------------------------------------------------------------
# Backoff helper
# ------------------------------------------------------------------


def tool_backoff_delay(
    attempt: int,
    rng: random.Random,
    base: float = 0.3,
    cap: float = 4.0,
) -> float:
    """Exponential backoff with jitter and a cap.

    The delay grows with each attempt so a failing service is not
    overloaded. The cap prevents unbounded growth, and the jitter
    spreads retry load across concurrent callers.
    """
    if attempt < 1:
        raise ValueError("attempt must be positive")
    raw = min(base * (2 ** (attempt - 1)), cap)
    jitter = rng.uniform(0, raw / 2)  # spread retry load
    return raw + jitter


# ------------------------------------------------------------------
# The tool runner
# ------------------------------------------------------------------


class ToolRunner:
    """Executes governed tools with validation, permissions, and retries.

    The runner is the deterministic gate between the caller (a
    workflow or an agent) and the tool handler. It enforces the
    contract in order: validate input, check permission, execute
    with retries, validate output, and classify the side effect.
    The runner never delegates validation or authorization to the
    model.
    """

    def __init__(
        self,
        tools: dict[str, ToolContract],
        granted_permissions: set[Permission] | None = None,
        approved_tools: set[str] | None = None,
        fast_mode: bool = True,
    ) -> None:
        self.tools = dict(tools)
        self.granted = (
            {Permission.READ}
            if granted_permissions is None
            else set(granted_permissions)
        )
        self.approved = set(approved_tools or set())
        self.fast_mode = fast_mode  # skip real sleeps in sketch
        self.rng = random.Random(2027)
        self.log: list[str] = []

    def _check_permission(self, contract: ToolContract) -> str | None:
        """Return an error string if the permission is missing."""
        if contract.permission not in self.granted:
            return (
                f"Permission denied: {contract.permission.name} "
                f"required for tool {contract.name}"
            )
        if contract.permission == Permission.ELEVATED:
            if contract.name not in self.approved:
                return (
                    f"Elevated tool {contract.name} "
                    f"requires explicit human approval"
                )
        return None

    def _execute_with_retries(
        self, contract: ToolContract, data: dict[str, Any]
    ) -> ToolResult:
        """Call the handler with retries for transient failures."""
        attempts = 0
        max_attempts = contract.max_retries
        if contract.side_effect is SideEffect.NON_IDEMPOTENT:
            max_attempts = 1
        while attempts < max_attempts:
            attempts += 1
            try:
                output = contract.handler(data)
                errors = contract.output_schema.validate(output)
                if errors:
                    return ToolResult(
                        success=False,
                        error_code="output_validation",
                        error_message="; ".join(errors),
                        attempts=attempts,
                        side_effect=contract.side_effect,
                    )
                return ToolResult(
                    success=True,
                    output=output,
                    attempts=attempts,
                    side_effect=contract.side_effect,
                )
            except ToolError as exc:
                if exc.code not in contract.retryable_errors:
                    return ToolResult(
                        success=False,
                        error_code=exc.code,
                        error_message=exc.message,
                        attempts=attempts,
                        side_effect=contract.side_effect,
                    )
                self.log.append(
                    f"  Retry {attempts}/{max_attempts}: "
                    f"{exc.code} - {exc.message}"
                )
                if attempts < max_attempts:
                    delay = tool_backoff_delay(attempts, self.rng)
                    if not self.fast_mode:
                        time.sleep(delay)
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    success=False,
                    error_code="unexpected",
                    error_message=str(exc),
                    attempts=attempts,
                    side_effect=contract.side_effect,
                )
        return ToolResult(
            success=False,
            error_code="max_retries_exceeded",
            error_message=(
                f"Tool {contract.name} failed after "
                f"{max_attempts} attempts"
            ),
            attempts=attempts,
            side_effect=contract.side_effect,
        )

    def invoke(
        self, contract: ToolContract, data: dict[str, Any]
    ) -> ToolResult:
        """Invoke a governed tool through the full contract pipeline."""
        self.log.append(f"Invoke: {contract.name}")

        registered = self.tools.get(contract.name)
        if registered is not contract:
            return ToolResult(
                success=False,
                error_code="unregistered_contract",
                error_message="contract is not the registered tool object",
                side_effect=contract.side_effect,
            )

        # Step 1: validate input against the input schema.
        errors = contract.input_schema.validate(data)
        if errors:
            self.log.append(
                f"  Input validation failed: {errors}"
            )
            return ToolResult(
                success=False,
                error_code="input_validation",
                error_message="; ".join(errors),
                side_effect=contract.side_effect,
            )

        # Step 2: check permission and approval.
        perm_error = self._check_permission(contract)
        if perm_error is not None:
            self.log.append(f"  {perm_error}")
            return ToolResult(
                success=False,
                error_code="permission_denied",
                error_message=perm_error,
                side_effect=contract.side_effect,
            )

        # Step 3: execute with retries.
        result = self._execute_with_retries(contract, data)
        self.log.append(
            f"  Result: success={result.success}, "
            f"attempts={result.attempts}"
        )
        return result


# ------------------------------------------------------------------
# Concrete tool definitions
# ------------------------------------------------------------------


def _handler_search(data: dict[str, Any]) -> dict[str, Any]:
    """Read-only knowledge search tool handler (sketch)."""
    query = data["query"]
    return {
        "passages": [
            f"Passage matching '{query}': context windows are "
            "budgeted by relevance and recency.",
        ],
        "count": 1,
    }


def _handler_log_append(data: dict[str, Any]) -> dict[str, Any]:
    """Idempotent log-append tool handler (sketch).

    A real implementation would use the run_id as an idempotency
    key so a retry after a crash does not duplicate the entry.
    """
    return {
        "run_id": data["run_id"],
        "status": "logged",
    }


# Simulated transient failure counter for the retry demo.
_retry_counter = {"calls": 0}


def _handler_fetch_price(data: dict[str, Any]) -> dict[str, Any]:
    """Read-only price fetch that fails twice then succeeds.

    The handler simulates a transient rate-limit error on the
    first two calls and succeeds on the third, demonstrating that
    the runner retries retryable errors and stops on permanent ones.
    """
    _retry_counter["calls"] += 1
    if _retry_counter["calls"] <= 2:
        raise ToolError("rate_limit", "Service temporarily busy")
    return {
        "symbol": data["symbol"],
        "price": 1.0850,
        "currency": "USD",
    }


def _handler_send_email(data: dict[str, Any]) -> dict[str, Any]:
    """Non-idempotent email-send handler (sketch).

    This handler is never retried automatically because its side
    effect is non-idempotent. The runner's retryable error set
    excludes it, and the permission level requires human approval.
    """
    return {
        "recipient": data["recipient"],
        "subject": data["subject"],
        "status": "sent",
    }


def _build_tools() -> dict[str, ToolContract]:
    """Build the four demonstration tools with full contracts."""
    search_contract = ToolContract(
        name="search_knowledge",
        description="Search the knowledge corpus for passages.",
        input_schema=Schema(fields=[
            FieldSpec("query", str, True,
                      lambda v: len(v) > 0),
            FieldSpec("max_results", int, False,
                      lambda v: 1 <= v <= 20),
        ]),
        output_schema=Schema(fields=[
            FieldSpec("passages", list, True),
            FieldSpec("count", int, True),
        ]),
        permission=Permission.READ,
        side_effect=SideEffect.READ_ONLY,
        handler=_handler_search,
    )

    log_contract = ToolContract(
        name="append_run_log",
        description="Append a run record to the audit log.",
        input_schema=Schema(fields=[
            FieldSpec("run_id", str, True,
                      lambda v: len(v) > 0),
            FieldSpec("outcome", str, True),
        ]),
        output_schema=Schema(fields=[
            FieldSpec("run_id", str, True),
            FieldSpec("status", str, True),
        ]),
        permission=Permission.WRITE,
        side_effect=SideEffect.IDEMPOTENT,
        handler=_handler_log_append,
    )

    price_contract = ToolContract(
        name="fetch_price",
        description="Fetch the latest price for a symbol.",
        input_schema=Schema(fields=[
            FieldSpec("symbol", str, True,
                      lambda v: len(v) >= 3),
        ]),
        output_schema=Schema(fields=[
            FieldSpec("symbol", str, True),
            FieldSpec("price", float, True),
            FieldSpec("currency", str, True),
        ]),
        permission=Permission.READ,
        side_effect=SideEffect.READ_ONLY,
        handler=_handler_fetch_price,
        max_retries=4,
    )

    email_contract = ToolContract(
        name="send_email",
        description="Send an email to a recipient.",
        input_schema=Schema(fields=[
            FieldSpec(
                "recipient",
                str,
                True,
                lambda v: v == v.strip() and "@" in v and " " not in v,
            ),
            FieldSpec("subject", str, True),
            FieldSpec("body", str, False),
        ]),
        output_schema=Schema(fields=[
            FieldSpec("recipient", str, True),
            FieldSpec("subject", str, True),
            FieldSpec("status", str, True),
        ]),
        permission=Permission.ELEVATED,
        side_effect=SideEffect.NON_IDEMPOTENT,
        handler=_handler_send_email,
        max_retries=1,  # never retry non-idempotent tools
        retryable_errors=(),  # no retryable errors
    )

    return {
        search_contract.name: search_contract,
        log_contract.name: log_contract,
        price_contract.name: price_contract,
        email_contract.name: email_contract,
    }


# ------------------------------------------------------------------
# Tool selection (model-directed, optional live path)
# ------------------------------------------------------------------


def select_tool(
    tools: dict[str, ToolContract],
    user_request: str,
) -> str | None:
    """Select a tool by name given a natural-language request.

    In sketch mode the selection is rule-based. In live mode the
    model reads the tool descriptions and picks one, but the
    runner still validates and authorizes the call.
    """
    if RUN_LIVE and client is not None:
        descriptions = "\n".join(
            f"- {name}: {tc.description}"
            for name, tc in tools.items()
        )
        prompt = (
            f"Available tools:\n{descriptions}\n\n"
            f"User request: {user_request}\n"
            "Return only the tool name."
        )
        response = client.responses.create(
            model=MODEL,
            input=prompt,
            max_output_tokens=50,
        )
        if response.status != "completed" or not response.output_text:
            return None
        name = response.output_text.strip()
        return name if name in tools else None
    # Rule-based sketch selection.
    request_lower = user_request.lower()
    if "search" in request_lower or "find" in request_lower:
        return "search_knowledge"
    if "log" in request_lower or "record" in request_lower:
        return "append_run_log"
    if "price" in request_lower:
        return "fetch_price"
    if "email" in request_lower or "send" in request_lower:
        return "send_email"
    return None


# ------------------------------------------------------------------
# Demo driver
# ------------------------------------------------------------------


def main() -> None:
    """Run the tool-engineering demo from the project root."""
    tools = _build_tools()

    # A runner with WRITE permission granted but no ELEVATED approval.
    runner = ToolRunner(
        tools=tools,
        granted_permissions={Permission.READ, Permission.WRITE},
        approved_tools=set(),  # no elevated tool is approved
        fast_mode=True,
    )

    print("=" * 60)
    print("Chapter 13 - Tool Engineering demo")
    print("=" * 60)

    # --- Tool 1: read-only search (success) ---
    print("\n--- Tool: search_knowledge ---")
    result = runner.invoke(
        tools["search_knowledge"],
        {"query": "context budget", "max_results": 5},
    )
    print(f"success={result.success}, attempts={result.attempts}")
    print(f"output={result.output}")

    # --- Tool 2: idempotent log append (success) ---
    print("\n--- Tool: append_run_log ---")
    result = runner.invoke(
        tools["append_run_log"],
        {"run_id": "run-013", "outcome": "success"},
    )
    print(f"success={result.success}, attempts={result.attempts}")
    print(f"output={result.output}")

    # --- Tool 3: read-only price fetch with retries ---
    print("\n--- Tool: fetch_price (retries on rate_limit) ---")
    _retry_counter["calls"] = 0  # reset simulated failures
    result = runner.invoke(
        tools["fetch_price"],
        {"symbol": "EUR_USD"},
    )
    print(f"success={result.success}, attempts={result.attempts}")
    print(f"output={result.output}")

    # --- Tool 4: non-idempotent email (permission denied) ---
    print("\n--- Tool: send_email (elevated, not approved) ---")
    result = runner.invoke(
        tools["send_email"],
        {
            "recipient": "analyst@example.com",
            "subject": "Signal alert",
            "body": "EUR_USD signal triggered.",
        },
    )
    print(f"success={result.success}")
    print(f"error_code={result.error_code}")
    print(f"error_message={result.error_message}")

    # --- Input validation failure ---
    print("\n--- Tool: search_knowledge (empty query) ---")
    result = runner.invoke(
        tools["search_knowledge"],
        {"query": ""},
    )
    print(f"success={result.success}")
    print(f"error_code={result.error_code}")
    print(f"error_message={result.error_message}")

    # --- Tool selection ---
    print("\n--- Tool selection ---")
    for request in [
        "Search for context budgeting techniques.",
        "Fetch the latest price for EUR_USD.",
        "Send an email to the analyst.",
    ]:
        selected = select_tool(tools, request)
        print(f"  '{request}' -> {selected}")

    # --- Runner log ---
    print("\n--- Runner log ---")
    for line in runner.log:
        print(line)

    # --- Contract summary table ---
    print("\n--- Contract summary ---")
    for name, tc in tools.items():
        print(
            f"  {name}: perm={tc.permission.name}, "
            f"effect={tc.side_effect.name}, "
            f"max_retries={tc.max_retries}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
