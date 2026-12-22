"""Lesson 15: Running it as a service.

Run it with a model server running: `python main.py` serves the shop support bot on http://127.0.0.1:8000 and writes a trace
of every question to `traces.jsonl` next to this file. `python main.py show` prints those traces as a tree.

Parts 1 to 3 (redaction, the trace recorder and reading a trace back) are the code of lesson 14, written for you. Part 4, the web
service, is this lesson.
"""

import asyncio
import functools
import ipaddress
import json
import logging
import re
import sys
import threading
import time
import traceback
import uuid
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import LLMResult
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langsmith.utils import tracing_is_enabled
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# Where the service listens. 127.0.0.1 is the address of your own computer ("localhost"): only programs on this computer can
# connect to it. 8000 is a port, the number that tells the computer which program a connection is for; it is a common choice
# for a development server and nothing special.
HOST = "127.0.0.1"
PORT = 8000

# Where the traces go: one JSON object per line, in a file next to this one.
TRACE_PATH = Path(__file__).with_name("traces.jsonl")

# The most bytes that a request body may hold. A question is a sentence or two; a body of 4,096 bytes (4 KiB) holds far more than
# the longest allowed message, with room for the JSON around it, and nothing close to the size that would tie the service up.
MAX_BODY_BYTES = 4096

# The most characters in one message, and the shape of a thread id (1 to 64 letters, digits, hyphens or underscores).
MAX_MESSAGE_CHARS = 500
THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

# The most seconds that one question may take, from the request arriving to the answer ending. A model can hang, and a request
# that never ends holds its thread's lock and a worker for ever. 30 seconds is longer than a small local model needs for a short
# answer, and short enough that a person has not given up waiting.
REQUEST_TIMEOUT_SECONDS = 30

# The recursion limit of the agent (lesson 5): the most steps one question may take. The longest normal question here (a model call, a
# tool, a model call, a second tool and a final model call) takes 5 steps, and each further round of tools adds 2, so 12 allows five
# rounds of tools and still stops a loop quickly.
RECURSION_LIMIT = 12

# Settings for the server program itself: how many connections it accepts at once (more get "503 Service Unavailable"), how many
# seconds it keeps an idle connection open, and how many seconds it waits for running requests when it is told to stop.
# 20 connections is plenty for one laptop and keeps a flood of connections from using up its memory. 3 seconds is long enough to reuse a
# connection for the next question, and short enough not to hold a slot for an idle one (uvicorn's own default is 5). 10 seconds
# lets a question that is half way through finish, and does not make Ctrl+C feel stuck.
MAX_CONNECTIONS = 20
KEEP_ALIVE_SECONDS = 3
SHUTDOWN_SECONDS = 10

# A trace keeps at most this many characters of any text, this many items of any list or dictionary, and this many levels of
# nesting. A trace that holds everything is large, slow and a bigger risk (see the lesson).
MAX_TRACE_TEXT = 300
MAX_TRACE_ITEMS = 20
MAX_TRACE_DEPTH = 6

# What replaces a value that must not be written down.
REDACTED = "[redacted]"

# The keys of a record that hold ids that this lesson made, and the shape of a standard UUID (eight, four, four, four and twelve
# hexadecimal digits, joined by hyphens). A UUID can start with two groups of digits, such as `94857231-9126-4bc7-...`, and the pattern
# for long numbers would cut it up. A UUID holds only the digits 0 to 9 and the letters a to f, so it cannot hold a secret, and the
# trace id that the service gives to the client has to be the one in the file.
ID_KEYS = frozenset({"run_id", "parent_run_id", "trace_id"})
UUID_SHAPE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)

# The words that make a dictionary key a secret: the key is split into words ("api_key", "apiKey" and "x-api-key" all hold
# the word "key"), and a value whose key holds any of these words is replaced. "tokens" is not "token", so a count such as
# `input_tokens` stays readable.
SECRET_KEY_WORDS = frozenset(
    {"password", "passwd", "pwd", "secret", "token", "key", "apikey", "authorization", "cookie", "credential", "credentials"}
)

# The shapes of text that `redact_text` replaces, in the order that it tries them. Each replacement says what was removed, never the
# text. This is a net with holes (see the lesson): it finds these shapes and nothing else.
#
# The patterns for keys and settings do not start with `\b` (a word edge). A `\b` would find `sk-...` in `my key sk-...` but not in
# `xsk-...` or `my_sk-...`, where letters and underscores run into the key. Without it these are found too, and so are a few harmless
# words that happen to end in `sk` or `pk` and carry on with sixteen or more letters after a hyphen (see the lesson).
REDACTION_PATTERNS: dict[str, re.Pattern[str]] = {
    # The user name and password in an address such as https://sam:hunter2@example.com.
    "url credentials": re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"),
    # A login sent in a header: the word Bearer, then the token; or `Authorization: Basic`, then the encoded user name and password.
    "bearer token": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    "basic login": re.compile(r"\bAuthorization\s*[=:]\s*Basic\s+[A-Za-z0-9+/=]{4,}", re.IGNORECASE),
    # Keys with a well-known start: OpenAI-style (sk-), GitHub (ghp_, gho_, ghs_, github_pat_), GitLab (glpat-), Slack (xox) and
    # AWS (AKIA) and Google (AIza).
    "api key": re.compile(
        r"(?:sk|pk|ghp|gho|ghs|github_pat|glpat|xox[abp])[-_][A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}\b|AIza[A-Za-z0-9_-]{35}"
    ),
    # A JSON web token (JWT): three parts joined by full stops, the first starting `eyJ`.
    "web token": re.compile(r"eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]*"),
    # A setting written out in text: `password=...`, `token: ...`, `api_key=...`, `"password": "..."` (in JSON text) and `password is ...`.
    # The value is a quoted text (which may hold spaces) or a run of characters up to the next space.
    "credential": re.compile(
        r"(?:password|passwd|pwd|secret|token|api[_-]?key)\b[\"']?(?:\s*[=:]|\s+is\b)\s*(?:\"[^\"]*\"|'[^']*'|\S+)", re.IGNORECASE
    ),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    # Ten or more digits, which may be split by single spaces or dashes: a phone number or a card number.
    "long number": re.compile(r"(?<!\w)\+?\d(?:[\s-]?\d){9,}(?!\w)"),
}

# The orders that the shop can look up: the item, and how many days ago it was delivered (`None` while it is still on its way).
# The ids and items are made up.
ORDERS: dict[str, dict[str, Any]] = {
    "ord-1001": {"item": "mug", "delivered_days_ago": 12},
    "ord-1002": {"item": "kettle", "delivered_days_ago": None},
    "ord-1003": {"item": "lamp", "delivered_days_ago": 45},
}

# An item can be returned up to this many days after it was delivered.
RETURN_WINDOW_DAYS = 30

SYSTEM_PROMPT = (
    "You are a shop support assistant. Use the tools to look up orders and to check whether an item can be returned. "
    "Never guess. If a tool returns an error, say so. Answer in one or two short sentences."
)

# The records of a trace file must have at least these keys.
RECORD_KEYS = ("trace_id", "run_id", "parent_run_id", "kind", "name", "started_at", "duration_ms", "status")

logger = logging.getLogger("shop.service")


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class ApiError(Exception):
    """An error that the service reports to the client: an HTTP status, a short code for programs and a message for people."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class TraceFileError(ValueError):
    """Raised when a trace file cannot be read."""


def order_status(order_id: str) -> str:
    """Say where an order is: on its way, or delivered and how many days ago. The id looks like ord-1001."""
    order = _find_order(order_id)
    days = order["delivered_days_ago"]
    if days is None:
        return f"Order {order_id} ({order['item']}) has shipped and is on its way."
    return f"Order {order_id} ({order['item']}) was delivered {days} days ago."


def return_check(order_id: str) -> str:
    """Say whether an order can be returned, and why. The id looks like ord-1001."""
    order = _find_order(order_id)
    days = order["delivered_days_ago"]
    if days is None:
        return f"Order {order_id} ({order['item']}) has not been delivered yet, so it cannot be returned."
    if days <= RETURN_WINDOW_DAYS:
        return f"Order {order_id} ({order['item']}) can be returned: it was delivered {days} days ago."
    return f"Order {order_id} ({order['item']}) cannot be returned: it was delivered {days} days ago."


def _find_order(order_id: str) -> dict[str, Any]:
    try:
        return ORDERS[order_id]
    except KeyError:
        raise ToolException(f"Unknown order {order_id!r}. Known orders: {', '.join(ORDERS)}.") from None


def make_tools() -> list[BaseTool]:
    """The bot's two tools, which report their own errors to the model (lesson 13)."""
    return [StructuredTool.from_function(function, handle_tool_error=True) for function in (order_status, return_check)]


def make_bot(model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """The support bot: an agent (lesson 5) with the two tools. The checkpointer (lesson 9) saves every thread's conversation."""
    return create_agent(model, make_tools(), system_prompt=SYSTEM_PROMPT, checkpointer=checkpointer)


def external_tracing_enabled() -> bool:
    """Whether LangChain is set to send its traces to the LangSmith service. It is off unless an environment variable switches it on."""
    return bool(tracing_is_enabled())


# --- Part 1: redaction (lesson 14, written for you) -----------------------------------------------------------------------


# Replace every match of every pattern in `REDACTION_PATTERNS`, in order, with `[redacted: <label>]`, where the label is the
# pattern's name: `redact_text("write to a@example.com")` is `"write to [redacted: email address]"`. Text with none of the
# shapes comes back as it was.
def redact_text(text: str) -> str:
    """The text with every secret and piece of personal data that the patterns find replaced by a label."""
    for label, pattern in REDACTION_PATTERNS.items():
        text = pattern.sub(f"[redacted: {label}]", text)
    return text


# Whether a dictionary key names a secret. Put a `_` between a lower-case letter or digit and a capital that follows it
# (so `apiKey` becomes `api_Key`), make it lower case, split it at every run of characters that are not letters or digits, and
# say yes when any word is in `SECRET_KEY_WORDS`. `is_secret_key("x-api-key")` and `is_secret_key("accessToken")` are true;
# `is_secret_key("input_tokens")` and `is_secret_key("order_id")` are false.
def is_secret_key(key: str) -> bool:
    """Whether a key names a password, token, key or other secret."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower()
    return any(word in SECRET_KEY_WORDS for word in re.split(r"[^a-z0-9]+", spaced))


# Make a value safe to write down, and small. It returns something that `json.dumps` accepts:
# - `None`, `True`/`False` and floats come back as they are;
# - a whole number goes through `redact_text(str(value))` and comes back as the number when that changed nothing, and as the
#   label when it did (a ten-digit number looks like a phone or card number, and a number in a tool's arguments can be one);
# - text goes through `redact_text` FIRST and is cut to `MAX_TRACE_TEXT` characters AFTER, with `…` added when it was cut. (Cut
#   first and a secret cut in half no longer matches its pattern, and half of it is written down.);
# - a dictionary becomes a new dictionary with text keys: each key goes through `redact_text`, and a value whose key
#   `is_secret_key` becomes `REDACTED` without being looked at. It keeps at most `MAX_TRACE_ITEMS` items. The one exception is an id: a
#   value whose key is in `ID_KEYS` and whose text is exactly in `UUID_SHAPE` is kept as it is, so that a run id such as
#   `94857231-9126-4bc7-8a3e-0123456789ab` is not cut up as a long number. Any other value of those keys is made safe like text;
# - a list or tuple becomes a list of its first `MAX_TRACE_ITEMS` items, each made safe;
# - anything else becomes text with `str(value)`, made safe like any text.
# `depth` counts the levels so far. At `MAX_TRACE_DEPTH` a dictionary, list or tuple is not looked into: return `"[too deep]"`.
def redact_value(value: Any, depth: int = 0) -> Any:
    """A copy of the value that holds no secrets, is no larger than the limits, and can be written as JSON."""
    if value is None or isinstance(value, bool | float):
        return value
    if isinstance(value, int):
        text = redact_text(str(value))
        return value if text == str(value) else text
    if isinstance(value, Mapping):
        if depth >= MAX_TRACE_DEPTH:
            return "[too deep]"
        return {
            redact_text(str(key)): _safe_item(str(key), item, depth)
            for key, item in list(value.items())[:MAX_TRACE_ITEMS]
        }
    if isinstance(value, list | tuple):
        if depth >= MAX_TRACE_DEPTH:
            return "[too deep]"
        return [redact_value(item, depth + 1) for item in value[:MAX_TRACE_ITEMS]]
    text = redact_text(value if isinstance(value, str) else str(value))
    return text if len(text) <= MAX_TRACE_TEXT else text[:MAX_TRACE_TEXT] + "…"


def _safe_item(key: str, item: Any, depth: int) -> Any:
    if is_secret_key(key):
        return REDACTED
    if key in ID_KEYS and isinstance(item, str) and UUID_SHAPE.fullmatch(item):
        return item
    return redact_value(item, depth + 1)


# --- Part 2: tracing (lesson 14, written for you) -------------------------------------------------------------------------


def message_summary(message: BaseMessage) -> dict[str, Any]:
    """A message as a small dictionary: its role (`human`, `ai`, `tool`, `system`), its text and the tools that it asks for."""
    summary: dict[str, Any] = {"role": message.type, "text": message.text}
    calls = getattr(message, "tool_calls", None)
    if calls:
        summary["tool_calls"] = [{"name": call["name"], "args": call["args"]} for call in calls]
    return summary


class TraceWriter:
    """Appends trace records to a file, one JSON object per line."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        # Callbacks can arrive from several threads at once (see the lesson), so one lock keeps each line whole.
        self._lock = threading.Lock()

    # Write one record. Make it safe with `redact_value` (the only way into the file, so that no record can skip it), turn it into
    # one line with `json.dumps(..., ensure_ascii=False)` and append the line and a new line to the file, opened with `open("a")` in
    # UTF-8 for this one write, so that nothing is left open. A trace holds what customers typed, so the file must be private: before
    # you open it, make sure that it exists with `self.path.touch(mode=0o600, exist_ok=True)` (mode 0600: the owner may read and write
    # it, nobody else may; the mode applies only when the file is made, and Windows ignores it). Hold the lock while you write.
    # A file that cannot be written
    # (`OSError`: the folder is missing, the disk is full) must not break the answer to the customer, and LangChain would log the error
    # with its text, which can hold a secret. So catch `OSError`, and log a warning with `logger.warning("Could not write a trace
    # record: %s", redact_text(str(error)))` instead of raising.
    def write(self, record: Mapping[str, Any]) -> None:
        """Append one redacted record to the file."""
        line = json.dumps(redact_value(record), ensure_ascii=False)
        try:
            with self._lock:
                self.path.touch(mode=0o600, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError as error:
            logger.warning("Could not write a trace record: %s", redact_text(str(error)))


@dataclass
class _OpenSpan:
    """A span that has started and not ended."""

    parent_run_id: str | None
    kind: str
    name: str
    input: Any
    thread_id: str | None
    started_at: str
    started_timer: float


class TraceRecorder(BaseCallbackHandler):
    """A LangChain callback handler that writes one record for every step of a run: each graph, node, model call and tool call.

    A **callback handler** is an object with methods that LangChain calls when something happens: `on_chat_model_start` when
    a model call begins, `on_tool_end` when a tool finishes, and so on. You pass it in the run's config
    (`{"callbacks": [recorder]}`) and LangChain calls it for the whole run, including the steps inside the graph.
    """

    def __init__(
        self,
        writer: TraceWriter,
        trace_id: str,
        *,
        wall_clock: Callable[[], float] = time.time,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.writer = writer
        self.trace_id = trace_id
        self.wall_clock = wall_clock
        self.timer = timer
        self.open_spans: dict[str, _OpenSpan] = {}
        self._lock = threading.Lock()

    # Remember that a step has started. Put an `_OpenSpan` in `self.open_spans` under `str(run_id)`, holding the lock:
    # - `parent_run_id` as text, or `None`;
    # - `started_at`: `self.wall_clock()` as a UTC time in ISO form with microseconds
    #   (`datetime.fromtimestamp(seconds, UTC).isoformat(timespec="microseconds")`);
    # - `started_timer`: `self.timer()`, for the duration;
    # - `thread_id`: `metadata["thread_id"]` when the metadata has one, else `None`.
    def start_span(
        self,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None,
        kind: str,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Note the start of a step."""
        started = _OpenSpan(
            parent_run_id=None if parent_run_id is None else str(parent_run_id),
            kind=kind,
            name=name,
            input=input,
            thread_id=(metadata or {}).get("thread_id"),
            started_at=datetime.fromtimestamp(self.wall_clock(), UTC).isoformat(timespec="microseconds"),
            started_timer=self.timer(),
        )
        with self._lock:
            self.open_spans[str(run_id)] = started

    # Finish a step and write its record. Take the span out of `self.open_spans` (holding the lock); a run id that was never started
    # (a start hook that failed) writes nothing and returns `None`. The record is a dictionary with these keys, in this order:
    # `trace_id`, `run_id`, `parent_run_id`, `kind`, `name`, `thread_id`, `started_at`, `duration_ms` (the timer's difference
    # times 1000, rounded to 3 decimals), `status` (`"error"` when `error` is given, else `"ok"`), `input`, `output`, `usage` and
    # `error`. Write it with `self.writer.write(record)` and return it.
    def end_span(
        self,
        run_id: uuid.UUID,
        *,
        output: Any = None,
        usage: Mapping[str, int] | None = None,
        error: Mapping[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Note the end of a step, and write its record."""
        with self._lock:
            span = self.open_spans.pop(str(run_id), None)
        if span is None:
            return None
        record = {
            "trace_id": self.trace_id,
            "run_id": str(run_id),
            "parent_run_id": span.parent_run_id,
            "kind": span.kind,
            "name": span.name,
            "thread_id": span.thread_id,
            "started_at": span.started_at,
            "duration_ms": round((self.timer() - span.started_timer) * 1000, 3),
            "status": "error" if error else "ok",
            "input": span.input,
            "output": output,
            "usage": None if usage is None else dict(usage),
            "error": None if error is None else dict(error),
        }
        self.writer.write(record)
        return record

    def fail_span(self, run_id: uuid.UUID, error: BaseException) -> None:
        """End a step with an error: its type and its message, never its traceback."""
        self.end_span(run_id, error={"type": type(error).__name__, "message": str(error)})

    # The graph and each of its nodes are "chains". LangChain passes the step's name in `kwargs["name"]`.
    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.start_span(run_id, parent_run_id, "chain", kwargs.get("name") or "chain", metadata=metadata)

    def on_chain_end(self, outputs: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self.end_span(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self.fail_span(run_id, error)

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self.fail_span(run_id, error)

    def on_tool_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self.fail_span(run_id, error)

    # A model call starts. `messages` is a list of lists of messages (one list for each prompt; a chat model gets one). Start a
    # span of kind `"model"`. Its name is `kwargs["invocation_params"]["_type"]` (the model's own name for its kind), or
    # `"chat model"` when that is not there. Its input is `{"message_count": <number of messages in the first list>, "last_message":
    # message_summary(<the last message of that list>)}`: the question that the model was just asked, not the whole history.
    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        prompt = messages[0] if messages else []
        recorded = {
            "message_count": len(prompt),
            "last_message": message_summary(prompt[-1]) if prompt else None,
        }
        name = (kwargs.get("invocation_params") or {}).get("_type", "chat model")
        self.start_span(run_id, parent_run_id, "model", name, input=recorded, metadata=metadata)

    # A model call ends. `response.generations[0][0].message` is the model's reply (an `AIMessage`). End the span with the output
    # `message_summary(<the reply>)` and the usage: the message's `usage_metadata` (a dictionary of `input_tokens`, `output_tokens`
    # and `total_tokens`) when the model reported one, else `None`. A fake model reports none unless the test gives one. A response with no
    # generations ends the span with no output.
    def on_llm_end(self, response: LLMResult, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        generations = response.generations[0] if response.generations else []
        message = getattr(generations[0], "message", None) if generations else None
        if message is None:
            self.end_span(run_id)
            return
        self.end_span(run_id, output=message_summary(message), usage=getattr(message, "usage_metadata", None))

    # A tool call starts. Start a span of kind `"tool"` named `serialized["name"]`, with `inputs` (the arguments as a dictionary)
    # as its input, or `{"input": input_str}` when LangChain passes none.
    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        recorded = inputs if inputs is not None else {"input": input_str}
        self.start_span(run_id, parent_run_id, "tool", name, input=recorded, metadata=metadata)

    # A tool call ends, and `output` is usually a `ToolMessage` (a plain value for some tools). A tool that raises `ToolException` with
    # `handle_tool_error=True` does NOT call `on_tool_error`: LangChain turns the error into a `ToolMessage` whose `status` is
    # `"error"` and calls THIS method, so a tool failure looks like a success unless you look. For such a message end the span with
    # the error `{"type": "ToolError", "message": <the message's text>}`. For any other output, end it with the text as the output:
    # `output.text` for a `ToolMessage`, `str(output)` for anything else.
    def on_tool_end(self, output: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        text = output.text if isinstance(output, ToolMessage) else str(output)
        if isinstance(output, ToolMessage) and output.status == "error":
            self.end_span(run_id, error={"type": "ToolError", "message": text})
        else:
            self.end_span(run_id, output=text)


# --- Part 3: reading a trace back (lesson 14, written for you) ------------------------------------------------------------


# Read a trace file into a list of records (dictionaries), in file order. A file that does not exist gives `[]`. Skip lines that are
# blank. A line that is not valid JSON, is not a JSON object, or lacks any of `RECORD_KEYS` raises `TraceFileError` with the message
# `Line N of <the file's name> is not a trace record.` (N counts from 1, blank lines included). The message never holds the line's
# text. Open the file in UTF-8 and close it when you are done.
def read_trace(path: Path | str) -> list[dict[str, Any]]:
    """The records of a trace file."""
    path = Path(path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if not isinstance(record, dict) or any(key not in record for key in RECORD_KEYS):
                raise TraceFileError(f"Line {number} of {path.name} is not a trace record.")
            records.append(record)
    return records


@dataclass
class SpanNode:
    """One step in the tree of a trace: its record and the steps inside it."""

    record: dict[str, Any]
    children: list["SpanNode"] = field(default_factory=list)


# Turn the flat list of records into trees. Make a `SpanNode` for every record. Two records with the same `run_id` raise
# `TraceFileError("Run id <id> appears twice.")`. A record whose `parent_run_id` is the `run_id` of another record becomes a child of
# that one. A record with no parent, or whose parent is not in the list (a file that was cut, or another trace's records
# filtered out), is a root. Roots and children are in the order of their `started_at`; records with the same `started_at` stay in file
# order. Return the roots.
def build_tree(records: list[dict[str, Any]]) -> list[SpanNode]:
    """The records as trees: each step under the step that started it."""
    ordered = sorted(records, key=lambda record: record["started_at"])
    nodes: dict[str, SpanNode] = {}
    for record in ordered:
        if record["run_id"] in nodes:
            raise TraceFileError(f"Run id {record['run_id']} appears twice.")
        nodes[record["run_id"]] = SpanNode(record)
    roots: list[SpanNode] = []
    for record in ordered:
        node = nodes[record["run_id"]]
        parent = nodes.get(record["parent_run_id"]) if record["parent_run_id"] else None
        (roots if parent is None else parent.children).append(node)
    return roots


# Draw the trees as text, one line for each step, two spaces of indent for each level: `<kind> <name> <duration_ms with 1 decimal> ms
# <status>`, then ` tokens=<total_tokens>` when the record has usage, then ` error=<type>: <message>` when it has an error. For example
# `  tool order_status 0.4 ms ok`. Lines are joined with a new line, and there is no new line at the end. No nodes give `""`.
def render_tree(nodes: list[SpanNode]) -> str:
    """The trees as indented text."""
    lines: list[str] = []

    def draw(node: SpanNode, depth: int) -> None:
        record = node.record
        line = f"{'  ' * depth}{record['kind']} {record['name']} {record['duration_ms']:.1f} ms {record['status']}"
        if record.get("usage"):
            line += f" tokens={record['usage'].get('total_tokens', 0)}"
        if record.get("error"):
            line += f" error={record['error']['type']}: {record['error']['message']}"
        lines.append(line)
        for child in node.children:
            draw(child, depth + 1)

    for node in nodes:
        draw(node, 0)
    return "\n".join(lines)


@dataclass(frozen=True)
class TraceSummary:
    """The totals of a trace: steps, errors, model calls (and how many reported no tokens), tool calls by name, and tokens."""

    spans: int
    errors: int
    model_calls: int
    model_calls_without_usage: int
    tool_calls: dict[str, int]
    total_tokens: int


def summarise_trace(records: list[dict[str, Any]]) -> TraceSummary:
    """Count what a trace holds. `total_tokens` adds only the model calls that reported usage, so it is a lower bound."""
    models = [record for record in records if record["kind"] == "model"]
    tool_calls: dict[str, int] = {}
    for record in records:
        if record["kind"] == "tool":
            tool_calls[record["name"]] = tool_calls.get(record["name"], 0) + 1
    return TraceSummary(
        spans=len(records),
        errors=sum(1 for record in records if record["status"] == "error"),
        model_calls=len(models),
        model_calls_without_usage=sum(1 for record in models if not record.get("usage")),
        tool_calls=tool_calls,
        total_tokens=sum((record.get("usage") or {}).get("total_tokens", 0) for record in models),
    )


# --- Part 4: running it as a service -------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatRequest:
    """A valid question: which conversation it belongs to, and what the customer said."""

    thread_id: str
    message: str


@dataclass(frozen=True)
class ChatReply:
    """The answer, and the trace id that finds this question's records in the trace file."""

    thread_id: str
    reply: str
    trace_id: str


# Check the decoded JSON of a request and return a `ChatRequest`. Every failure raises `ApiError(400, "bad_request", <message>)`:
# - the data is not a dictionary: `The body must be a JSON object with thread_id and message.`
# - it has a key other than `thread_id` and `message`: `Unknown fields: <the extra keys, sorted, joined with ", ">.`
# - `thread_id` is missing, is not text or does not match `THREAD_ID_PATTERN` entirely (`fullmatch`):
#   `thread_id must be 1 to 64 letters, digits, hyphens or underscores.`
# - `message` is missing or is not text, or is blank once stripped: `message must be text that is not blank.`
# - the stripped message is longer than `MAX_MESSAGE_CHARS`: `message must be at most 500 characters.` (use the constant).
# Never put the message's text in an error: it can hold a secret. The message is stripped in the `ChatRequest`.
def parse_chat_request(data: Any) -> ChatRequest:
    """Check the JSON of a request."""
    if not isinstance(data, dict):
        raise ApiError(400, "bad_request", "The body must be a JSON object with thread_id and message.")
    extra = sorted(set(data) - {"thread_id", "message"})
    if extra:
        raise ApiError(400, "bad_request", f"Unknown fields: {', '.join(map(str, extra))}.")
    thread_id = data.get("thread_id")
    if not isinstance(thread_id, str) or not THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ApiError(400, "bad_request", "thread_id must be 1 to 64 letters, digits, hyphens or underscores.")
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ApiError(400, "bad_request", "message must be text that is not blank.")
    message = message.strip()
    if len(message) > MAX_MESSAGE_CHARS:
        raise ApiError(400, "bad_request", f"message must be at most {MAX_MESSAGE_CHARS} characters.")
    return ChatRequest(thread_id, message)


# Read the body of a request, but never more than `limit` bytes. A body can be larger than it says, or have no declared size at all
# (a "chunked" body arrives in pieces), so check twice:
# 1. If the `Content-Length` header is there and is not a whole number, raise `ApiError(400, "bad_request", "Content-Length is not a
#    number.")`. If it is more than `limit`, raise `ApiError(413, "payload_too_large", "The request body is too large.")` WITHOUT
#    reading the body.
# 2. Read the body piece by piece with `request.stream()` (an async iterator of bytes), add up what has arrived, and raise the same 413
#    error as soon as the total passes `limit`. Do not read the rest.
# Return the bytes.
async def read_body(request: Request, limit: int = MAX_BODY_BYTES) -> bytes:
    """The request's body, or a 413 error when it is larger than `limit` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError:
            raise ApiError(400, "bad_request", "Content-Length is not a number.") from None
        if size > limit:
            raise ApiError(413, "payload_too_large", "The request body is too large.")
    body = bytearray()
    async for piece in request.stream():
        body += piece
        if len(body) > limit:
            raise ApiError(413, "payload_too_large", "The request body is too large.")
    return bytes(body)


# Refuse a request that a web page in the user's browser could send from another site. Two checks, both before the body is read:
# 1. A browser always adds an `Origin` header (the site that the page came from) to a cross-site POST, and a program such as `curl` adds
#    none. So a request with no `Origin` is let through, and a request with an `Origin` that is not on this computer is refused with
#    `ApiError(403, "forbidden_origin", ...)`. An origin is on this computer when its scheme is `http` or `https` and its host name is
#    `localhost` or an address that `ipaddress.ip_address(...).is_loopback` accepts (`urlsplit(origin).hostname` gives the host).
#    The `Origin` of a page from a file or a sandbox is the text `null`, which is not on this computer either.
# 2. The `Content-Type` must be `application/json` (ignoring upper case and anything after a `;`, such as `; charset=utf-8`), else
#    `ApiError(415, "unsupported_media_type", ...)`. A page can send `text/plain`, a form or a file body to any address with no
#    permission check at all; `application/json` makes the browser first ask the server, in a **preflight** request, whether the page
#    may send it, and this service never says yes.
def check_browser_request(request: Request) -> None:
    """Refuse a request from a web page on another site, and a body that is not declared as JSON."""
    origin = request.headers.get("origin")
    if origin is not None and not _is_local_origin(origin):
        raise ApiError(403, "forbidden_origin", "Requests from a web page on another site are refused.")
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise ApiError(415, "unsupported_media_type", "Send the body as JSON with the header Content-Type: application/json.")


def _is_local_origin(origin: str) -> bool:
    try:
        parts = urlsplit(origin)
        host = parts.hostname
        return parts.scheme in ("http", "https") and host is not None and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


async def read_chat_request(request: Request) -> ChatRequest:
    """Check where the request came from, read its body with the size limit, decode the JSON and check it."""
    check_browser_request(request)
    body = await read_body(request)
    try:
        data = json.loads(body)
    except ValueError:
        raise ApiError(400, "bad_request", "The body must be valid JSON.") from None
    return parse_chat_request(data)


class ThreadLocks:
    """One lock for each thread id, so that two questions on the same thread run one after the other.

    A **lock** lets one task at a time into a piece of code; the others wait their turn.
    """

    def __init__(self) -> None:
        # Locks that nobody holds or waits for are dropped, so the table does not grow with every thread id ever seen.
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    def __len__(self) -> int:
        return len(self._locks)

    # An async context manager (`@asynccontextmanager`, used as `async with locks.hold(thread_id):`). Find the lock for `thread_id` in
    # `self._locks`, or make a new `asyncio.Lock()` and keep it there. Then take the lock (`async with lock:`) and `yield`. Two
    # threads with different ids never wait for each other.
    @asynccontextmanager
    async def hold(self, thread_id: str) -> AsyncIterator[None]:
        """Wait for this thread's turn, and keep it until the block ends."""
        lock = self._locks.get(thread_id)
        if lock is None:
            lock = self._locks[thread_id] = asyncio.Lock()
        async with lock:
            yield


@dataclass
class ShopService:
    """Everything that the endpoints share. It is made once, when the app is made, and not for each request."""

    graph: CompiledStateGraph
    writer: TraceWriter
    locks: ThreadLocks
    timeout: float


@dataclass(frozen=True)
class Run:
    """What one question needs to run the graph: its input, its config and its trace id."""

    inputs: dict[str, Any]
    config: dict[str, Any]
    trace_id: str


def prepare_run(service: ShopService, chat: ChatRequest) -> Run:
    """Make the input and the config for one question: the thread, a new trace recorder, the step limit and a run id.

    The run id is the trace id: LangChain gives the outermost step of the run this id, so the reply can carry it.
    """
    run_id = uuid.uuid4()
    recorder = TraceRecorder(service.writer, str(run_id))
    config = {
        "configurable": {"thread_id": chat.thread_id},
        "callbacks": [recorder],
        "run_id": run_id,
        "recursion_limit": RECURSION_LIMIT,
    }
    return Run({"messages": [{"role": "user", "content": chat.message}]}, config, str(run_id))


TIMEOUT_ERROR = ApiError(504, "timeout", "The bot took too long to answer. Please try again.")


# Answer one question. Make the run with `prepare_run`. Then, inside `asyncio.timeout(service.timeout)` (which covers the wait for the
# lock as well as the run), hold the thread's lock with `service.locks.hold(chat.thread_id)` and run the graph with
# `await service.graph.ainvoke(run.inputs, run.config)`. When the time runs out `asyncio.timeout` raises `TimeoutError`: raise
# `TIMEOUT_ERROR` instead. Return a `ChatReply` with the text of the last message of the result's `messages`.
async def answer_chat(service: ShopService, chat: ChatRequest) -> ChatReply:
    """Run the graph for one question, one thread at a time, within the time limit."""
    run = prepare_run(service, chat)
    try:
        async with asyncio.timeout(service.timeout):
            async with service.locks.hold(chat.thread_id):
                result = await service.graph.ainvoke(run.inputs, run.config)
    except TimeoutError:
        raise TIMEOUT_ERROR from None
    return ChatReply(chat.thread_id, result["messages"][-1].text, run.trace_id)


def sse_event(event: str, data: dict[str, Any]) -> str:
    """One server-sent event: a line `event: <name>`, a line `data: <JSON>` and a blank line to end it."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def error_response(error: ApiError) -> JSONResponse:
    """The JSON body of an error: `{"error": {"code": ..., "message": ...}}`, with the error's status."""
    return JSONResponse({"error": {"code": error.code, "message": error.message}}, status_code=error.status)


# Stream one answer as server-sent events. This is an async generator: it `yield`s the text of each event (use `sse_event`). Run it
# like `answer_chat`: `prepare_run`, then `asyncio.timeout(service.timeout)` around holding the thread's lock and streaming the graph with
# `service.graph.astream(run.inputs, run.config, stream_mode="messages")`, which yields `(chunk, metadata)` pairs as the model
# writes. For each chunk that is an `AIMessageChunk` with text, yield `sse_event("token", {"text": chunk.text})`. When the run ends,
# yield `sse_event("done", {"thread_id": ..., "trace_id": ...})`. The response has already started, so an error cannot change the status
# any more: tell the client with an `error` event and end the stream. A timeout gives `sse_event("error", {"code": "timeout",
# "message": TIMEOUT_ERROR.message})`. Any other `Exception` goes to `log_unexpected(error)` and gives the `error` event with the
# `code` and `message` that it returns (see `guarded`). Never put the exception's text in an event.
async def stream_events(service: ShopService, chat: ChatRequest) -> AsyncIterator[str]:
    """The server-sent events of one answer."""
    run = prepare_run(service, chat)
    try:
        async with asyncio.timeout(service.timeout):
            async with service.locks.hold(chat.thread_id):
                async for chunk, _metadata in service.graph.astream(run.inputs, run.config, stream_mode="messages"):
                    if isinstance(chunk, AIMessageChunk) and chunk.text:
                        yield sse_event("token", {"text": chunk.text})
        yield sse_event("done", {"thread_id": chat.thread_id, "trace_id": run.trace_id})
    except TimeoutError:
        yield sse_event("error", {"code": TIMEOUT_ERROR.code, "message": TIMEOUT_ERROR.message})
    except Exception as error:
        internal = log_unexpected(error)
        yield sse_event("error", {"code": internal.code, "message": internal.message})


def log_unexpected(error: BaseException) -> ApiError:
    """Log an error that nobody planned for, with secrets removed, and return the safe error to send to the client.

    The log line holds an error id and the redacted traceback. The client gets only the id, so that it can quote it and the operator
    can find the line. The client never gets the error's text or a traceback: both can hold secrets, file paths and code.
    """
    error_id = uuid.uuid4().hex[:12]
    details = "".join(traceback.format_exception(error))
    logger.error("Unexpected error %s: %s", error_id, redact_text(details))
    return ApiError(500, "internal_error", f"Something went wrong on our side. Error id: {error_id}.")


Endpoint = Callable[[Request], Awaitable[Response]]


# Wrap an endpoint so that it never lets an error out. Return an `async def` that calls `await endpoint(request)` and returns its response,
# with `@functools.wraps(endpoint)` so that it keeps the endpoint's name. An `ApiError` becomes `error_response(error)`. Any other
# `Exception` becomes `error_response(log_unexpected(error))`. (An error that escapes to Starlette is logged by the server program with
# its text and traceback, secrets included, and shown to the client when the app runs in debug mode; this is why it is caught here.)
def guarded(endpoint: Endpoint) -> Endpoint:
    """The endpoint, with its errors turned into safe JSON responses."""

    @functools.wraps(endpoint)
    async def wrapper(request: Request) -> Response:
        try:
            return await endpoint(request)
        except ApiError as error:
            return error_response(error)
        except Exception as error:
            return error_response(log_unexpected(error))

    return wrapper


async def health_endpoint(request: Request) -> Response:
    """`GET /health`: says that the service is running. It does not call the model, so it does not show that the model is up."""
    return JSONResponse({"status": "ok"})


async def chat_endpoint(request: Request) -> Response:
    """`POST /chat`: one question in, one answer out."""
    chat = await read_chat_request(request)
    reply = await answer_chat(request.app.state.shop, chat)
    return JSONResponse({"thread_id": reply.thread_id, "reply": reply.reply, "trace_id": reply.trace_id})


async def stream_endpoint(request: Request) -> Response:
    """`POST /chat/stream`: one question in, the answer out as server-sent events as the model writes it."""
    chat = await read_chat_request(request)
    events = stream_events(request.app.state.shop, chat)
    return StreamingResponse(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def http_error_handler(request: Request, error: Exception) -> Response:
    """Turn Starlette's own errors (a path that does not exist, a wrong method) into the same JSON body as ours."""
    assert isinstance(error, HTTPException)
    phrase = HTTPStatus(error.status_code).phrase
    response = error_response(ApiError(error.status_code, "http_error", phrase))
    response.headers.update(error.headers or {})
    return response


# Build the application. `Starlette(...)` with `debug=False` (debug mode sends the traceback of an error to the client), these routes, each
# endpoint wrapped in `guarded`, and `exception_handlers={HTTPException: http_error_handler}`:
# - `/health` with GET, `health_endpoint`
# - `/chat` with POST, `chat_endpoint`
# - `/chat/stream` with POST, `stream_endpoint`
# Make ONE checkpointer (`checkpointer`, or a new `InMemorySaver()` when it is `None`) and ONE graph with `make_bot(model, saver)`, and
# keep them for the life of the app in `app.state.shop`, as a `ShopService` with a `TraceWriter(trace_path)`, a new `ThreadLocks()`
# and the timeout. A graph or a checkpointer made inside an endpoint would forget every conversation after one request.
def create_app(
    model: BaseChatModel,
    trace_path: Path | str = TRACE_PATH,
    *,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Starlette:
    """The shop support service as an ASGI application."""
    app = Starlette(
        debug=False,
        routes=[
            Route("/health", guarded(health_endpoint), methods=["GET"]),
            Route("/chat", guarded(chat_endpoint), methods=["POST"]),
            Route("/chat/stream", guarded(stream_endpoint), methods=["POST"]),
        ],
        exception_handlers={HTTPException: http_error_handler},
    )
    saver = InMemorySaver() if checkpointer is None else checkpointer
    app.state.shop = ShopService(make_bot(model, saver), TraceWriter(trace_path), ThreadLocks(), timeout)
    return app


# Make the settings for the server program (uvicorn). Refuse any host that is not on this computer: `localhost`, or an address that
# `ipaddress.ip_address(host).is_loopback` accepts (`127.0.0.1`, `::1`). Anything else, including `0.0.0.0` (every network card of this
# computer) and a name that is not an address, raises `ValueError` with `Refusing to listen on <host>: only this computer may connect.
# Use 127.0.0.1.` Otherwise return `uvicorn.Config(app, host=host, port=port, ...)` with `access_log=False` (the access log is the line
# that the server writes for every request; it holds the whole address, including the query string after the `?`, which may hold a
# secret), `limit_concurrency=MAX_CONNECTIONS`, `timeout_keep_alive=KEEP_ALIVE_SECONDS` and
# `timeout_graceful_shutdown=SHUTDOWN_SECONDS`. Making a `Config` opens nothing.
def server_config(app: Starlette, host: str = HOST, port: int = PORT) -> uvicorn.Config:
    """The settings for serving the app on this computer only."""
    try:
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError(f"Refusing to listen on {host}: only this computer may connect. Use {HOST}.")
    return uvicorn.Config(
        app,
        host=host,
        port=port,
        access_log=False,
        limit_concurrency=MAX_CONNECTIONS,
        timeout_keep_alive=KEEP_ALIVE_SECONDS,
        timeout_graceful_shutdown=SHUTDOWN_SECONDS,
    )


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        print(render_tree(build_tree(read_trace(TRACE_PATH))))
        return
    if external_tracing_enabled():
        sys.exit(
            "LangSmith tracing is switched on in your environment, so LangChain would send every conversation to the LangSmith "
            "service, without the redaction of this lesson. Unset LANGSMITH_TRACING, LANGSMITH_TRACING_V2, LANGCHAIN_TRACING and "
            "LANGCHAIN_TRACING_V2 (any of them set to true switches it on) and start again."
        )
    app = create_app(make_model())
    print(f"Serving on http://{HOST}:{PORT} (only this computer can connect). Press Ctrl+C to stop.")
    uvicorn.Server(server_config(app)).run()


if __name__ == "__main__":
    main()
