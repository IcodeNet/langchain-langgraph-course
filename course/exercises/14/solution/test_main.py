"""Tests for lesson 14. They use the scripted fake model, a folder of the test's own for traces, and Starlette's test client, which calls the
app directly in memory. They need no Ollama, no API key and no network, and no test opens a port.

Three safeguards run around every test:
- `no_network` makes binding or connecting a socket (an endpoint for network traffic) fail the test;
- `no_langsmith` switches LangChain's tracing to the LangSmith service off, whatever your environment says;
- `bounded` stops a test that takes more than `TEST_SECONDS`: on Linux and macOS an alarm interrupts it where it hangs, and anywhere a test
  that returns late is failed afterwards. A timer ends the whole run, with a traceback, if one hangs where an alarm cannot reach
  it (and on Windows, which has no alarm).
"""

import asyncio
import faulthandler
import json
import logging
import os
import re
import signal
import socket
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from course_support.fakes import ScriptedChatModel, scripted, tool_call_message
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_helpers import tracing_context
import uvicorn
from pydantic import Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.testclient import TestClient

import main as lesson_main
from main import (
    HOST,
    KEEP_ALIVE_SECONDS,
    MAX_BODY_BYTES,
    MAX_CONNECTIONS,
    MAX_MESSAGE_CHARS,
    MAX_TRACE_DEPTH,
    MAX_TRACE_ITEMS,
    MAX_TRACE_TEXT,
    MODEL_NAME,
    PORT,
    RECORD_KEYS,
    RECURSION_LIMIT,
    REDACTED,
    REQUEST_TIMEOUT_SECONDS,
    SHUTDOWN_SECONDS,
    ApiError,
    ChatRequest,
    ShopService,
    SpanNode,
    ThreadLocks,
    TraceFileError,
    TraceRecorder,
    TraceWriter,
    answer_chat,
    build_tree,
    create_app,
    external_tracing_enabled,
    is_secret_key,
    make_bot,
    make_model,
    make_tools,
    message_summary,
    parse_chat_request,
    prepare_run,
    read_body,
    read_trace,
    redact_text,
    redact_value,
    render_tree,
    server_config,
    sse_event,
    summarise_trace,
)

# The most seconds that one test may take, and the most before a timer ends the whole run (for a hang that an alarm cannot reach).
TEST_SECONDS = 20
HARD_STOP_SECONDS = 60

# Made-up secrets and personal data. None of them is real. Every test that checks a leak looks for these exact texts.
EMAIL = "sam.example@example.com"
API_KEY = "sk-" + "a1b2c3d4" * 4
PASSWORD = "hunter2"
BEARER = "Bearer " + "abcdef0123456789" * 2
PHONE = "07700 900123"

# --- Safeguards that run around every test -----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def hard_stop():
    """End the run with a traceback if one test takes more than `HARD_STOP_SECONDS`, so that nothing can hang for ever."""
    faulthandler.dump_traceback_later(HARD_STOP_SECONDS, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse=True)
def bounded():
    """Stop a test that takes more than `TEST_SECONDS`.

    Where the system has alarms (Linux and macOS), an alarm interrupts a test that hangs, in Python code or in a wait, and fails it
    with a message at that moment. Without alarms (Windows) the test is failed only after it returns, if it was late, and a test that never returns
    is ended by `hard_stop`, which ends the whole run.
    """
    started = time.monotonic()
    use_alarm = hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if use_alarm:

        def too_slow(signum, frame):
            pytest.fail(f"The test took more than {TEST_SECONDS} seconds.", pytrace=False)

        previous = signal.signal(signal.SIGALRM, too_slow)
        signal.setitimer(signal.ITIMER_REAL, TEST_SECONDS)
    try:
        yield
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    if not use_alarm:
        assert time.monotonic() - started < TEST_SECONDS, "The test took too long."


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make binding or connecting a socket fail the test. The in-memory test client needs neither."""

    def refuse(*args, **kwargs):
        raise AssertionError("A test tried to use the network.")

    for name in ("bind", "connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, refuse)


@pytest.fixture(autouse=True)
def no_langsmith():
    """Switch LangChain's tracing to the LangSmith service off for the test, even when the environment switches it on."""
    with tracing_context(enabled=False):
        yield


@pytest.fixture
def make_client():
    """Make test clients that are closed when the test ends. A client in memory opens no socket."""
    stack = ExitStack()

    def make(app: Starlette, **options: Any) -> TestClient:
        # The service refuses a body that is not declared as JSON, so a client that sends raw bytes says so, as a real client would.
        options.setdefault("headers", {"Content-Type": "application/json"})
        return stack.enter_context(TestClient(app, **options))

    yield make
    stack.close()


# --- Helpers ------------------------------------------------------------------------------------------------------------


class ListWriter:
    """A stand-in for `TraceWriter` that keeps the records in a list."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def write(self, record: dict[str, Any]) -> None:
        self.records.append(record)


def ticking_timer(step: float = 0.25):
    """A timer that moves on by `step` seconds each time it is read, so that durations are exact."""
    state = {"now": 0.0}

    def timer() -> float:
        state["now"] += step
        return state["now"]

    return timer


@contextmanager
def watching_hooks():
    """Fail the test if LangChain logs that a callback hook failed.

    LangChain does not let a handler's error break a run: it logs a warning and carries on. (A hook that raises `NotImplementedError` is
    swallowed even when the handler sets `raise_error`, because LangChain reads that error as "this handler has no such hook".)
    So a bug in a hook shows up only as a missing record, unless the test looks at the log, as this does.
    """
    __tracebackhide__ = True
    failures: list[str] = []

    class Catch(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            failures.append(record.getMessage())

    manager_log = logging.getLogger("langchain_core.callbacks.manager")
    catcher = Catch(level=logging.WARNING)
    manager_log.addHandler(catcher)
    try:
        yield
    finally:
        manager_log.removeHandler(catcher)
    if failures:
        raise AssertionError("A callback hook failed: " + "; ".join(failures[:2]))


def a_recorder(writer=None, **options) -> TraceRecorder:
    """A recorder with a fixed wall clock and a ticking timer."""
    __tracebackhide__ = True
    options.setdefault("wall_clock", lambda: 1_700_000_000.0)
    options.setdefault("timer", ticking_timer())
    return TraceRecorder(writer if writer is not None else ListWriter(), "trace-1", **options)


def ask_for(name: str, order_id: str, call_id: str = "call_1", usage: dict | None = None) -> AIMessage:
    """A scripted reply that asks for one tool, with token usage when it is given."""
    reply = tool_call_message(name, {"order_id": order_id}, call_id=call_id)
    if usage:
        reply.usage_metadata = usage  # type: ignore[assignment]
    return reply


USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


def run_bot(model: ScriptedChatModel, path: Path, question: str = "Where is order ord-1002?", thread: str = "t1") -> dict:
    """Run the bot once, with a recorder that writes to `path`. Returns the graph's result."""
    __tracebackhide__ = True
    recorder = TraceRecorder(TraceWriter(path), "trace-run")
    config: Any = {"callbacks": [recorder], "configurable": {"thread_id": thread}}
    with watching_hooks():
        return make_bot(model, InMemorySaver()).invoke({"messages": [{"role": "user", "content": question}]}, config)


def a_app(tmp_path: Path, *replies, model: ScriptedChatModel | None = None, **options) -> tuple[Starlette, ScriptedChatModel, Path]:
    """An app with a scripted model and a trace file of its own."""
    __tracebackhide__ = True
    model = model if model is not None else scripted(*replies)
    path = tmp_path / "traces.jsonl"
    return create_app(model, path, **options), model, path


def post_chat(client: TestClient, message: str = "Where is order ord-1002?", thread: str = "t1", **kwargs):
    __tracebackhide__ = True
    return client.post("/chat", json={"thread_id": thread, "message": message}, **kwargs)


def events_of(text: str) -> list[tuple[str, dict]]:
    """Read server-sent events: blocks separated by a blank line, each with an `event:` line and a `data:` line."""
    __tracebackhide__ = True
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def eventually(check, seconds: float = 3.0) -> bool:
    """Try `check()` until it is true or the time is up. LangChain may call a handler a moment after a run ends."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return bool(check())


class HangingModel(ScriptedChatModel):
    """A model that waits for `gate` before it answers, so that a test can make a question run out of time."""

    gate: Any = Field(default_factory=threading.Event)

    def _generate(self, *args, **kwargs):
        self.gate.wait(10)
        return super()._generate(*args, **kwargs)

    def _stream(self, *args, **kwargs):
        self.gate.wait(10)
        yield from super()._stream(*args, **kwargs)


class SlowStreamModel(ScriptedChatModel):
    """A model that takes a moment before it answers, whether it is asked to answer or to stream, so that two questions overlap."""

    def _generate(self, *args, **kwargs):
        time.sleep(0.1)
        return super()._generate(*args, **kwargs)

    def _stream(self, *args, **kwargs):
        time.sleep(0.1)
        yield from super()._stream(*args, **kwargs)


class ExplodingModel(ScriptedChatModel):
    """A model that fails with an error whose text holds a secret, as a connection error that shows its address can."""

    def _generate(self, *args, **kwargs):
        raise RuntimeError(f"connection failed, password={PASSWORD}, key {API_KEY}")

    def _stream(self, *args, **kwargs):
        raise RuntimeError(f"connection failed, password={PASSWORD}, key {API_KEY}")


def a_record(run_id: str, parent: str | None = None, **changes) -> dict[str, Any]:
    """A trace record with every required key."""
    record = {
        "trace_id": "trace-1",
        "run_id": run_id,
        "parent_run_id": parent,
        "kind": "chain",
        "name": run_id,
        "thread_id": None,
        "started_at": "2026-12-20T10:00:00.000000+00:00",
        "duration_ms": 1.0,
        "status": "ok",
        "input": None,
        "output": None,
        "usage": None,
        "error": None,
    }
    return record | changes


# --- Settings ------------------------------------------------------------------------------------------------------------


def test_the_settings_listen_on_this_computer_only_and_limit_requests():
    assert (HOST, PORT) == ("127.0.0.1", 8000)
    assert (MAX_BODY_BYTES, MAX_MESSAGE_CHARS, REQUEST_TIMEOUT_SECONDS) == (4096, 500, 30)
    assert (MAX_CONNECTIONS, KEEP_ALIVE_SECONDS, SHUTDOWN_SECONDS) == (20, 3, 10)
    assert (MAX_TRACE_TEXT, MAX_TRACE_ITEMS, MAX_TRACE_DEPTH, REDACTED) == (300, 20, 6, "[redacted]")
    assert MODEL_NAME == "llama3.2"
    assert "trace_id" in RECORD_KEYS


def test_make_model_is_a_local_ollama_model_with_temperature_zero():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert (model.model, model.temperature) == (MODEL_NAME, 0)


def test_the_tests_cannot_use_the_network():
    with pytest.raises(AssertionError, match="network"):
        socket.socket().bind(("127.0.0.1", 0))


# --- Redaction ---------------------------------------------------------------------------------------------------------


def test_redact_text_labels_each_kind_of_secret_leaves_ordinary_text_and_finds_every_match():
    cases = {
        f"write to {EMAIL} please": ("email address", EMAIL),
        f"call {PHONE} now": ("long number", "900123"),
        "card 4111 1111 1111 1111": ("long number", "4111"),
        f"key {API_KEY} end": ("api key", API_KEY),
        "token ghp_" + "x" * 20: ("api key", "ghp_x"),
        "aws AKIA" + "A" * 16: ("api key", "AKIAAAAA"),
        f"Authorization: {BEARER}": ("bearer token", "abcdef0123"),
        "jwt eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.c2lnbmF0dXJl": ("web token", "eyJzdWIi"),
        f"login failed, password={PASSWORD}": ("credential", PASSWORD),
        f"the api_key: {PASSWORD}": ("credential", PASSWORD),
        f"open https://sam:{PASSWORD}@example.com/x": ("url credentials", PASSWORD),
    }
    for text, (label, secret) in cases.items():
        result = redact_text(text)
        assert f"[redacted: {label}]" in result, text
        assert secret not in result, text
    text = "Order ord-1002 (kettle) was delivered 12 days ago, on 2026-12-20 at 18:30, for £2499.00."
    assert redact_text(text) == text
    assert redact_text("") == ""
    result = redact_text("a@example.com and b@example.com")
    assert result == "[redacted: email address] and [redacted: email address]"


def test_redact_text_finds_keys_that_letters_run_into_more_kinds_of_key_and_login_and_email_addresses_of_any_ending():
    """A pattern that starts with a word edge (`\\b`) finds `sk-...` in `my key sk-...` but not in `xsk-...` or `my_sk-...`."""
    cases = {
        "xsk-" + "a1b2c3d4" * 4: ("api key", "a1b2c3d4"),
        "my_sk-" + "a1b2c3d4" * 4: ("api key", "a1b2c3d4"),
        "mykey=sk-" + "a1b2c3d4" * 4: ("api key", "a1b2c3d4"),
        "xAKIA" + "A" * 16: ("api key", "AKIAAAAA"),
        "xeyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.c2lnbmF0dXJl": ("web token", "eyJzdWIi"),
        f"my_password={PASSWORD}": ("credential", PASSWORD),
        "github_pat_" + "A1b2C3d4" * 4: ("api key", "A1b2C3d4"),
        "ghs_" + "A1b2C3d4" * 4: ("api key", "A1b2C3d4"),
        "glpat-" + "A1b2C3d4" * 3: ("api key", "A1b2C3d4"),
        "AIza" + "A1b2C3d4" * 4 + "xyz": ("api key", "A1b2C3d4"),
        "Authorization: Basic dXNlcjpwYXNzd29yZA==": ("basic login", "dXNlcjpw"),
        "authorization=basic dXNlcjpwYXNzd29yZA==": ("basic login", "dXNlcjpw"),
        f'{{"password": "{PASSWORD}"}}': ("credential", PASSWORD),
        f"{{'token': '{PASSWORD}'}}": ("credential", PASSWORD),
        '{"password": "two words", "id": 1}': ("credential", "words"),
        f"my password is {PASSWORD}": ("credential", PASSWORD),
        f"The Token IS {PASSWORD}": ("credential", PASSWORD),
        "authorization: bearer " + "abcdef0123456789" * 2: ("bearer token", "abcdef0123"),
        "BEARER " + "abcdef0123456789" * 2: ("bearer token", "abcdef0123"),
    }
    for text, (label, secret) in cases.items():
        result = redact_text(text)
        assert f"[redacted: {label}]" in result, text
        assert secret not in result, text
    for text in ("Basic plans start at nine pounds.", "The tokens used: 15, and passwords are hashed.", "The password isolated nothing."):
        assert redact_text(text) == text
    for address in ("sam@example.co.uk", "a.b+c@mail.example.org", "x_y@sub.domain.example.io", "SAM@EXAMPLE.COM", "a@b.c"):
        assert redact_text(f"write to {address} please") == "write to [redacted: email address] please", address


def test_redact_text_has_the_holes_and_the_false_positives_that_the_lesson_names():
    """These are written down so that the lesson's list is true. When a pattern is improved, move the text from here to the tests above."""
    holes = [
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",  # a 40-character AWS secret has no known start
        "sk-short12345",  # a key with fewer than 16 characters after `sk-`
        "GB29NWBK60161331926819",  # an IBAN: digits with letters before them
        "(0770) 090-0123",  # a phone number split by brackets
        "07700.900.123",  # a phone number split by full stops
        "sam @ example.com",  # an address with spaces in it
        "AccountKey=abc123def456",  # the word is `AccountKey`, not `key`
        "-----BEGIN PRIVATE KEY-----",
        "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "passphrase=abc123",
        "sam@localhost",  # no dot after the @
        "NI number QQ123456C",
        "Order for Sam Jones, 12 High Street, Leeds",  # a name and an address
    ]
    for text in holes:
        assert redact_text(text) == text, text
    assert redact_text("card 4111  1111 1111 1111") == "card 4111  [redacted: long number]"  # two spaces: the first group stays
    assert redact_text("jörg@example.com") == "jö[redacted: email address]"  # a letter beyond a-z ends the match early
    assert redact_value(4111111111111111.0) == 4111111111111111.0  # only whole numbers are checked
    assert redact_text("disk-usage-report-weekly-summary") == "di[redacted: api key]"  # a harmless word that ends in `sk`
    assert redact_text("the password is incorrect") == "the [redacted: credential]"
    assert redact_text("Order 1234567890 has shipped") == "Order [redacted: long number] has shipped"  # a ten-digit order number


def test_is_secret_key_splits_a_key_into_words():
    for key in ["api_key", "apiKey", "x-api-key", "accessToken", "Authorization", "PASSWORD", "client_secret", "key", "Set-Cookie"]:
        assert is_secret_key(key), key
    for key in ["input_tokens", "total_tokens", "order_id", "thread_id", "monkey", "keyboard", "name", ""]:
        assert not is_secret_key(key), key


def test_redact_value_walks_values_keeps_plain_ones_and_hides_secret_keys():
    assert redact_value(None) is None
    assert redact_value(True) is True
    assert redact_value(15) == 15
    assert redact_value(2.5) == 2.5
    assert redact_value("hello") == "hello"
    assert redact_value(f"mail {EMAIL}") == "mail [redacted: email address]"
    class Explodes:
        def __str__(self) -> str:
            raise AssertionError("The value of a secret key must not be read.")

    result = redact_value({"order_id": "ord-1001", "api_key": Explodes(), "Authorization": BEARER, "input_tokens": 10})
    assert result == {"order_id": "ord-1001", "api_key": REDACTED, "Authorization": REDACTED, "input_tokens": 10}
    value = {"calls": [{"args": {"note": f"mail {EMAIL}"}}, ("a", f"pw {PASSWORD}"[:0] + f"password={PASSWORD}")]}
    text = json.dumps(redact_value(value))
    assert EMAIL not in text
    assert PASSWORD not in text
    assert "[redacted: email address]" in text
    assert redact_value(("a", 1)) == ["a", 1]
    result = redact_value({EMAIL: "x"})
    assert list(result) == ["[redacted: email address]"]
    # A whole number of ten or more digits looks like a phone or card number; nine digits are not flagged, as in `redact_text`.
    assert redact_value(4111111111111111) == "[redacted: long number]"
    assert redact_value({"card": 4111111111111111, "n": [7700900123]}) == {"card": "[redacted: long number]", "n": ["[redacted: long number]"]}
    for number in (0, 15, 123456789, -5):
        assert redact_value(number) == number
        assert type(redact_value(number)) is int


def test_redact_value_redacts_before_it_cuts_and_keeps_to_its_size_limits():
    text = "x" * (MAX_TRACE_TEXT - 10) + " " + API_KEY
    result = redact_value(text)
    assert "sk-" not in result
    assert "a1b2c3d4" not in result
    assert len(result) <= MAX_TRACE_TEXT + 1
    assert redact_value("y" * MAX_TRACE_TEXT) == "y" * MAX_TRACE_TEXT
    cut = redact_value("y" * (MAX_TRACE_TEXT + 1))
    assert cut == "y" * MAX_TRACE_TEXT + "…"
    assert redact_value(list(range(MAX_TRACE_ITEMS + 5))) == list(range(MAX_TRACE_ITEMS))
    big = {f"k{n}": n for n in range(MAX_TRACE_ITEMS + 5)}
    assert list(redact_value(big)) == [f"k{n}" for n in range(MAX_TRACE_ITEMS)]


def test_redact_value_stops_at_the_depth_limit_and_turns_other_objects_into_safe_text():
    deep: Any = {"secret_text": f"password={PASSWORD}"}
    for _ in range(MAX_TRACE_DEPTH + 2):
        deep = {"inner": deep}
    text = json.dumps(redact_value(deep))
    assert "[too deep]" in text
    assert PASSWORD not in text
    loop: dict[str, Any] = {}
    loop["me"] = loop
    assert "[too deep]" in json.dumps(redact_value(loop))
    class Thing:
        def __str__(self) -> str:
            return f"thing for {EMAIL}"

    result = redact_value({"id": uuid.UUID("a1b2c3d4-e5f6-4a8b-9c0d-e1f2a3b4c5d6"), "thing": Thing(), "raw": b"bytes", "set": {1}})
    json.dumps(result)
    assert result["thing"] == "thing for [redacted: email address]"
    assert result["id"] == "a1b2c3d4-e5f6-4a8b-9c0d-e1f2a3b4c5d6"


def test_id_keys_keep_a_uuid_and_nothing_else():
    """A UUID that starts with two groups of digits looks like a long number to the pattern, so the id keys keep a value in the shape of a UUID."""
    digits_first = "94857231-9126-4bc7-8a3e-0123456789ab"
    assert redact_text(digits_first).startswith("[redacted: long number]")  # the pattern alone would cut it up
    record = {"trace_id": digits_first, "run_id": digits_first.upper(), "parent_run_id": digits_first, "name": digits_first}
    result = redact_value(record)
    assert result["trace_id"] == digits_first
    assert result["run_id"] == digits_first.upper()
    assert result["parent_run_id"] == digits_first
    assert result["name"].startswith("[redacted: long number]")  # only the id keys keep it
    for odd in (EMAIL, "94857231-9126", digits_first + " " + API_KEY, "94857231-9126-4bc7-8a3e-0123456789abc", 1234567890123):
        assert redact_value({"run_id": odd})["run_id"] != odd, odd
    assert redact_value({"run_id": None, "trace_id": "trace-1"}) == {"run_id": None, "trace_id": "trace-1"}


def test_run_ids_survive_the_file(tmp_path):
    """About 1 random UUID in 85 starts with two groups of digits. Every one of them, and every other one, comes back from the file whole."""
    import random

    rng = random.Random(14)
    ids = [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(2000)]
    ids += [f"{rng.randrange(10**8):08d}-{rng.randrange(10**4):04d}-4{rng.randrange(10**3):03d}-8{rng.randrange(10**3):03d}-{rng.randrange(10**12):012d}" for _ in range(200)]
    writer = TraceWriter(tmp_path / "ids.jsonl")
    for number, run_id in enumerate(ids):
        writer.write(a_record(run_id, parent=ids[number - 1]) | {"trace_id": run_id})
    records = read_trace(tmp_path / "ids.jsonl")
    assert [record["run_id"] for record in records] == ids
    assert [record["parent_run_id"] for record in records] == [ids[number - 1] for number in range(len(ids))]
    assert [record["trace_id"] for record in records] == ids


def test_reply_trace_id_is_in_the_file(tmp_path, make_client, monkeypatch):
    digits_first = uuid.UUID("94857231-9126-4bc7-8a3e-0123456789ab")
    monkeypatch.setattr(lesson_main, "uuid", type("FixedUuid", (), {"uuid4": staticmethod(lambda: digits_first), "UUID": uuid.UUID, "uuid5": uuid.uuid5, "NAMESPACE_DNS": uuid.NAMESPACE_DNS}))
    app, _, path = a_app(tmp_path, "It is on its way.")
    body = post_chat(make_client(app)).json()
    assert body["trace_id"] == str(digits_first)
    records = read_trace(path)
    assert {record["trace_id"] for record in records} == {str(digits_first)}
    assert next(record for record in records if record["parent_run_id"] is None)["run_id"] == str(digits_first)
    assert str(digits_first) in path.read_text()


# --- The recorder, one hook at a time ----------------------------------------------------------------------------------


def test_a_span_is_written_when_it_ends_with_every_key_in_order_and_an_exact_duration():
    writer = ListWriter()
    recorder = a_recorder(writer)
    run, parent = uuid.uuid4(), uuid.uuid4()
    recorder.start_span(run, parent, "tool", "order_status", input={"order_id": "ord-1"}, metadata={"thread_id": "t9", "other": 1})
    assert writer.records == []
    assert str(run) in recorder.open_spans
    record = recorder.end_span(run, output="done")
    assert writer.records == [record]
    assert list(record) == [
        "trace_id", "run_id", "parent_run_id", "kind", "name", "thread_id",
        "started_at", "duration_ms", "status", "input", "output", "usage", "error",
    ]  # fmt: skip
    assert record["trace_id"] == "trace-1"
    assert (record["run_id"], record["parent_run_id"]) == (str(run), str(parent))
    assert (record["kind"], record["name"], record["thread_id"]) == ("tool", "order_status", "t9")
    assert record["started_at"] == "2023-11-14T22:13:20.000000+00:00"
    assert record["duration_ms"] == 250.0
    assert (record["status"], record["input"], record["output"], record["usage"], record["error"]) == (
        "ok", {"order_id": "ord-1"}, "done", None, None,
    )  # fmt: skip
    assert recorder.open_spans == {}


def test_a_root_span_has_no_parent_an_unknown_span_writes_nothing_and_an_error_sets_the_status():
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.start_span(run, None, "chain", "LangGraph")
    record = recorder.end_span(run)
    assert record["parent_run_id"] is None
    assert record["thread_id"] is None
    recorder.start_span(run, None, "chain", "LangGraph", metadata=None)
    assert recorder.end_span(run)["thread_id"] is None
    writer = ListWriter()
    assert a_recorder(writer).end_span(uuid.uuid4()) is None
    assert writer.records == []
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.start_span(run, None, "tool", "t")
    record = recorder.end_span(run, error={"type": "ValueError", "message": "bad"})
    assert (record["status"], record["error"]) == ("error", {"type": "ValueError", "message": "bad"})


def test_failed_spans_and_the_chain_hooks_record_names_errors_and_no_content():
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.start_span(run, None, "chain", "node")
    try:
        raise KeyError("missing")
    except KeyError as error:
        recorder.fail_span(run, error)
    record = recorder.writer.records[0]
    assert record["status"] == "error"
    assert record["error"] == {"type": "KeyError", "message": "'missing'"}
    assert "Traceback" not in json.dumps(record)
    recorder = a_recorder()
    for hook in (recorder.on_chain_error, recorder.on_llm_error, recorder.on_tool_error):
        run = uuid.uuid4()
        recorder.start_span(run, None, "chain", "x")
        hook(ValueError("boom"), run_id=run)
    assert [r["error"]["type"] for r in recorder.writer.records] == ["ValueError"] * 3
    recorder = a_recorder()
    run, child = uuid.uuid4(), uuid.uuid4()
    recorder.on_chain_start({}, {"messages": []}, run_id=run, name="LangGraph", metadata={"thread_id": "t1"})
    recorder.on_chain_start(None, {}, run_id=child, parent_run_id=run, name="model")
    recorder.on_chain_end({}, run_id=child)
    recorder.on_chain_end({}, run_id=run)
    names = [(r["name"], r["parent_run_id"]) for r in recorder.writer.records]
    assert names == [("model", str(run)), ("LangGraph", None)]
    assert recorder.writer.records[1]["thread_id"] == "t1"
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_chain_start({}, {"messages": [HumanMessage(f"mail {EMAIL}")]}, run_id=run, name="model")
    recorder.on_chain_end({"messages": ["x"]}, run_id=run)
    record = recorder.writer.records[0]
    assert (record["input"], record["output"]) == (None, None)


def test_a_model_call_records_the_last_message_the_model_was_sent_and_not_the_history_and_has_a_default_name():
    recorder = a_recorder()
    run = uuid.uuid4()
    prompt = [HumanMessage("first"), AIMessage("answer"), HumanMessage("second")]
    recorder.on_chat_model_start({}, [prompt], run_id=run, invocation_params={"_type": "chat-ollama"})
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage("reply"))]]), run_id=run)
    record = recorder.writer.records[0]
    assert (record["kind"], record["name"]) == ("model", "chat-ollama")
    assert record["input"] == {"message_count": 3, "last_message": {"role": "human", "text": "second"}}
    assert record["output"] == {"role": "ai", "text": "reply"}
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_chat_model_start({}, [[]], run_id=run)
    recorder.on_llm_end(LLMResult(generations=[]), run_id=run)
    record = recorder.writer.records[0]
    assert record["name"] == "chat model"
    assert record["input"] == {"message_count": 0, "last_message": None}
    assert (record["output"], record["usage"], record["status"]) == (None, None, "ok")


def test_a_model_reply_records_token_usage_when_reported_and_the_tools_it_asks_for():
    recorder = a_recorder()
    reported, silent = uuid.uuid4(), uuid.uuid4()
    for run in (reported, silent):
        recorder.on_chat_model_start({}, [[HumanMessage("q")]], run_id=run)
    with_usage = AIMessage("a", usage_metadata=USAGE)  # type: ignore[arg-type]
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=with_usage)]]), run_id=reported)
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage("a"))]]), run_id=silent)
    first, second = recorder.writer.records
    assert first["usage"] == USAGE
    assert second["usage"] is None
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_chat_model_start({}, [[HumanMessage("q")]], run_id=run)
    reply = tool_call_message("order_status", {"order_id": "ord-1002"})
    recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=run)
    assert recorder.writer.records[0]["output"]["tool_calls"] == [{"name": "order_status", "args": {"order_id": "ord-1002"}}]


def test_message_summary_names_the_role_the_text_and_any_tool_calls():
    assert message_summary(HumanMessage("hi")) == {"role": "human", "text": "hi"}
    summary = message_summary(tool_call_message("return_check", {"order_id": "ord-1001"}))
    assert summary["tool_calls"] == [{"name": "return_check", "args": {"order_id": "ord-1001"}}]


def test_a_tool_call_records_its_name_arguments_and_result_and_keeps_a_plain_output_as_text():
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_tool_start({"name": "order_status"}, "{'order_id': 'ord-1002'}", run_id=run, inputs={"order_id": "ord-1002"})
    recorder.on_tool_end(ToolMessage("on its way", tool_call_id="c1"), run_id=run)
    record = recorder.writer.records[0]
    assert (record["kind"], record["name"], record["status"]) == ("tool", "order_status", "ok")
    assert (record["input"], record["output"]) == ({"order_id": "ord-1002"}, "on its way")
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_tool_start({"name": "t"}, "raw input", run_id=run)
    recorder.on_tool_end(42, run_id=run)
    record = recorder.writer.records[0]
    assert (record["input"], record["output"]) == ({"input": "raw input"}, "42")


def test_a_tool_error_that_the_tool_node_handled_arrives_as_a_tool_end_and_is_recorded_as_an_error():
    recorder = a_recorder()
    run = uuid.uuid4()
    recorder.on_tool_start({"name": "order_status"}, "x", run_id=run, inputs={"order_id": "ord-9"})
    recorder.on_tool_end(ToolMessage("Unknown order 'ord-9'.", tool_call_id="c1", status="error"), run_id=run)
    record = recorder.writer.records[0]
    assert record["status"] == "error"
    assert record["error"] == {"type": "ToolError", "message": "Unknown order 'ord-9'."}
    assert record["output"] is None


# --- The writer and the file ---------------------------------------------------------------------------------------------


def test_the_writer_appends_one_json_object_per_line_and_keeps_text_that_is_not_ascii(tmp_path):
    writer = TraceWriter(tmp_path / "t.jsonl")
    writer.write(a_record("a"))
    writer.write(a_record("b", output="two\nlines"))
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").split("\n")
    assert lines[-1] == ""
    assert [json.loads(line)["run_id"] for line in lines[:-1]] == ["a", "b"]
    assert json.loads(lines[1])["output"] == "two\nlines"
    writer = TraceWriter(tmp_path / "t.jsonl")
    writer.write(a_record("a", output="café, £8.50"))
    assert "café, £8.50" in (tmp_path / "t.jsonl").read_text(encoding="utf-8")


def test_the_writer_redacts_every_part_of_a_record_and_does_not_change_the_record_it_was_given(tmp_path):
    secrets = [EMAIL, API_KEY, PASSWORD, "abcdef0123456789", "900123"]
    record = a_record(
        "a",
        name=f"tool {EMAIL}",
        thread_id="t1",
        input={"note": f"mail {EMAIL}", "authorization": BEARER, "phone": PHONE},
        output=f"the key is {API_KEY}",
        error={"type": "Error", "message": f"login failed, password={PASSWORD}"},
    )
    TraceWriter(tmp_path / "t.jsonl").write(record)
    text = (tmp_path / "t.jsonl").read_text(encoding="utf-8")
    for secret in secrets:
        assert secret not in text, secret
    stored = json.loads(text)
    assert stored["input"]["authorization"] == REDACTED
    assert stored["duration_ms"] == 1.0
    record = a_record("a", output=f"mail {EMAIL}")
    TraceWriter(tmp_path / "t.jsonl").write(record)
    assert record["output"] == f"mail {EMAIL}"


def test_the_writer_leaves_no_file_open_and_survives_threads_writing_at_once(tmp_path, monkeypatch):
    opened = []
    real_open = Path.open

    def recording_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", recording_open)
    writer = TraceWriter(tmp_path / "t.jsonl")
    writer.write(a_record("a"))
    writer.write(a_record("b"))
    assert len(opened) == 2
    assert all(handle.closed for handle in opened)
    writer = TraceWriter(tmp_path / "threads.jsonl")

    errors: list[BaseException] = []

    def work(worker: int) -> None:
        try:
            for number in range(25):
                writer.write(a_record(f"{worker}-{number}", output="x" * 200))
        except BaseException as error:  # a thread cannot raise into the test, so it keeps the error for the test to check
            errors.append(error)

    threads = [threading.Thread(target=work, args=(worker,)) for worker in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == []
    assert len(read_trace(tmp_path / "threads.jsonl")) == 200


def test_the_writer_lets_only_one_thread_write_at_a_time(tmp_path, monkeypatch):
    inside = {"now": 0, "most": 0}
    real_open = Path.open

    class Watched:
        """A file handle whose write is slow, so that two threads inside it at once would be seen."""

        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *details):
            return self.handle.__exit__(*details)

        def __iter__(self):
            return iter(self.handle)

        def write(self, text):
            inside["now"] += 1
            inside["most"] = max(inside["most"], inside["now"])
            time.sleep(0.005)
            self.handle.write(text)
            inside["now"] -= 1

    monkeypatch.setattr(Path, "open", lambda self, *args, **kwargs: Watched(real_open(self, *args, **kwargs)))
    writer = TraceWriter(tmp_path / "t.jsonl")
    errors: list[BaseException] = []

    def work(number: int) -> None:
        try:
            writer.write(a_record(f"r{number}"))
        except BaseException as error:  # a thread cannot raise into the test, so it keeps the error for the test to check
            errors.append(error)

    threads = [threading.Thread(target=work, args=(number,)) for number in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert errors == []
    assert inside["most"] == 1
    assert len(read_trace(tmp_path / "t.jsonl")) == 6


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no owner-only file mode")
def test_the_trace_file_is_made_readable_and_writable_by_its_owner_only(tmp_path):
    previous = os.umask(0)  # with no mask, the file's mode is the one that the writer asked for and not a lucky default
    try:
        writer = TraceWriter(tmp_path / "t.jsonl")
        writer.write(a_record("a"))
        writer.write(a_record("b"))
    finally:
        os.umask(previous)
    assert (tmp_path / "t.jsonl").stat().st_mode & 0o777 == 0o600
    assert len(read_trace(tmp_path / "t.jsonl")) == 2


def test_a_file_that_cannot_be_written_logs_a_warning_without_the_secret_and_does_not_raise(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    writer = TraceWriter(tmp_path / "missing-folder" / "t.jsonl")
    writer.write(a_record("a"))
    assert "Could not write a trace record" in caplog.text
    writer = TraceWriter(tmp_path / "t.jsonl")
    writer.path = _FailingPath()
    writer.write(a_record("a"))
    assert PASSWORD not in caplog.text
    assert "[redacted: credential]" in caplog.text


class _FailingPath:
    def touch(self, *args, **kwargs):
        raise OSError(f"disk full, password={PASSWORD}")

    def open(self, *args, **kwargs):
        raise OSError(f"disk full, password={PASSWORD}")


# --- Reading a trace file back -------------------------------------------------------------------------------------------


def test_read_trace_returns_records_in_file_order_skips_blank_lines_and_reads_a_missing_file_as_empty(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(a_record("a")) + "\n\n   \n" + json.dumps(a_record("b")) + "\n", encoding="utf-8")
    assert [record["run_id"] for record in read_trace(path)] == ["a", "b"]
    assert read_trace(str(path)) == read_trace(path)
    assert read_trace(tmp_path / "nothing.jsonl") == []


def test_read_trace_names_the_line_of_a_bad_record_and_never_prints_it(tmp_path):
    good = json.dumps(a_record("a"))
    missing_key = json.dumps({k: v for k, v in a_record("b").items() if k != "status"})
    bad_lines = ["{not json " + API_KEY, json.dumps([1, 2]), missing_key, "42"]
    for bad in bad_lines:
        path = tmp_path / "t.jsonl"
        path.write_text(good + "\n\n" + bad + "\n", encoding="utf-8")
        with pytest.raises(TraceFileError) as caught:
            read_trace(path)
        assert str(caught.value) == "Line 3 of t.jsonl is not a trace record."


def test_read_trace_closes_the_file(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(a_record("a")) + "\n", encoding="utf-8")
    opened = []
    real_open = Path.open

    def recording_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", recording_open)
    read_trace(path)
    assert opened
    assert all(handle.closed for handle in opened)


def test_build_tree_nests_steps_orders_them_and_makes_a_step_with_a_missing_parent_a_root():
    records = [
        a_record("child-2", "root", started_at="2026-12-20T10:00:00.000003+00:00"),
        a_record("grandchild", "child-1", started_at="2026-12-20T10:00:00.000002+00:00"),
        a_record("child-1", "root", started_at="2026-12-20T10:00:00.000001+00:00"),
        a_record("root", None, started_at="2026-12-20T10:00:00.000000+00:00"),
    ]
    roots = build_tree(records)
    assert [node.record["run_id"] for node in roots] == ["root"]
    assert [node.record["run_id"] for node in roots[0].children] == ["child-1", "child-2"]
    assert [node.record["run_id"] for node in roots[0].children[0].children] == ["grandchild"]
    assert roots[0].children[1].children == []
    assert isinstance(roots[0], SpanNode)
    records = [
        a_record("late", None, started_at="2026-12-20T11:00:00.000000+00:00"),
        a_record("orphan", "gone", started_at="2026-12-20T10:00:00.000000+00:00"),
    ]
    assert [node.record["run_id"] for node in build_tree(records)] == ["orphan", "late"]
    assert build_tree([]) == []
    records = [a_record("first", "root"), a_record("second", "root"), a_record("root")]
    assert [node.record["run_id"] for node in build_tree(records)[0].children] == ["first", "second"]


def test_build_tree_refuses_two_records_with_the_same_run_id():
    with pytest.raises(TraceFileError, match="Run id dup appears twice."):
        build_tree([a_record("dup"), a_record("dup")])


def test_render_tree_draws_one_line_per_step_indented_by_depth_with_tokens_and_errors():
    records = [
        a_record("root", None, kind="chain", name="LangGraph", duration_ms=12.34, started_at="2026-12-20T10:00:00.000000+00:00"),
        a_record("m", "root", kind="model", name="fake", duration_ms=3.0, usage=USAGE, started_at="2026-12-20T10:00:00.000001+00:00"),
        a_record(
            "t", "m", kind="tool", name="order_status", duration_ms=0.04, status="error",
            error={"type": "ToolError", "message": "Unknown order"}, started_at="2026-12-20T10:00:00.000002+00:00",
        ),  # fmt: skip
    ]
    assert render_tree(build_tree(records)) == (
        "chain LangGraph 12.3 ms ok\n"
        "  model fake 3.0 ms ok tokens=15\n"
        "    tool order_status 0.0 ms error error=ToolError: Unknown order"
    )
    assert render_tree([]) == ""


def test_summarise_trace_counts_steps_errors_tools_and_tokens_and_says_which_models_reported_none():
    records = [
        a_record("a", kind="chain"),
        a_record("b", kind="model", usage=USAGE),
        a_record("c", kind="model"),
        a_record("d", kind="tool", name="order_status"),
        a_record("e", kind="tool", name="order_status", status="error"),
        a_record("f", kind="tool", name="return_check"),
    ]
    summary = summarise_trace(records)
    assert (summary.spans, summary.errors, summary.model_calls, summary.model_calls_without_usage) == (6, 1, 2, 1)
    assert summary.tool_calls == {"order_status": 2, "return_check": 1}
    assert summary.total_tokens == 15


# --- The recorder inside a real run of the bot ----------------------------------------------------------------------------


def test_a_run_of_the_bot_makes_one_tree_with_the_tool_call_inside_a_node(tmp_path):
    path = tmp_path / "t.jsonl"
    model = scripted(ask_for("order_status", "ord-1002", usage=USAGE), "Your kettle is on its way.")
    run_bot(model, path)
    records = read_trace(path)
    roots = build_tree(records)
    assert len(roots) == 1
    assert roots[0].record["name"] == "LangGraph"
    assert {record["trace_id"] for record in records} == {"trace-run"}
    assert {record["thread_id"] for record in records} == {"t1"}
    by_id = {record["run_id"]: record for record in records}
    for record in records:
        if record["parent_run_id"] is not None:
            assert record["parent_run_id"] in by_id
    tool = next(record for record in records if record["kind"] == "tool")
    assert tool["name"] == "order_status"
    assert tool["input"] == {"order_id": "ord-1002"}
    assert tool["output"] == "Order ord-1002 (kettle) has shipped and is on its way."
    assert by_id[tool["parent_run_id"]]["name"] == "tools"
    models = [record for record in records if record["kind"] == "model"]
    assert [m["usage"] for m in models] == [USAGE, None]
    assert [by_id[m["parent_run_id"]]["name"] for m in models] == ["model", "model"]


def test_the_summary_and_the_rendered_tree_of_a_run_match_what_happened(tmp_path):
    path = tmp_path / "t.jsonl"
    run_bot(scripted(ask_for("order_status", "ord-1002"), "On its way."), path)
    lines = [line for line in render_tree(build_tree(read_trace(path))).split("\n")]
    shape = [(len(line) - len(line.lstrip()), line.split()[0], line.split()[1]) for line in lines]
    assert shape == [
        (0, "chain", "LangGraph"),
        (2, "chain", "model"),
        (4, "model", "scripted-chat-model"),
        (2, "chain", "tools"),
        (4, "tool", "order_status"),
        (2, "chain", "model"),
        (4, "model", "scripted-chat-model"),
    ]
    path = tmp_path / "second.jsonl"
    run_bot(scripted(ask_for("order_status", "ord-1002", usage=USAGE), "On its way."), path)
    summary = summarise_trace(read_trace(path))
    assert summary.tool_calls == {"order_status": 1}
    assert (summary.model_calls, summary.model_calls_without_usage, summary.total_tokens, summary.errors) == (2, 1, 15, 0)


def test_a_tool_error_that_the_bot_handles_still_shows_as_an_error_in_the_trace(tmp_path):
    path = tmp_path / "t.jsonl"
    result = run_bot(scripted(ask_for("order_status", "ord-9999"), "I could not find that order."), path)
    assert result["messages"][-1].text == "I could not find that order."
    tool = next(record for record in read_trace(path) if record["kind"] == "tool")
    assert tool["status"] == "error"
    assert tool["error"]["type"] == "ToolError"
    assert "Unknown order 'ord-9999'" in tool["error"]["message"]
    assert summarise_trace(read_trace(path)).errors == 1


def test_a_tool_that_raises_an_unplanned_error_is_recorded_with_its_type_and_the_secret_is_removed(tmp_path):
    def crash(order_id: str) -> str:
        """Always fails."""
        raise RuntimeError(f"database login failed, password={PASSWORD}")

    path = tmp_path / "t.jsonl"
    bot = create_agent(scripted(ask_for("crash", "ord-1001")), [StructuredTool.from_function(crash)])
    with watching_hooks(), pytest.raises(RuntimeError):
        bot.invoke({"messages": [("user", "q")]}, {"callbacks": [TraceRecorder(TraceWriter(path), "t")]})  # type: ignore[arg-type]
    records = read_trace(path)
    errors = {record["kind"]: record for record in records if record["status"] == "error"}
    assert errors["tool"]["error"]["type"] == "RuntimeError"
    assert "[redacted: credential]" in errors["tool"]["error"]["message"]
    assert PASSWORD not in path.read_text(encoding="utf-8")
    root = next(record for record in records if record["parent_run_id"] is None)
    assert root["status"] == "error"


def test_the_recorder_works_when_the_graph_is_run_with_ainvoke(tmp_path):
    path = tmp_path / "t.jsonl"
    model = scripted(ask_for("return_check", "ord-1001"), "Yes, you can return it.")
    bot = make_bot(model, InMemorySaver())
    config: Any = {"callbacks": [TraceRecorder(TraceWriter(path), "t")], "configurable": {"thread_id": "a"}}
    with watching_hooks():
        asyncio.run(asyncio.wait_for(bot.ainvoke({"messages": [("user", "Can I return ord-1001?")]}, config), 10))
    records = read_trace(path)
    assert [r["name"] for r in records if r["kind"] == "tool"] == ["return_check"]
    assert len(build_tree(records)) == 1


def test_a_trace_never_holds_a_secret_that_the_customer_typed(tmp_path):
    path = tmp_path / "t.jsonl"
    question = f"My key is {API_KEY}, my email is {EMAIL}, call {PHONE}. Where is ord-1002?"
    run_bot(scripted(ask_for("order_status", "ord-1002"), "On its way."), path, question)
    text = path.read_text(encoding="utf-8")
    for secret in (API_KEY, EMAIL, "900123"):
        assert secret not in text, secret
    assert "[redacted: email address]" in text
    assert "ord-1002" in text


def test_a_trace_that_cannot_be_written_does_not_stop_the_bot_from_answering(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    model = scripted("Hello!")
    recorder = TraceRecorder(TraceWriter(tmp_path / "missing" / "t.jsonl"), "t")
    with watching_hooks():
        result = make_bot(model).invoke({"messages": [("user", "hi")]}, {"callbacks": [recorder]})  # type: ignore[arg-type]
    assert result["messages"][-1].text == "Hello!"
    assert "Could not write a trace record" in caplog.text


# --- Parsing a request ---------------------------------------------------------------------------------------------------


def test_parse_chat_request_accepts_a_valid_request_and_strips_the_message():
    assert parse_chat_request({"thread_id": "cust-1_A", "message": "  Where is it?\n"}) == ChatRequest("cust-1_A", "Where is it?")
    assert parse_chat_request({"thread_id": "a" * 64, "message": "x" * MAX_MESSAGE_CHARS}).message == "x" * MAX_MESSAGE_CHARS


def test_parse_chat_request_refuses_data_that_is_not_an_object_or_has_extra_fields():
    for data in [None, [], "text", 5]:
        with pytest.raises(ApiError) as caught:
            parse_chat_request(data)
        assert (caught.value.status, caught.value.code) == (400, "bad_request")
        assert caught.value.message == "The body must be a JSON object with thread_id and message."
    with pytest.raises(ApiError, match="Unknown fields: admin, zebra."):
        parse_chat_request({"thread_id": "t", "message": "m", "zebra": 1, "admin": True})


def test_parse_chat_request_refuses_a_thread_id_that_is_not_a_short_plain_name():
    for thread_id in [None, 5, "", " ", "a b", "../etc", "a/b", "a" * 65, "é", "t\n", "a.b"]:
        with pytest.raises(ApiError, match="thread_id must be 1 to 64 letters, digits, hyphens or underscores."):
            parse_chat_request({"thread_id": thread_id, "message": "hi"})
    with pytest.raises(ApiError, match="thread_id must be"):
        parse_chat_request({"message": "hi"})


def test_parse_chat_request_refuses_a_message_that_is_blank_missing_not_text_or_too_long():
    for message in [None, 5, "", "   \n", ["hi"]]:
        with pytest.raises(ApiError, match="message must be text that is not blank."):
            parse_chat_request({"thread_id": "t", "message": message})
    with pytest.raises(ApiError, match="message must be text that is not blank."):
        parse_chat_request({"thread_id": "t"})
    secret_message = API_KEY + "x" * MAX_MESSAGE_CHARS
    with pytest.raises(ApiError) as caught:
        parse_chat_request({"thread_id": "t", "message": secret_message})
    assert caught.value.message == "message must be at most 500 characters."
    assert API_KEY not in caught.value.message
    # Spaces around the message do not count towards the limit.
    assert parse_chat_request({"thread_id": "t", "message": " " * 50 + "x" * MAX_MESSAGE_CHARS + " " * 50}).message


# --- Reading the body with a limit ---------------------------------------------------------------------------------------


def a_request(body: bytes | list[bytes], headers: dict[str, str] | None = None) -> Request:
    """A Starlette request whose body arrives in the given pieces."""
    __tracebackhide__ = True
    pieces = [body] if isinstance(body, bytes) else list(body)
    queue = [{"type": "http.request", "body": piece, "more_body": True} for piece in pieces]
    queue.append({"type": "http.request", "body": b"", "more_body": False})
    sent: list[dict] = []

    async def receive():
        message = queue.pop(0)
        sent.append(message)
        return message

    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": raw}, receive)
    request.sent = sent  # type: ignore[attr-defined]
    return request


def test_read_body_returns_the_body_up_to_the_limit_and_the_default_limit_is_max_body_bytes():
    request = a_request([b"ab", b"cd", b"e"])
    assert asyncio.run(read_body(request, 5)) == b"abcde"
    assert asyncio.run(read_body(a_request(b""), 5)) == b""
    assert asyncio.run(read_body(a_request(b"x" * MAX_BODY_BYTES))) == b"x" * MAX_BODY_BYTES
    with pytest.raises(ApiError):
        asyncio.run(read_body(a_request(b"x" * (MAX_BODY_BYTES + 1))))


def test_read_body_refuses_a_declared_size_over_the_limit_and_a_size_that_is_not_a_number():
    request = a_request(b"x" * 10, {"Content-Length": "10"})
    with pytest.raises(ApiError) as caught:
        asyncio.run(read_body(request, 9))
    assert (caught.value.status, caught.value.code) == (413, "payload_too_large")
    assert request.sent == []  # type: ignore[attr-defined]
    assert asyncio.run(read_body(a_request(b"x" * 9, {"Content-Length": "9"}), 9)) == b"x" * 9
    with pytest.raises(ApiError) as caught:
        asyncio.run(read_body(a_request(b"x", {"Content-Length": "lots"}), 10))
    assert (caught.value.status, caught.value.message) == (400, "Content-Length is not a number.")


def test_read_body_counts_a_body_that_declares_no_size_and_stops_reading_when_it_passes_the_limit():
    request = a_request([b"x" * 4, b"y" * 4, b"z" * 4, b"w" * 4])
    with pytest.raises(ApiError) as caught:
        asyncio.run(read_body(request, 10))
    assert caught.value.status == 413
    assert len(request.sent) == 3  # type: ignore[attr-defined]


# --- Locks ------------------------------------------------------------------------------------------------------------------


def test_the_same_thread_waits_its_turn_and_different_threads_do_not_wait_for_each_other():
    async def go():
        locks = ThreadLocks()
        order: list[str] = []

        async def job(thread: str, name: str, pause: float):
            async with locks.hold(thread):
                order.append(f"{name} in")
                await asyncio.sleep(pause)
                order.append(f"{name} out")

        await asyncio.gather(job("a", "a1", 0.05), job("a", "a2", 0), job("b", "b1", 0))
        return order, len(locks)

    order, left = asyncio.run(asyncio.wait_for(go(), 10))
    assert order.index("a1 out") < order.index("a2 in")
    assert order.index("b1 in") < order.index("a1 out")
    assert left == 0  # a lock that nobody holds or waits for is dropped


def test_a_lock_is_released_when_the_task_that_held_it_is_cancelled():
    async def go():
        locks = ThreadLocks()

        async def hold_for_ever():
            async with locks.hold("a"):
                await asyncio.sleep(60)

        task = asyncio.create_task(hold_for_ever())
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        async with asyncio.timeout(1):
            async with locks.hold("a"):
                return True

    assert asyncio.run(asyncio.wait_for(go(), 10))


# --- The service: the app ---------------------------------------------------------------------------------------------------


def test_health_says_ok_and_does_not_call_the_model(tmp_path, make_client):
    app, model, _ = a_app(tmp_path)
    response = make_client(app).get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})
    assert model.calls == []


def test_chat_returns_the_reply_the_thread_and_a_trace_id_and_every_question_has_its_own_trace(tmp_path, make_client):
    app, _, path = a_app(tmp_path, "Hello! How can I help?")
    response = post_chat(make_client(app), "Hi", "t-1")
    body = response.json()
    assert response.status_code == 200
    assert set(body) == {"thread_id", "reply", "trace_id"}
    assert (body["thread_id"], body["reply"]) == ("t-1", "Hello! How can I help?")
    records = read_trace(path)
    assert {record["trace_id"] for record in records} == {body["trace_id"]}
    assert next(record for record in records if record["parent_run_id"] is None)["run_id"] == body["trace_id"]
    assert uuid.UUID(body["trace_id"])
    (tmp_path / "again").mkdir()
    app, _, path = a_app(tmp_path / "again", "One.", "Two.")
    client = make_client(app)
    first, second = post_chat(client, "a").json(), post_chat(client, "b").json()
    assert first["trace_id"] != second["trace_id"]
    assert len(build_tree(read_trace(path))) == 2


def test_a_thread_remembers_its_conversation_and_another_thread_does_not_see_it(tmp_path, make_client):
    app, model, _ = a_app(tmp_path, "Nice to meet you, Sam.", "Your name is Sam.", "I do not know your name.")
    client = make_client(app)
    post_chat(client, "My name is Sam.", "thread-a")
    post_chat(client, "What is my name?", "thread-a")
    post_chat(client, "What is my name?", "thread-b")
    texts = [[message.text for message in call] for call in model.calls]
    assert "My name is Sam." in texts[1]
    assert "Nice to meet you, Sam." in texts[1]
    assert texts[1][-1] == "What is my name?"
    assert "My name is Sam." not in texts[2]
    assert len(model.calls[2]) == 2  # the system prompt and the question


def test_one_graph_and_one_checkpointer_serve_every_request(tmp_path, make_client):
    saver = InMemorySaver()
    app, _, _ = a_app(tmp_path, "One.", "Two.", checkpointer=saver)
    client = make_client(app)
    graph = app.state.shop.graph
    post_chat(client, "a", "t1")
    post_chat(client, "b", "t2")
    assert app.state.shop.graph is graph
    assert graph.checkpointer is saver
    for thread in ("t1", "t2"):
        assert saver.get_tuple({"configurable": {"thread_id": thread}}) is not None
    assert [m.text for m in graph.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]] == ["a", "One."]


def test_an_app_that_makes_a_new_checkpointer_for_each_request_forgets_the_thread():
    model = scripted("First.", "Second.")
    config: Any = {"configurable": {"thread_id": "t1"}}
    make_bot(model, InMemorySaver()).invoke({"messages": [("user", "My name is Sam.")]}, config)
    make_bot(model, InMemorySaver()).invoke({"messages": [("user", "What is my name?")]}, config)
    assert len(model.calls[1]) == 2  # the system prompt and the question: the first request is gone


def test_two_questions_on_the_same_thread_at_the_same_time_are_answered_one_after_the_other_in_chat_and_in_a_stream(tmp_path):
    for endpoint in ("/chat", "/chat/stream"):
        folder = tmp_path / endpoint.replace("/", "_")
        folder.mkdir()
        app, model, _ = a_app(folder, model=SlowStreamModel(replies=["Reply one.", "Reply two."]))

        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                body = {"thread_id": "t1"}
                return await asyncio.gather(
                    client.post(endpoint, json=body | {"message": "first"}),
                    client.post(endpoint, json=body | {"message": "second"}),
                )

        responses = asyncio.run(asyncio.wait_for(go(), 15))
        assert [r.status_code for r in responses] == [200, 200]
        state = app.state.shop.graph.get_state({"configurable": {"thread_id": "t1"}})
        assert [message.type for message in state.values["messages"]] == ["human", "ai", "human", "ai"], endpoint


def test_a_question_that_makes_the_agent_loop_for_ever_is_stopped_by_the_step_limit(tmp_path, make_client, caplog):
    caplog.set_level(logging.DEBUG)
    loop = [ask_for("order_status", "ord-1001", call_id=f"call_{number}") for number in range(40)]
    app, model, _ = a_app(tmp_path, *loop)
    response = post_chat(make_client(app, raise_server_exceptions=False))
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "GraphRecursionError" in caplog.text
    assert 1 < len(model.calls) <= RECURSION_LIMIT  # each pass of the loop is two steps, so far fewer calls than the limit
    config = prepare_run(app.state.shop, ChatRequest("t1", "hi")).config
    assert config["recursion_limit"] == RECURSION_LIMIT


def test_the_app_runs_with_debug_off_and_a_debug_app_would_send_the_traceback(tmp_path, make_client):
    app, _, _ = a_app(tmp_path)
    assert app.debug is False
    async def boom(request):
        raise RuntimeError(f"password={PASSWORD}")

    from starlette.routing import Route

    app = Starlette(debug=True, routes=[Route("/boom", boom)])
    response = make_client(app, raise_server_exceptions=False).get("/boom")
    assert "Traceback" in response.text
    assert PASSWORD in response.text


# --- The service: requests from a web page in a browser -----------------------------------------------------------------------


def test_a_body_that_is_not_declared_as_json_gets_415_even_when_it_holds_valid_json(tmp_path, make_client):
    """A web page can send `text/plain` to any address without asking first; only `application/json` makes the browser ask (a preflight)."""
    app, model, path = a_app(tmp_path, "One.", "Two.", "Three.")
    client = make_client(app)
    body = json.dumps({"thread_id": "t1", "message": "hi"})
    for path_ in ("/chat", "/chat/stream"):
        for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "application/jsonp", ""):
            response = client.post(path_, content=body, headers={"Content-Type": content_type})
            assert response.status_code == 415, (path_, content_type)
            assert response.json() == {
                "error": {
                    "code": "unsupported_media_type",
                    "message": "Send the body as JSON with the header Content-Type: application/json.",
                }
            }
    assert model.calls == []
    assert read_trace(path) == []
    for content_type in ("application/json", "Application/JSON", "application/json; charset=utf-8"):  # accepted in any case, with a charset
        assert client.post("/chat", content=body, headers={"Content-Type": content_type}).status_code == 200, content_type
    assert len(model.calls) == 3


def test_a_request_from_a_page_on_another_site_is_refused_with_403_and_one_from_this_computer_or_with_no_origin_works(tmp_path, make_client):
    app, model, path = a_app(tmp_path, "unused")
    client = make_client(app)
    evil = ["https://evil.example", "http://localhost.evil.com", "http://127.0.0.1.evil.com", "null", "file://", "ftp://localhost", "http://[::1", "", "http://192.168.1.20:8000", "http://10.0.0.5", "http://0.0.0.0:8000", "http://127.1", "http://2130706433"]
    for origin in evil:
        for path_ in ("/chat", "/chat/stream"):
            response = client.post(path_, json={"thread_id": "t1", "message": "hi"}, headers={"Origin": origin})
            assert response.status_code == 403, (path_, origin)
            assert response.json()["error"]["code"] == "forbidden_origin"
            assert origin not in response.text or origin == ""
    response = client.post("/chat", content=b"x" * (MAX_BODY_BYTES + 1), headers={"Origin": "https://evil.example"})
    assert response.status_code == 403  # refused before the size is looked at
    response = client.post("/chat", content="{}", headers={"Origin": "https://evil.example", "Content-Type": "text/plain"})
    assert response.status_code == 403
    assert model.calls == []
    assert read_trace(path) == []
    (tmp_path / "again").mkdir()
    app, _, _ = a_app(tmp_path / "again", *[f"Reply {number}." for number in range(6)])
    client = make_client(app)
    assert post_chat(client).status_code == 200  # no Origin header, as from curl
    for origin in ("http://localhost:3000", "http://127.0.0.1:8000", "https://localhost", "http://[::1]:8000", "http://127.0.0.2"):
        assert post_chat(client, headers={"Origin": origin}).status_code == 200, origin
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 200  # nothing to protect here


# --- The service: bad requests ---------------------------------------------------------------------------------------------


def test_bad_requests_get_a_json_error_with_a_status_a_code_and_a_message_and_do_not_reach_the_model(tmp_path, make_client):
    app, model, path = a_app(tmp_path, "unused")
    client = make_client(app)
    cases = [
        (client.post("/chat", content=b"not json"), 400, "The body must be valid JSON."),
        (client.post("/chat", content=b"\xff\xfe"), 400, "The body must be valid JSON."),
        (client.post("/chat", json=[1]), 400, "The body must be a JSON object with thread_id and message."),
        (client.post("/chat", json={"thread_id": "a b", "message": "x"}), 400, "thread_id must be 1 to 64 letters, digits, hyphens or underscores."),
        (client.post("/chat", json={"thread_id": "t", "message": " "}), 400, "message must be text that is not blank."),
    ]  # fmt: skip
    for response, status, message in cases:
        assert response.status_code == status
        assert response.json() == {"error": {"code": "bad_request", "message": message}}
    assert model.calls == []
    assert read_trace(path) == []


def test_an_error_never_repeats_what_the_client_sent(tmp_path, make_client):
    app, _, _ = a_app(tmp_path)
    response = make_client(app).post("/chat", json={"thread_id": "t", "message": API_KEY + "x" * 600})
    assert response.status_code == 400
    assert API_KEY not in response.text


def test_a_body_over_the_limit_is_refused_with_413_before_the_model_is_asked(tmp_path, make_client):
    app, model, _ = a_app(tmp_path, "unused")
    client = make_client(app)
    response = client.post("/chat", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert model.calls == []


def test_a_body_with_no_declared_size_is_counted_as_it_arrives(tmp_path, make_client):
    app, model, _ = a_app(tmp_path, "unused")
    client = make_client(app)
    pieces = (chunk for chunk in [b"x" * 3000, b"y" * 3000])
    response = client.post("/chat", content=pieces)
    assert response.status_code == 413
    assert model.calls == []


def test_a_body_of_exactly_the_limit_is_accepted_and_one_byte_more_is_not(tmp_path, make_client):
    app, _, _ = a_app(tmp_path, "Hi.")
    client = make_client(app)
    base = b'{"thread_id": "t", "message": "hi"}'
    exact = base + b" " * (MAX_BODY_BYTES - len(base))
    assert client.post("/chat", content=exact).status_code == 200
    assert client.post("/chat", content=exact + b" ").status_code == 413


def test_unknown_paths_and_wrong_methods_get_the_same_json_error_shape(tmp_path, make_client):
    app, _, _ = a_app(tmp_path)
    client = make_client(app)
    missing = client.get("/nothing")
    assert (missing.status_code, missing.json()) == (404, {"error": {"code": "http_error", "message": "Not Found"}})
    wrong = client.put("/chat")
    assert (wrong.status_code, wrong.json()["error"]["message"]) == (405, "Method Not Allowed")
    assert wrong.headers["allow"] == "POST"
    assert client.get("/chat").status_code == 405


# --- The service: time limits and errors ----------------------------------------------------------------------------------


def test_a_question_that_runs_out_of_time_gets_504_and_the_trace_shows_the_cancellation(tmp_path, make_client):
    model = HangingModel(replies=["late"])
    app, _, path = a_app(tmp_path, model=model, timeout=0.2)
    client = make_client(app)
    try:
        response = post_chat(client)
        assert response.status_code == 504
        assert response.json() == {"error": {"code": "timeout", "message": "The bot took too long to answer. Please try again."}}

        def root_failed() -> bool:
            roots = [r for r in read_trace(path) if r["parent_run_id"] is None]
            return bool(roots) and roots[0]["status"] == "error"

        assert eventually(root_failed)
        assert [r for r in read_trace(path) if r["parent_run_id"] is None][0]["error"]["type"] == "CancelledError"
    finally:
        model.gate.set()


def test_the_time_limit_covers_the_wait_for_the_threads_lock(tmp_path):
    async def go():
        model = HangingModel(replies=["late"])
        app, _, _ = a_app(tmp_path, model=model, timeout=0.2)
        service: ShopService = app.state.shop
        try:
            async with service.locks.hold("t1"):
                with pytest.raises(ApiError) as caught:
                    await answer_chat(service, ChatRequest("t1", "hi"))
            return caught.value
        finally:
            model.gate.set()

    error = asyncio.run(asyncio.wait_for(go(), 10))
    assert (error.status, error.code) == (504, "timeout")
    assert error.message == "The bot took too long to answer. Please try again."


def test_an_unplanned_error_gets_500_with_an_error_id_and_nothing_else_from_the_error(tmp_path, make_client, caplog):
    caplog.set_level(logging.DEBUG)
    app, _, _ = a_app(tmp_path, model=ExplodingModel(replies=[]))
    client = make_client(app)  # the client re-raises errors that escape the app: none must
    response = post_chat(client, "Hi")
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    error_id = body["error"]["message"].removeprefix("Something went wrong on our side. Error id: ").removesuffix(".")
    assert len(error_id) == 12
    for leak in (PASSWORD, API_KEY, "Traceback", "RuntimeError", "main.py", "connection failed"):
        assert leak not in response.text, leak
    assert error_id in caplog.text
    assert "RuntimeError" in caplog.text  # the log has what the operator needs, with the secrets removed
    assert PASSWORD not in caplog.text
    assert API_KEY not in caplog.text


def test_an_unplanned_error_leaves_the_service_working(tmp_path, make_client):
    app, _, _ = a_app(tmp_path, model=ExplodingModel(replies=[]))
    client = make_client(app)
    assert post_chat(client).status_code == 500
    assert client.get("/health").status_code == 200
    assert post_chat(client, thread="t2").status_code == 500


def test_the_trace_of_a_failed_question_has_the_error_with_the_secret_removed(tmp_path, make_client):
    app, _, path = a_app(tmp_path, model=ExplodingModel(replies=[]))
    post_chat(make_client(app))
    assert eventually(lambda: any(r["status"] == "error" for r in read_trace(path)))
    text = path.read_text(encoding="utf-8")
    assert PASSWORD not in text
    assert API_KEY not in text
    assert "RuntimeError" in text


def test_a_secret_in_a_question_reaches_neither_the_trace_nor_the_log(tmp_path, make_client, caplog):
    caplog.set_level(logging.DEBUG)
    app, _, path = a_app(tmp_path, ask_for("order_status", "ord-1002"), "On its way.")
    message = f"Where is ord-1002? my key is {API_KEY} and my email is {EMAIL}"
    response = post_chat(make_client(app), message)
    assert response.status_code == 200
    for secret in (API_KEY, EMAIL):
        assert secret not in path.read_text(encoding="utf-8")
        assert secret not in caplog.text


# --- The service: streaming ---------------------------------------------------------------------------------------------------


def test_sse_event_writes_an_event_line_a_data_line_and_a_blank_line():
    assert sse_event("token", {"text": "hi"}) == 'event: token\ndata: {"text": "hi"}\n\n'
    assert sse_event("token", {"text": "café\nline"}) == 'event: token\ndata: {"text": "café\\nline"}\n\n'


def test_a_stream_sends_the_answer_as_token_events_then_done_with_the_trace_id(tmp_path, make_client):
    app, _, path = a_app(tmp_path, "Your kettle is on its way")
    with make_client(app).stream("POST", "/chat/stream", json={"thread_id": "t1", "message": "Where?"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        text = "".join(response.iter_text())
    events = events_of(text)
    tokens = [data["text"] for name, data in events if name == "token"]
    assert len(tokens) > 1
    assert "".join(tokens) == "Your kettle is on its way"
    assert [name for name, _ in events][-1] == "done"
    done = events[-1][1]
    assert done["thread_id"] == "t1"
    assert {record["trace_id"] for record in read_trace(path)} == {done["trace_id"]}


def test_a_stream_with_a_tool_call_sends_tokens_only_for_the_answer(tmp_path, make_client):
    app, _, path = a_app(tmp_path, ask_for("order_status", "ord-1002"), "It is on its way")
    with make_client(app).stream("POST", "/chat/stream", json={"thread_id": "t1", "message": "Where?"}) as response:
        events = events_of("".join(response.iter_text()))
    assert "".join(data["text"] for name, data in events if name == "token") == "It is on its way"
    assert [r["name"] for r in read_trace(path) if r["kind"] == "tool"] == ["order_status"]


def test_a_stream_uses_the_same_thread_memory_as_chat(tmp_path, make_client):
    app, model, _ = a_app(tmp_path, "Hello Sam", "You are Sam")
    client = make_client(app)
    with client.stream("POST", "/chat/stream", json={"thread_id": "t1", "message": "I am Sam"}) as response:
        "".join(response.iter_text())
    assert post_chat(client, "Who am I?").json()["reply"] == "You are Sam"
    assert "I am Sam" in [message.text for message in model.calls[1]]


def test_a_stream_with_a_bad_request_gets_a_normal_json_error_and_not_an_event_stream(tmp_path, make_client):
    app, model, _ = a_app(tmp_path)
    client = make_client(app)
    response = client.post("/chat/stream", json={"thread_id": "bad id", "message": "x"})
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert client.post("/chat/stream", content=b"x" * (MAX_BODY_BYTES + 1)).status_code == 413
    assert model.calls == []


def test_a_stream_that_runs_out_of_time_ends_with_an_error_event_and_no_done(tmp_path, make_client):
    model = HangingModel(replies=["late"])
    app, _, _ = a_app(tmp_path, model=model, timeout=0.2)
    try:
        with make_client(app).stream("POST", "/chat/stream", json={"thread_id": "t1", "message": "hi"}) as response:
            events = events_of("".join(response.iter_text()))
    finally:
        model.gate.set()
    assert events == [("error", {"code": "timeout", "message": "The bot took too long to answer. Please try again."})]


def test_a_stream_that_fails_ends_with_an_error_event_that_holds_no_secret(tmp_path, make_client, caplog):
    caplog.set_level(logging.DEBUG)
    app, _, _ = a_app(tmp_path, model=ExplodingModel(replies=[]))
    with make_client(app).stream("POST", "/chat/stream", json={"thread_id": "t1", "message": "hi"}) as response:
        text = "".join(response.iter_text())
    events = events_of(text)
    assert [name for name, _ in events] == ["error"]
    assert events[0][1]["code"] == "internal_error"
    for leak in (PASSWORD, API_KEY, "Traceback", "RuntimeError"):
        assert leak not in text
    assert events[0][1]["message"].rstrip(".").split()[-1] in caplog.text  # the error id is in the log
    assert PASSWORD not in caplog.text


# --- The service: the server settings ------------------------------------------------------------------------------------------


def test_server_config_listens_on_this_computer_by_default_and_writes_no_access_log(tmp_path):
    app, _, _ = a_app(tmp_path)
    config = server_config(app)
    assert (config.host, config.port) == ("127.0.0.1", 8000)
    assert config.app is app
    assert config.access_log is False
    assert config.limit_concurrency == MAX_CONNECTIONS
    assert config.timeout_keep_alive == KEEP_ALIVE_SECONDS
    assert config.timeout_graceful_shutdown == SHUTDOWN_SECONDS


def test_server_config_accepts_the_addresses_of_this_computer_and_a_chosen_port(tmp_path):
    app, _, _ = a_app(tmp_path)
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
        assert server_config(app, host, 9001).host == host
    assert server_config(app, port=9001).port == 9001


def test_server_config_refuses_every_address_that_other_computers_can_reach(tmp_path):
    app, _, _ = a_app(tmp_path)
    for host in ("0.0.0.0", "::", "", "192.168.1.20", "10.0.0.5", "example.com", "127.0.0.1.evil.com", "0"):
        with pytest.raises(ValueError, match="Refusing to listen on"):
            server_config(app, host)
    with pytest.raises(ValueError) as caught:
        server_config(app, "0.0.0.0")
    assert str(caught.value) == "Refusing to listen on 0.0.0.0: only this computer may connect. Use 127.0.0.1."


# --- Not sending traces anywhere ---------------------------------------------------------------------------------------------


def test_the_tests_run_with_langsmith_tracing_off_and_the_check_notices_when_it_is_on():
    assert external_tracing_enabled() is False
    with tracing_context(enabled=True):
        assert external_tracing_enabled() is True


def run_main(monkeypatch, *arguments: str) -> list[str]:
    """Run `main()` with the given command line, with a fake server and a scripted model, and return what it did."""
    __tracebackhide__ = True
    done: list[str] = []

    class FakeServer:
        def __init__(self, config: uvicorn.Config) -> None:
            done.append(f"server {config.host}:{config.port}")

        def run(self) -> None:
            done.append("run")

    monkeypatch.setattr(sys, "argv", ["main.py", *arguments])
    monkeypatch.setattr(lesson_main.uvicorn, "Server", FakeServer)
    monkeypatch.setattr(lesson_main, "make_model", lambda: done.append("model") or scripted("Hi"))
    lesson_main.main()
    return done


def test_main_refuses_to_start_when_langchain_would_send_traces_away_serves_on_this_computer_and_shows_a_trace(monkeypatch, tmp_path, capsys):
    with tracing_context(enabled=True):
        with pytest.raises(SystemExit) as stopped:
            run_main(monkeypatch)
    message = str(stopped.value)
    assert message.startswith("LangSmith tracing is switched on")
    named = set(re.findall(r"[A-Z][A-Z_0-9]+", message))  # whole names, so that LANGCHAIN_TRACING_V2 does not count as LANGCHAIN_TRACING
    assert {"LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"} <= named
    assert capsys.readouterr().out == ""  # nothing was started or announced
    assert run_main(monkeypatch) == ["model", "server 127.0.0.1:8000", "run"]
    assert "Serving on http://127.0.0.1:8000" in capsys.readouterr().out
    TraceWriter(tmp_path / "t.jsonl").write(a_record("a", kind="tool", name="order_status"))
    monkeypatch.setattr(lesson_main, "TRACE_PATH", tmp_path / "t.jsonl")
    assert run_main(monkeypatch, "show") == []  # no server and no model
    assert capsys.readouterr().out == "tool order_status 1.0 ms ok\n"


def test_make_tools_has_the_two_shop_tools_and_the_bot_is_built_with_them():
    assert [tool.name for tool in make_tools()] == ["order_status", "return_check"]
    model = scripted("Hi")
    make_bot(model).invoke({"messages": [("user", "hi")]})
    assert model.bindings[0]["tool_names"] == ["order_status", "return_check"]
