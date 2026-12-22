"""Tests for lesson 14. They use the scripted fake model and a folder of the test's own for traces. They need no Ollama, no API key and
no network.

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
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from course_support.fakes import ScriptedChatModel, scripted, tool_call_message
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langsmith.run_helpers import tracing_context

import main as lesson_main
from main import (
    MAX_TRACE_DEPTH,
    MAX_TRACE_ITEMS,
    MAX_TRACE_TEXT,
    MODEL_NAME,
    RECORD_KEYS,
    RECURSION_LIMIT,
    REDACTED,
    SpanNode,
    TraceFileError,
    TraceRecorder,
    TraceWriter,
    ask,
    build_tree,
    external_tracing_enabled,
    is_secret_key,
    make_bot,
    make_model,
    make_tools,
    message_summary,
    read_trace,
    redact_text,
    redact_value,
    render_tree,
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


def test_the_settings_keep_a_trace_small_and_use_a_small_local_model():
    assert (MAX_TRACE_TEXT, MAX_TRACE_ITEMS, MAX_TRACE_DEPTH, REDACTED) == (300, 20, 6, "[redacted]")
    assert (MODEL_NAME, RECURSION_LIMIT) == ("llama3.2", 12)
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
def test_ask_returns_the_answer_and_a_trace_id_that_is_the_run_id_of_the_top_span_in_the_file(tmp_path, monkeypatch):
    digits_first = uuid.UUID("94857231-9126-4bc7-8a3e-0123456789ab")
    monkeypatch.setattr(lesson_main, "uuid", type("FixedUuid", (), {"uuid4": staticmethod(lambda: digits_first), "UUID": uuid.UUID, "uuid5": uuid.uuid5, "NAMESPACE_DNS": uuid.NAMESPACE_DNS}))
    path = tmp_path / "traces.jsonl"
    model = scripted(ask_for("order_status", "ord-1002"), "It is on its way.")
    with watching_hooks():
        reply, trace_id = ask(model, "Where is order ord-1002?", path)
    assert (reply, trace_id) == ("It is on its way.", str(digits_first))
    records = read_trace(path)
    assert {record["trace_id"] for record in records} == {str(digits_first)}
    assert next(record for record in records if record["parent_run_id"] is None)["run_id"] == str(digits_first)
    assert [record["name"] for record in records if record["kind"] == "tool"] == ["order_status"]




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


# --- Not sending traces anywhere ---------------------------------------------------------------------------------------------


def test_the_tests_run_with_langsmith_tracing_off_and_the_check_notices_when_it_is_on():
    assert external_tracing_enabled() is False
    with tracing_context(enabled=True):
        assert external_tracing_enabled() is True
def run_main(monkeypatch, *arguments: str) -> list[str]:
    """Run `main()` with the given command line and a scripted model, and return what it did."""
    __tracebackhide__ = True
    done: list[str] = []
    monkeypatch.setattr(sys, "argv", ["main.py", *arguments])
    monkeypatch.setattr(lesson_main, "make_model", lambda: done.append("model") or scripted("It is on its way."))
    lesson_main.main()
    return done


def test_main_refuses_to_start_when_langchain_would_send_traces_away_asks_one_question_and_shows_the_trace(monkeypatch, tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    monkeypatch.setattr(lesson_main, "TRACE_PATH", path)
    with tracing_context(enabled=True):
        with pytest.raises(SystemExit) as stopped:
            run_main(monkeypatch, "Hello?")
    message = str(stopped.value)
    assert message.startswith("LangSmith tracing is switched on")
    named = set(re.findall(r"[A-Z][A-Z_0-9]+", message))  # whole names, so that LANGCHAIN_TRACING_V2 does not count as LANGCHAIN_TRACING
    assert {"LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"} <= named
    assert capsys.readouterr().out == ""  # nothing was asked or printed
    assert not path.exists()
    with watching_hooks():
        assert run_main(monkeypatch, "Where", "is", "order", "ord-1002?") == ["model"]
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "It is on its way."
    shown = re.fullmatch(r"Trace id: (\S+)\. Run `python main\.py show` to see the tree of every question in t\.jsonl\.", printed[1])
    assert shown is not None
    records = read_trace(path)
    assert {record["trace_id"] for record in records} == {shown.group(1)}
    model_call = next(record for record in records if record["kind"] == "model")
    assert model_call["input"]["last_message"]["text"] == "Where is order ord-1002?"  # the words of the command line, joined
    assert run_main(monkeypatch, "show") == []  # no model
    assert capsys.readouterr().out == render_tree(build_tree(records)) + "\n"




def test_make_tools_has_the_two_shop_tools_and_the_bot_is_built_with_them():
    assert [tool.name for tool in make_tools()] == ["order_status", "return_check"]
    model = scripted("Hi")
    make_bot(model).invoke({"messages": [("user", "hi")]})
    assert model.bindings[0]["tool_names"] == ["order_status", "return_check"]
