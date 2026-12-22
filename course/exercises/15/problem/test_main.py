"""Tests for lesson 15. They use the scripted fake model, a folder of the test's own for traces, and Starlette's test client, which calls the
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
import re
import signal
import socket
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest
from course_support.fakes import ScriptedChatModel, scripted, tool_call_message
from langchain_core.messages import AIMessage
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
    ThreadLocks,
    TraceWriter,
    answer_chat,
    build_tree,
    create_app,
    external_tracing_enabled,
    make_bot,
    make_model,
    make_tools,
    parse_chat_request,
    prepare_run,
    read_body,
    read_trace,
    server_config,
    sse_event,
)

# The most seconds that one test may take, and the most before a timer ends the whole run (for a hang that an alarm cannot reach).
TEST_SECONDS = 20
HARD_STOP_SECONDS = 60

# Made-up secrets and personal data. None of them is real. Every test that checks a leak looks for these exact texts.
EMAIL = "sam.example@example.com"
API_KEY = "sk-" + "a1b2c3d4" * 4
PASSWORD = "hunter2"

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




def ask_for(name: str, order_id: str, call_id: str = "call_1", usage: dict | None = None) -> AIMessage:
    """A scripted reply that asks for one tool, with token usage when it is given."""
    reply = tool_call_message(name, {"order_id": order_id}, call_id=call_id)
    if usage:
        reply.usage_metadata = usage  # type: ignore[assignment]
    return reply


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
