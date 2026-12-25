# Running it as a service

## Concept

Lesson 14 made the shop support bot observable: a callback handler writes a redacted trace of every step. So far the bot has still run only inside a test or a terminal. This lesson **runs** it as a small web service on your own computer, so that other programs can send it questions, and it writes a trace of every question with lesson 14's recorder, which `main.py` holds, written for you.

A **service** is a program that waits for requests and answers them. Starlette, a small web library, describes the service as an **ASGI** application (ASGI is the standard way for a Python web application and a web server program to talk to each other; the application is a function, and the server calls it for every request). The server program is **uvicorn**. The service has three **endpoints** (an endpoint is one address that a client can send a request to, with the work that answers it):

- `GET /health` says that the service is running;
- `POST /chat` takes a thread id and a message and returns the bot's answer;
- `POST /chat/stream` takes the same and sends the answer back piece by piece as **server-sent events**, a plain-text format in which the server keeps one response open and writes events into it as they happen, so a screen can show words while the model is still writing.

A service has dangers that a script does not, and this lesson is about them: who can connect, how big a request can be, how long a question may take, whether two questions on one conversation collide, what an error tells the person who caused it, and how to keep **secrets** (passwords, keys, tokens, and personal data such as an email address) out of the logs as well as the trace. The trace is redacted by lesson 14's `redact_value`; the service's own log lines go through `redact_text`.

Three words in the picture below need a short explanation first. **Localhost** is your own computer talking to itself: a service that listens there can be reached only by programs on your computer, and that includes a web page open in your browser (see the Theory). A **checkpointer** (lesson 9) is the object that saves each conversation, so that the bot remembers the earlier messages of a thread. A **lock** lets one question at a time into a piece of code, so a second question on the same conversation waits for its turn and the two do not overwrite each other's saved messages.

```text
ONE QUESTION, FROM THE CUSTOMER TO THE TRACE FILE

 customer ──POST /chat──►  checks   ──►  one lock  ──►  the graph  ──► reply (JSON)
 (localhost)               size,          per thread    (agent, tools,
                           shape,         time limit     one shared
                           thread id                     checkpointer)
                                                           │
                              callbacks: the same run id ──┤
                                                           ▼
                                  TraceRecorder  ──►  redact  ──►  traces.jsonl
                                                                      │
                                         read_trace ► build_tree ► render_tree
                                                                      ▼
                                       chain LangGraph 14.0 ms ok
                                         chain tools 2.3 ms ok
                                           tool order_status 0.7 ms ok

THE LAYERS OF THE SERVICE, from outside to inside
 uvicorn          listens on 127.0.0.1 only, caps open connections, no access log
 your app         browser checks (Origin, JSON only), body-size limit, request checks, JSON errors, no tracebacks
 per-thread lock  two questions on one conversation take turns
 time limit       a question that hangs ends with a clear error
 the graph        the agent of lesson 5, with the checkpointer of lesson 9
 the recorder     redacts, then writes
```

## Theory

**What was checked.** Everything below was checked by running it against the installed packages: `langchain` 1.7.1, `langgraph` 1.3.5, `langchain-core` 1.9.6, `starlette` 1.11.2, `uvicorn` 0.58.0, `httpx` 0.29.0 and `langsmith` 0.18.2. You did not install Starlette, uvicorn or httpx by hand: they arrive as dependencies of other packages in `requirements.lock` (the `mcp` package needs Starlette and uvicorn; `langchain-core` and `mcp` need `httpx`, and so does `ollama`, the package that `langchain-ollama` uses). Nothing was added for this lesson.

### The tracing that this lesson reuses

Parts 1 to 3 of `main.py` are lesson 14's code, written for you: `redact_text`, `redact_value`, `TraceWriter`, `TraceRecorder`, `read_trace`, `build_tree`, `render_tree` and `summarise_trace`. The service makes one `TraceWriter` when the app is made, and a new `TraceRecorder` for every question (in `prepare_run`), with a new run id that is also the question's **trace id**: LangChain gives the outermost step the `run_id` of the config, so the trace id that the service returns to the client is the run id of the top span in `traces.jsonl` (lesson 14, "Where the run id comes from"). Two things from lesson 14 matter more here. The recorder's hooks run on a worker thread when the graph runs with `ainvoke`, and many questions can run at once, so `TraceWriter` takes a lock. And when a question runs out of time, the recorder is told with `CancelledError`, so the trace shows where the time went.

### Running it as a service

**Who can connect: localhost.** A server listens on an **address** and a **port**. The address `127.0.0.1` is **localhost**: your own computer talking to itself, which no other computer can reach. The port is a number that tells your computer which program a connection is for. The address `0.0.0.0` means "every network card of this computer", so anyone who can reach your computer (the café's Wi-Fi, a coworker, the internet if a router passes the port through) can send the bot a question, and this service has no login. `server_config` raises `ValueError` for any host that is not `localhost` or a loopback address (`127.0.0.1`, `::1`). Making a `uvicorn.Config` opens nothing, so the tests check it without a socket. To open the service to other people on purpose you would first add a login, a **proxy** (a program that sits in front of your service, receives the requests from the internet and passes them on, and can add TLS, the encryption of `https`) and **rate limits** (a cap on how many requests one client may send in a minute, so that one client cannot use up all the model's time); this lesson does not cover that.

**A web page in your browser is a program on your computer too.** Localhost keeps other computers out. It does not keep out a web page that you open in your own browser: the browser runs on your computer, and a page from any site can ask it to send a request to `http://127.0.0.1:8000`. The page cannot read the answer (browsers hide answers from other sites), but the request still arrives, the model runs and the conversation changes. Seen: a `POST` with the content type `text/plain` and a body that held valid JSON got `200`. `check_browser_request` closes this with two checks, which run before the body is read:

- **The content type must be `application/json`**, or the answer is `415 Unsupported Media Type`. A web page can send a plain-text, form or file body to any address with no permission check at all. To send `application/json` the browser must first send a **preflight** request: a question, sent before the real request, that asks the server whether a page from that other site may send it. The real request goes ahead only when the answer says yes, and this service never says yes, so a web page can never get a JSON request through. A program such as `curl` sends no preflight and is not affected.
- **An `Origin` header must name this computer, when there is one.** A browser puts an `Origin` header (the site that the page came from, for example `https://evil.example`) on every cross-site `POST`. An `Origin` whose host is not `localhost`, `127.0.0.1` or `::1`, or is the text `null` (which sandboxed pages send), gets `403 Forbidden`. A request with no `Origin`, as from `curl`, still works. This also stops a page whose own name has been made to point at `127.0.0.1`.

Neither check is a login: any program on your computer can still send requests.

**Request size.** uvicorn's `Config` has no setting for the size of a request body (read its signature: there is none). Without a limit, one client can send a gigabyte and your program reads it into memory. `read_body` checks twice. First the `Content-Length` header, which declares the size: over the limit means `413 Payload Too Large` before a byte is read. But a **chunked** body, which arrives in pieces with no declared size, has no such header (seen: the header is `None` when a client sends an iterator), so the second check counts the bytes as they arrive and stops as soon as the total passes the limit. The limit is 4,096 bytes; the message limit is 500 characters; the thread id is 1 to 64 letters, digits, hyphens or underscores. `parse_chat_request` refuses everything else with a short message that never repeats what the client sent, because it may be a secret.

**The server's own settings.** `server_config` gives uvicorn four numbers, each with a reason. At most 20 connections at once (more get `503 Service Unavailable`): plenty for one laptop, and a flood of connections cannot use up its memory. An idle connection is kept open for 3 seconds: long enough to be reused for the next question, short enough not to hold a slot for a client that has gone quiet (uvicorn's own default is 5). A running question gets 10 seconds to finish when the server is told to stop, so that Ctrl+C neither cuts a question off at once nor feels stuck. The access log is off, as below.

**Time limits.** `asyncio.timeout(seconds)` cancels the work when the time is up, and `answer_chat` turns that into `504 Gateway Timeout`. The limit is 30 seconds: longer than a small local model needs for a short answer, and short enough that a person has not given up waiting. The agent's own step limit is 12: the longest normal question takes 5 steps (a model call, two tool calls one after the other and the last model call), each further round of tools adds 2, so 12 allows five rounds of tools and still stops a loop quickly. Two traps, both seen: (1) the model call of the scripted fake is plain blocking Python, which LangChain runs on a worker thread. Cancelling the request does not stop a thread: the request ends at once with 504, but the thread carries on until the model returns. A time limit frees the client and the lock; it does not free the work. (2) The checkpointer saved the customer's message before the model was called, so after a timeout the thread's history ends with a question that has no answer (the state showed only the `HumanMessage`). The next question on that thread arrives after it. The time limit also covers the wait for the thread's lock, so a question queued behind a hung one gives up too.

**One checkpointer, shared.** Lesson 9's checkpointer saves each thread's conversation under its thread id. The service makes **one** `InMemorySaver` and **one** graph when the app is made, and every request uses them. A checkpointer made inside the request would be empty each time, and the bot would forget the conversation after one question (a test builds two bots with two savers and shows that the second sees only its own question). `InMemorySaver` loses everything when the program stops, which is fine on a laptop. A service that must remember across restarts needs a database-backed saver, such as the Postgres saver that lesson 9 names, which is **not installed** in this course.

**Per-thread state and the lock.** Different thread ids never see each other's messages (a test checks what the model was sent). The same thread id needs more care. Two questions on one conversation at the same moment both load the same saved history, both add to it, and the second save overwrites the first. The right history is `human, ai, human, ai`. Seen: with no lock, two simultaneous questions, "first" and "second", gave a different outcome from run to run and from one Python version to another, and every outcome was wrong. In 30 runs, Python 3.13 gave `human, human, ai` 17 times and `human, ai` 13 times, and Python 3.11 gave `human, ai` 29 times and `human, human, ai` once; either way at least one message or answer was lost. With the lock the history was right in all 30 runs on both versions. `ThreadLocks` gives each thread id its own `asyncio.Lock`, so the questions take turns, and drops a lock when nobody holds it, so the table does not grow with every thread id ever used. This lock works inside one process. Two copies of the service would need a lock in the database.

**A thread id is a name, not a password.** Anyone who can connect to the service and knows or guesses a thread id gets that conversation: the bot reads the history saved under that id and answers with it in mind (checked: a question on a thread called `alice` was answered with alice's earlier messages). On localhost the only ones who can connect are programs on your computer, which is acceptable for a lesson. A service that other people use needs **sign-in**: it works out who is asking, and lets each person use only their own threads. This lesson does not build one.

**Graceful errors.** A client should learn what it did wrong, and nothing about how your program is built. Every endpoint is wrapped by `guarded`. An `ApiError` becomes a JSON body, `{"error": {"code": ..., "message": ...}}`, with its status. Any other exception becomes `500` with a generic message and an **error id**, a random label that is also written to the log with the redacted traceback, so that the customer can quote the id and you can find the line. What does not happen: no traceback, no file path and no exception text reaches the client. Three things were seen when running it:

- Starlette in **debug mode** (`Starlette(debug=True)`) sends the traceback of an unhandled error to the client, with the file paths and the text of the error. `create_app` sets `debug=False`, and a test fails if that changes.
- An error that escapes the app is logged by uvicorn with its full text. With a route that raised `RuntimeError("db password=hunter2 failed")`, the server log held `RuntimeError: db password=hunter2 failed`. `guarded` catches the error first, so uvicorn never sees it, and the log line is the one that `log_unexpected` wrote, with the secret redacted.
- uvicorn's **access log** (one line that the server writes for every request that it receives) writes the whole address of each request, **query string** included (the query string is the part of an address after the `?`, such as `?api_key=abc123`). A request to `/ok?api_key=abc123` appeared in the log as `GET /ok?api_key=abc123`. `server_config` turns the access log off, and the first rule stands: never put a secret in a URL.

**Streaming with server-sent events.** [Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html) are text. Each event is a line `event: <name>`, a line `data: <one line of JSON>` and a blank line. The response has the content type `text/event-stream`. `sse_event` writes one, and Starlette's `StreamingResponse` sends a generator's output as it is produced. `stream_events` asks the graph for `stream_mode="messages"`, which yields each piece of the model's reply as it is written (`AIMessageChunk`), and sends the pieces that have text as `token` events, then a `done` event with the trace id. (The package `sse-starlette` is installed, as a dependency of `mcp`; this lesson does not use it, because the format is small enough to write out.)

Once the first byte of a streamed response is sent, the status is sent too, and an error can no longer change it. So a bad request is checked **before** the stream starts and gets an ordinary `400` or `413` JSON error, and an error during the stream becomes an `error` event, after which the stream ends with no `done`. The event holds a code and a message that are safe, never the exception.

**Testing it with no server and no socket.** `Starlette` apps are plain ASGI functions, so a test can call them directly. `TestClient` (from `starlette.testclient`, which uses `httpx`) sends requests to the app in memory, and `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` does the same from async code. Neither opens a port. The tests go further: an automatic fixture makes `socket.bind` and `socket.connect` fail, so a test that tried to use the network would fail, and another fixture switches LangSmith tracing off (lesson 14). Each test has a time limit of 20 seconds. On Linux and macOS an alarm interrupts a test that hangs, where it hangs, and fails it with a message. Windows has no such alarm, so there a test is failed only after it returns, and for a test that never returns (or hangs where an alarm cannot reach) a separate timer ends the whole run, with a traceback of every thread, after 60 seconds. `uvicorn` itself is never started by a test; `server_config` is checked as data. Start it yourself in the hands-on part.

**Not sending traces anywhere.** Nothing in this lesson sends data to another computer: the trace is a file in the lesson's folder, and the service listens on localhost. As in lesson 14, `main()` refuses to start when an environment variable switches LangSmith tracing on, because LangChain would then send every conversation to that service without your redaction.

**What to expect from a small local model.** `python main.py` serves the bot with `llama3.2` through Ollama, which is free and runs on your computer. A small model may skip a tool or answer in different words, and the trace shows what it did. A paid provider charges for every model call and for the tokens that a trace tells you about; a trace is how you would notice a loop of calls that costs money. The tests use only the scripted fake model.

## Check questions

```question
id: localhost
prompt: Why does the service listen on 127.0.0.1 and not 0.0.0.0, and what other limits does a service on your laptop still need?
answer: 127.0.0.1 is your own computer, so only programs on it can connect, while 0.0.0.0 accepts connections from every network that reaches the computer and this service has no login. It still needs a check that refuses a web page from another site (JSON only, and an Origin that is this computer), a limit on the body size, a time limit for each question, one lock per thread, errors that show no traceback, and redaction of secrets in traces and logs.
explanation: >-
  Binding to localhost is the cheapest protection, and it protects nothing against a program on the same computer (a web page in
  your browser is one) or a mistaken request, so the other limits stay. uvicorn has no setting for body size, so the app counts the bytes itself.
```

```question
id: browser-request
prompt: The service listens on 127.0.0.1. Why can a web page from another site still reach it, and which two checks stop that?
answer: The browser runs on your computer, so a page from any site can make it send a request to 127.0.0.1. The service answers 415 to a body that is not declared as application/json, which a page can send only after a preflight that the service never allows, and 403 to an Origin header that is not this computer.
explanation: >-
  The page cannot read the answer, but the request still arrives and the model still runs. A plain-text or form body needs no permission
  from the server, so refusing everything that is not JSON, and every foreign Origin, closes the gap. Neither check is a login.
```

```question
id: shared-saver-and-lock
prompt: Why does the service make one checkpointer and one graph when the app starts, and why does it need a lock for each thread id?
answer: A checkpointer made for each request would be empty, so the bot would forget the conversation after one question. Two simultaneous questions on one thread would both load the same history and the second save would overwrite the first, so a lock for each thread id makes them take turns.
explanation: >-
  The saver keeps conversations under thread ids, so it has to outlive a request. Without the lock, two simultaneous questions
  left a history with a message or an answer missing (human, human, ai or human, ai) and not human, ai, human, ai. The lock is only for one process.
```

```question
id: stream-errors
prompt: Why does POST /chat/stream check the request before the stream starts, and what happens to an error that comes after the first event?
answer: Once the first byte of a streamed response is sent, the status code is sent too and cannot change. So a bad request is checked first and gets an ordinary JSON error such as 400 or 413. An error during the stream becomes an error event with a safe code and message, and the stream ends with no done event.
explanation: >-
  An HTTP status is the first thing in a response. A client that reads 200 and then a broken stream needs another signal, and the
  error event is that signal. The event never carries the exception's text, which can hold a secret.
```

## Hands-on

Open **Your code**. This lesson has one more file in the folder, `pytest.ini`, which makes pytest print each failure in a short form, leave out the list of failures at the end and leave out the captured output, so that the output of the unfinished starter stays short. Leave it as it is. In `main.py`, all of lesson 14's code (parts 1 to 3: redaction, the recorder and reading a trace back), the settings (`HOST`, `PORT`, `TRACE_PATH`, `MAX_BODY_BYTES`, `MAX_MESSAGE_CHARS`, `THREAD_ID_PATTERN`, `REQUEST_TIMEOUT_SECONDS`, `RECURSION_LIMIT`, `MAX_CONNECTIONS`, `KEEP_ALIVE_SECONDS`, `SHUTDOWN_SECONDS` and the trace settings), `make_model`, the shop (`ORDERS`, `order_status`, `return_check`, `make_tools`, `make_bot`), the classes (`ApiError`, `ChatRequest`, `ChatReply`, `ShopService`, `Run`, `ThreadLocks` apart from `hold`), `check_browser_request`, `read_chat_request`, `prepare_run`, `sse_event`, `error_response`, `log_unexpected`, the three endpoints, `http_error_handler`, `external_tracing_enabled` and `main` are written for you. Write eight functions, all in part 4. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

- `parse_chat_request(data)` checks a request, and `read_body(request, limit)` reads a body without trusting its declared size.
- `ThreadLocks.hold(thread_id)` takes one thread's turn.
- `answer_chat(service, chat)` and `stream_events(service, chat)` run the graph for a question, answering and streaming, with the lock and the time limit.
- `guarded(endpoint)` turns every error into a safe JSON response.
- `create_app(model, trace_path)` builds the app, and `server_config(app, host, port)` makes the server settings and refuses a host that is not on this computer.

The tests use the scripted fake model, a folder of the test's own for traces and Starlette's in-memory test client, so they need no Ollama and no network, and none opens a port. They take a few seconds.

When you first run the tests on the starter, 7 of the 48 pass and 41 fail. That is expected, and nothing is broken. The 7 that pass check code that is written for you (the settings, `make_model`, `sse_event`, the LangSmith check and the shop's tools), the fixture that keeps the tests off the network, and what happens when a checkpointer is made for each request, which uses a small graph of its own, so they need none of your functions. The 41 that fail are the ones that your eight functions make pass.

Then run it for real. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/15/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and start the service:

```sh
python main.py
```

It prints `Serving on http://127.0.0.1:8000` and waits; press Ctrl+C to stop it. In a second terminal, ask it questions with `curl` (a command-line program that sends web requests; on Windows, use `curl.exe`):

```sh
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"thread_id": "sam-1", "message": "Where is order ord-1002?"}'
curl -N -X POST http://127.0.0.1:8000/chat/stream -H "Content-Type: application/json" -d '{"thread_id": "sam-1", "message": "And can I return it?"}'
python main.py show
```

The last command prints the trace tree of every question in `traces.jsonl`.

On Windows, the `-d '...'` bodies above do not work as written. The Command Prompt (`cmd`) does not treat single quotes as quotes at all, and Windows PowerShell (the version that comes with Windows) removes the double quotes inside the JSON when it passes it to `curl.exe`, so the service receives broken JSON and answers `400`. The commands below work in Windows PowerShell and in PowerShell 7. Use `Invoke-RestMethod`, PowerShell's own command for web requests, for the first two requests. It sends the body exactly as written and prints the JSON answer as a small table:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body '{"thread_id": "sam-1", "message": "Where is order ord-1002?"}'
```

`Invoke-RestMethod` waits for the whole answer, so it cannot show a stream arriving. For the stream, save the body in a file and let `curl.exe` read it (the `@` in `"@ask.json"` means "read the body from this file"):

```powershell
Set-Content ask.json '{"thread_id": "sam-1", "message": "And can I return it?"}'
curl.exe -N -X POST http://127.0.0.1:8000/chat/stream -H "Content-Type: application/json" --data-binary "@ask.json"
```

The `curl` commands in the list below work the same way in PowerShell: put the JSON in a file with `Set-Content`, and write `--data-binary "@ask.json"` in place of `-d '...'`. In the Command Prompt, make the file in a text editor and use the same `--data-binary "@ask.json"`.

Try these:

- Ask the same thread two questions and watch the second use the first (`"What did I just ask?"`). Then use a new thread id and see that it does not.
- Ask with a made-up key and email address in the message. Open `traces.jsonl` in an editor and look for them: lesson 14's redaction has replaced them.
- Send a bad request: `curl -i -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"thread_id": "a b", "message": "x"}'`, and a body over 4,096 bytes. Read the status lines and the JSON.
- Send what a web page could send. Without the header `Content-Type: application/json` (`curl -i -X POST http://127.0.0.1:8000/chat -H "Content-Type: text/plain" -d '{"thread_id": "a", "message": "x"}'`) the answer is `415`. With an `Origin` header (`-H "Origin: https://evil.example"`) it is `403`. Without one, as in the first curl commands, it works.
- In `create_app`, change `debug=False` to `debug=True` and ask for a path that raises: the guard still catches the errors of endpoints, so make a route that does not use it (copy the debug test) to see the traceback arrive.
- Set `REQUEST_TIMEOUT_SECONDS` to `1` and ask something that takes a small model longer. Look for the 504, and then for `CancelledError` in the tree.
- In `server_config`, call it with `"0.0.0.0"` in a Python prompt and read the error. (Do not start a server there.)

## Recap and next

You ran an agent as a service on your computer. The service answers `POST /chat`, streams `POST /chat/stream` as server-sent events and says `GET /health`; it listens on localhost only, refuses a request from a web page on another site (JSON only, and an `Origin` that is this computer), limits the size of a body (including a chunked one), limits the time of a question, shares one checkpointer, gives each thread one lock, hides tracebacks and exception text from clients, and keeps secrets out of its logs. A thread id is a name and not a password, so a real service needs sign-in. Every question leaves a redacted trace through lesson 14's recorder, with a trace id that the client gets back and that the trace file can be searched for. **Next:** lesson 16 is the capstone: a support agent that combines retrieval, tools, memory and human approval.
