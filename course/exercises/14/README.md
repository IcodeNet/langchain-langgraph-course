# Observability and running it

## Concept

So far the shop support bot has run inside a test or a terminal, where you can watch it. A bot that other programs talk to is different: it runs when nobody is looking, and when a customer says "it gave me a strange answer", you have to find out what happened after the fact. This lesson does two things: it makes the bot **observable**, and it **runs** it as a small web service on your own computer.

**Observability** means being able to find out what a program did from the records that it leaves behind, without running it again. For an agent the useful record is a **trace**: the story of one question, step by step. Each step is a **span**: one timed piece of work, such as "the model was called", "the `order_status` tool ran" or "the graph's `tools` node ran". A span has a name, a start time, a duration, a status (worked or failed), the input and output that matter, and, for a model call, how many tokens it used. Every span has a **run id**, a unique label that LangChain gives each step, and the id of its **parent**, the step that started it. Those two ids are enough to turn a flat list of spans back into a tree: the whole question at the top, the nodes of the graph under it, and the model calls and tool calls under the nodes.

LangChain lets you listen to every step through a **callback**: an object whose methods LangChain calls when something happens, such as `on_chat_model_start` when a model call begins and `on_tool_end` when a tool finishes. A class that inherits from `BaseCallbackHandler` is a **callback handler**. You hand it to a run in the run's config, `{"callbacks": [handler]}`, and LangChain calls it for the whole run, including the steps inside the graph. This lesson builds a handler, `TraceRecorder`, that writes one **JSON line** for every finished span. JSON lines is a file format with one JSON object on each line, which a program can append to cheaply and read back one line at a time.

The tracing here is on your own computer and free: a file, written by a small piece of Python. The lesson ends by naming bigger tools that you can add later.

The second half runs the graph as a **service**: a program that waits for requests and answers them. Starlette, a small web library, describes the service as an **ASGI** application (ASGI is the standard way for a Python web application and a web server program to talk to each other; the application is a function, and the server calls it for every request). The server program is **uvicorn**. The service has three **endpoints** (an endpoint is one address that a client can send a request to, with the work that answers it):

- `GET /health` says that the service is running;
- `POST /chat` takes a thread id and a message and returns the bot's answer;
- `POST /chat/stream` takes the same and sends the answer back piece by piece as **server-sent events**, a plain-text format in which the server keeps one response open and writes events into it as they happen, so a screen can show words while the model is still writing.

A service has dangers that a script does not, and the second half of the lesson is about them: who can connect, how big a request can be, how long a question may take, whether two questions on one conversation collide, what an error tells the person who caused it, and, running through everything, how to keep **secrets** (passwords, keys, tokens, and personal data such as an email address) out of the trace and the logs. **Redaction** is replacing such text with a label before it is written down: `sam@example.com` becomes `[redacted: email address]`.

Three words in the picture below need a short explanation first. **Localhost** is your own computer talking to itself: a service that listens there can be reached only by programs on your computer, and that includes a web page open in your browser (see Part 3). A **checkpointer** (lesson 9) is the object that saves each conversation, so that the bot remembers the earlier messages of a thread. A **lock** lets one question at a time into a piece of code, so a second question on the same conversation waits for its turn and the two do not overwrite each other's saved messages.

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

**What was checked.** Everything below was checked by running it against the installed packages: `langchain` 1.7.0, `langgraph` 1.3.5, `langchain-core` 1.9.5, `starlette` 1.11.2, `uvicorn` 0.58.0, `httpx` 0.29.0 and `langsmith` 0.18.0. You did not install Starlette, uvicorn or httpx by hand: they arrive as dependencies of other packages in `requirements.lock` (the `mcp` package needs Starlette and uvicorn; `langchain-core` and `mcp` need `httpx`, and so does `ollama`, the package that `langchain-ollama` uses). `langsmith` is installed because `langchain-core` needs it. Nothing was added for this lesson.

### Part 1: what a callback handler is told

You write a handler by inheriting from `BaseCallbackHandler` (from `langchain_core.callbacks`) and writing the methods for the events that you care about. These are the ones that this lesson uses, with the arguments that LangChain passes (read from `langchain_core.callbacks.base`, and each one printed from a real run of the bot):

| Hook | Called when | What it gets |
|---|---|---|
| `on_chain_start` / `on_chain_end` / `on_chain_error` | the whole graph, and each node of it, starts, ends or fails | `run_id`, `parent_run_id`, `metadata`, and the step's name in `kwargs["name"]` (`LangGraph` for the graph, `model` and `tools` for the nodes of the agent) |
| `on_chat_model_start` | a chat model is about to be called | `messages` (a list of lists of messages), `run_id`, `parent_run_id`, and `kwargs["invocation_params"]`, which holds the model's own type name |
| `on_llm_end` / `on_llm_error` | the model answered, or failed | the `LLMResult`, whose `generations[0][0].message` is the reply |
| `on_tool_start` / `on_tool_end` / `on_tool_error` | a tool is called, returns, or raises | `serialized["name"]`, `inputs` (the arguments as a dictionary), and the output |

`run_id` and `parent_run_id` are the two ids of a span. In a real run of the bot the graph's own step has no parent, each node's parent is the graph, and each model call and tool call has a node as its parent. `metadata` holds the `thread_id` of the conversation, so every span can say which conversation it belongs to.

**Where the run id comes from.** LangChain makes a run id for every step. For the outermost step you can choose it: put `"run_id": some_uuid` in the config and the graph's own span has exactly that id (checked by running it). The service does this, so the **trace id** that it returns to the client is the run id of the top span, and `traces.jsonl` can be searched for it.

**Token usage.** A model that reports how many tokens it read and wrote puts them in `AIMessage.usage_metadata`, a dictionary of `input_tokens`, `output_tokens` and `total_tokens` (a token is a small piece of text that a model reads or writes, as in lesson 1). `ChatOllama` fills it from the counts that Ollama returns (`prompt_eval_count` and `eval_count`, in the installed `langchain_ollama` source). The scripted fake model of this course reports nothing, so a test that wants usage gives its scripted reply a `usage_metadata`. A trace therefore says `None` for a model call that reported nothing, and `summarise_trace` counts those calls, because a token total that leaves some calls out is a lower bound and not the true cost.

**Traps with callbacks, each seen by running it.**

- **A bug in a hook does not stop the run.** LangChain catches an error that a handler raises, logs a warning (`Error in TraceRecorder.on_chain_start callback: ...`) and carries on. A handler with a mistake in every hook (a hook that took an argument called `name` twice) still let the bot answer. That is right for production (tracing must never break answers) and it hides your bugs: the symptom is an empty or short trace file and one line in the log. The tests of this lesson therefore watch LangChain's log for hook failures (`watching_hooks` in `test_main.py`).
- **`raise_error = True` does not help with `NotImplementedError`.** The handler setting `raise_error` makes LangChain re-raise a hook's error. A hook that raises `NotImplementedError` is not re-raised even then, because LangChain reads that error as "this handler has no such hook". That is why an unfinished starter shows up as a hook-failure message and not as a crash.
- **A tool error that the tool node handles looks like a success.** The two shop tools use `handle_tool_error=True` (lessons 5 and 13), so a `ToolException` is turned into a `ToolMessage` with `status="error"` and the model is told. `on_tool_error` is not called: `on_tool_end` is, with that message. A recorder that treats every `on_tool_end` as success shows a failed lookup as `ok`. `on_tool_end` checks the status. An error that is not a `ToolException` (a `RuntimeError` inside the tool) does call `on_tool_error`, and then the graph raises.
- **A sync handler runs on another thread when the graph runs async.** With `graph.ainvoke`, the hooks of a plain (not `async def`) handler ran on a worker thread (its name was `asyncio_0`) and not on the thread of the event loop. So two requests can write at the same time, and `TraceWriter` takes a lock. (An **event loop** is the part of Python that runs async code. A **thread** is one line of execution inside a program; several can run at once. A **lock** lets one thread or task at a time into a piece of code.) For a handler that must wait for the network, LangChain has an async version, `AsyncCallbackHandler`; a file append is quick enough for the plain one.
- **A cancelled run is still reported.** When a question runs out of time, `on_llm_error` and then `on_chain_error` (for the node and for the graph) are called with `CancelledError` (the error that stops a cancelled async task), so the trace shows where the time went. `fail_span` stores it like any other error.

**What a span records, and what it does not.** `TraceRecorder` follows one rule: record what you need to find a fault, and nothing else. The graph and its nodes record only a name, a time and a status. The state of the graph holds the whole conversation, and copying it into every span would make a large file and a large risk. A model call records how many messages it was sent and the last one (the question that it was just asked), and its reply and tool calls. A tool call records its arguments and its result. An error records its type and its message, never a traceback, which holds file paths and lines of code.

**Redaction: the only way into the file.** A trace holds what customers type, what tools return and what errors say, and all three can hold secrets. A key pasted into a chat, an email address in a question, a database password inside an error message: each ends up in the trace unless something removes it. The rule of the lesson is **redact by default, at one door**: every record goes through `redact_value` inside `TraceWriter.write`, and there is no setting that switches it off and no second way to write to the file. If you need raw text to debug one problem, do it deliberately, on your own computer, in code that you remove after. `redact_value`:

- replaces the **value** of any dictionary key that names a secret (`api_key`, `apiKey`, `x-api-key`, `Authorization`, `accessToken`, `password`) with `[redacted]`, without reading it. The key is split into words first, so `input_tokens` (a number that you want to keep) is not mistaken for `token`;
- runs `redact_text` on all text: it replaces each match of a pattern with `[redacted: <what it was>]`. The patterns find an email address, a run of ten or more digits (a phone or card number), a key with a well-known start (`sk-`, `pk-`, `ghp_`, `gho_`, `ghs_`, `github_pat_`, `glpat-`, Slack's `xox`, `AKIA` and `AIza`), a `Bearer` token, an `Authorization: Basic` login, a JSON web token (the three-part `eyJ...` text that carries a login), settings written as text (`password=...`, `token: ...`, `"password": "..."` in JSON text, and `password is ...`), and the password in `https://user:pass@host`. A whole number is checked too: `redact_value` turns a number of ten or more digits, such as a card number sent as a JSON number, into `[redacted: long number]`, and leaves a short one as the number;
- keeps the ids of the trace itself. A run id is a **UUID**, a label of 32 hexadecimal digits in groups (`94857231-9126-4bc7-8a3e-0123456789ab`), and about 1 in 85 of them starts with two groups made only of digits, which the pattern for long numbers would cut up (`[redacted: long number]-4bc7-...`). Then the trace id that the service gives to the client would not be in the file, and "search the file for the trace id" would fail for those questions. So a value under the key `run_id`, `parent_run_id` or `trace_id` is kept as it is when it is exactly a UUID. A UUID has only the digits 0 to 9 and the letters a to f, so it cannot hold a secret. Any other value under those keys, and a UUID under any other key, is redacted like all text;
- cuts text to 300 characters, lists to 20 items and nesting to 6 levels, so a trace stays small and a dictionary that contains itself does not run for ever.

**The order matters, and so does the net.** Two mistakes are easy to make, and each is a test: (1) cutting the text first and redacting second lets a secret that straddles the cut slip through, because half a key no longer matches the pattern of a key, so `redact_value` redacts first and cuts after; (2) a pattern that starts with `\b` (a word edge: the place where a letter, digit or underscore meets something else) finds `sk-...` in `my key sk-...` but not in `xsk-...` or `my_sk-...`, where letters or an underscore run into the key. The patterns of this lesson therefore do not start with `\b`, and the tests try `xsk-`, `my_sk-`, `xAKIA...` and `my_password=...`.

That choice has a price, **false positives**: harmless text that is redacted. A word that ends in `sk` or `pk` and carries on with a hyphen and sixteen or more letters, digits, hyphens or underscores looks like a key, so `disk-usage-report-weekly-summary` becomes `di[redacted: api key]`. `the password is incorrect` loses the word `incorrect`, because `password is ...` is a pattern. A run of ten or more digits is removed even when it is an order number (`Order 1234567890 has shipped` loses the number). A false positive costs a little readability in a trace; a miss leaks a secret, so the lesson accepts the first to avoid the second. A test pins each example.

Redaction is a **net with holes**: it finds the shapes that it knows. Checked by running it, these are **not** found:

- a 40-character AWS secret key on its own, and text such as `aws_secret_access_key=...`, `passphrase=...`, `AccountKey=...` and `pass: ...` (only the words `password`, `passwd`, `pwd`, `secret`, `token` and `api_key` start a setting);
- a key with a known start and fewer than 16 characters after it, such as `sk-short12345`;
- an IBAN (`GB29NWBK60161331926819`), a national insurance, passport or other identity number, and a card number with two spaces between its groups (the first group stays);
- a phone number split by brackets or full stops (`(0770) 090-0123`, `07700.900.123`);
- an email address with spaces in it (`sam @ example.com`) or with no dot after the `@` (`sam@localhost`), and one that starts with a letter beyond a-z (`jörg@example.com` leaves `jö`);
- a private key block (`-----BEGIN PRIVATE KEY-----`);
- a name or a street address;
- a decimal number, such as a card number sent as `4111111111111111.0` (only whole numbers are checked);
- the values of dictionary keys such as `card_number`, `ssn`, `auth` and `session_id`: they are not treated as secret keys, so their values are only read as text, and a short secret there passes.

A test pins most of these holes, so that this list stays true. The honest rules are the ones of lesson 13: do not put secrets where they are not needed (keep keys in environment variables, never in a question or a URL), record less, and read your traces now and then.

**The trace file is private.** `TraceWriter` makes the file with mode `0600`: the owner may read and write it, and no other user of the computer may read it. (A file's **mode** says who may read, write or run it. A file made with the usual default, `0644`, can be read by every user of the computer, and the trace holds what customers typed.) The mode applies when the file is made, so a file from an earlier run keeps the mode it had, and Windows ignores modes and uses its own folder permissions. A test checks the mode on Linux and macOS and is skipped on Windows. A private file is the second layer after redaction, not a replacement for it.

**Errors inside the recorder's own file writing.** If the trace file cannot be written (the folder is missing, the disk is full), `TraceWriter.write` logs a warning and carries on. This matters twice: the customer still gets an answer, and LangChain's own warning for a hook error prints the error's text, which could hold the secret (the probe for this lesson printed `disk full password=hunter2` that way). The writer catches `OSError` and logs it through `redact_text`, so nothing raw reaches LangChain's log.

### Part 2: reading the file back

Spans are written when they **end**, so a child is in the file before its parent. `read_trace` reads the lines (a bad line raises `TraceFileError` that names the line number and never prints the line) and `build_tree` rebuilds the tree: each record goes under the record whose `run_id` is its `parent_run_id`, in order of start time. A record whose parent is missing (a file that was cut, or a trace that was filtered) becomes a root, and the same run id twice is refused. `render_tree` draws it, and `python main.py show` prints your own file:

```text
chain LangGraph 14.0 ms ok
  chain model 3.8 ms ok
    model scripted-chat-model 1.0 ms ok tokens=15
  chain tools 2.3 ms ok
    tool order_status 0.7 ms ok
  chain model 2.6 ms ok
    model scripted-chat-model 0.6 ms ok
```

That is the output of a real run with the scripted fake model, so the model calls are very fast. With a real model the model lines carry almost all of the time, which is the first thing a trace teaches. `summarise_trace` adds the totals: steps, errors, model calls, tool calls by name and tokens.

### Part 3: running it as a service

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

**Testing it with no server and no socket.** `Starlette` apps are plain ASGI functions, so a test can call them directly. `TestClient` (from `starlette.testclient`, which uses `httpx`) sends requests to the app in memory, and `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` does the same from async code. Neither opens a port. The tests go further: an automatic fixture makes `socket.bind` and `socket.connect` fail, so a test that tried to use the network would fail, and another fixture switches LangSmith tracing off (below). Each test has a time limit of 20 seconds. On Linux and macOS an alarm interrupts a test that hangs, where it hangs, and fails it with a message. Windows has no such alarm, so there a test is failed only after it returns, and for a test that never returns (or hangs where an alarm cannot reach) a separate timer ends the whole run, with a traceback of every thread, after 60 seconds. `uvicorn` itself is never started by a test; `server_config` is checked as data. Start it yourself in the hands-on part.

**Not sending traces anywhere.** Nothing in this lesson sends data to another computer: the trace is a file in the lesson's folder, and the service listens on localhost. One thing in the installed packages deserves a warning. `langsmith` is installed, and in the installed source `langsmith.utils.tracing_is_enabled()` is true when an environment variable such as `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is set to `true`. Whether anything is then sent depends on settings that this course never makes (a key and a destination), but the check is easy, so `main()` refuses to start when it is on, and the tests switch it off. Your own redaction would not apply to traces that another tool made.

**Next steps that you can add.** None of these is used in this course. What is said here is only what the installed packages show.

- **LangSmith.** Its Python client, `langsmith`, is installed (as above), and the switch described above is how LangChain would use it. The course does not use it.
- **OpenTelemetry.** Its Python packages (`opentelemetry`) are **not installed** here.
- **Langfuse**, including a copy that you run yourself. Its Python package (`langfuse`) is **not installed** here.

Each would be a new dependency, so add one in its own change, pin the version in `pyproject.toml` and `requirements.lock`, read its own documentation for what it sends and where, and try it with made-up conversations first. The shape that you built (a handler, spans with ids and parents, redaction at one door) is the part that you would keep.

**What to expect from a small local model.** `python main.py` serves the bot with `llama3.2` through Ollama, which is free and runs on your computer. A small model may skip a tool or answer in different words, and the trace shows what it did. A paid provider charges for every model call and for the tokens that a trace tells you about; a trace is how you would notice a loop of calls that costs money. The tests use only the scripted fake model.

## Check questions

```question
id: callback-and-span
prompt: What is a callback handler, what does one span of a trace hold, and how does a flat list of spans become a tree?
answer: A callback handler is an object whose methods LangChain calls when a step starts or ends, passed in the run's config. A span is one timed step with its name, start time, duration, status, input and output, its own run id and the run id of its parent. Putting each span under the span whose run id is its parent id rebuilds the tree.
explanation: >-
  LangChain gives every step a run id and tells the handler the id of the step that started it. Nothing else is needed to
  rebuild the nesting, so the file can be flat, written when each span ends, and still be read back as the question, the nodes
  of the graph, and the model and tool calls inside them.
```

```question
id: tool-error-status
prompt: A tool raises a ToolException and the tool node handles it. Which hook does LangChain call, and what must a recorder do to show the failure?
answer: It calls on_tool_end, not on_tool_error, with a ToolMessage whose status is "error". The recorder must check that status and record the span as an error.
explanation: >-
  The tool node turns the handled error into a message for the model, so from the callback's point of view the tool returned.
  A recorder that treats every on_tool_end as success shows a failed lookup as ok. An error that is not handled (a RuntimeError
  in the tool) does call on_tool_error.
```

```question
id: localhost
prompt: Why does the service listen on 127.0.0.1 and not 0.0.0.0, and what other limits does a service on your laptop still need?
answer: 127.0.0.1 is your own computer, so only programs on it can connect, while 0.0.0.0 accepts connections from every network that reaches the computer and this service has no login. It still needs a check that refuses a web page from another site (JSON only, and an Origin that is this computer), a limit on the body size, a time limit for each question, one lock per thread, errors that show no traceback, and redaction of secrets in traces and logs.
explanation: >-
  Binding to localhost is the cheapest protection, and it protects nothing against a program on the same computer (a web page in
  your browser is one) or a mistaken request, so the other limits stay. uvicorn has no setting for body size, so the app counts the bytes itself.
```

```question
id: redact-order
prompt: Why does redact_value redact text before it cuts it, and why is a redaction pattern not a guarantee?
answer: If it cut first, a secret that straddled the cut would be left as half a key that no pattern recognises, and half a secret would be written down. A pattern finds only the shapes it knows, so a name, an address or a secret of an unknown shape passes through, and it can also remove harmless text such as a long order number.
explanation: >-
  Redaction is a net with holes. It lowers the risk and does not remove it, which is why the lesson also keeps secrets out of
  questions and URLs, records only what it needs, and has one door through which every record is written.
```

```question
id: shared-saver-and-lock
prompt: Why does the service make one checkpointer and one graph when the app starts, and why does it need a lock for each thread id?
answer: A checkpointer made for each request would be empty, so the bot would forget the conversation after one question. Two simultaneous questions on one thread would both load the same history and the second save would overwrite the first, so a lock for each thread id makes them take turns.
explanation: >-
  The saver keeps conversations under thread ids, so it has to outlive a request. Without the lock, two simultaneous questions
  left a history with a message or an answer missing (human, human, ai or human, ai) and not human, ai, human, ai. The lock is only for one process.
```

## Hands-on

Open **Your code**. This lesson has one more file in the folder, `pytest.ini`, which makes pytest print each failure in a short form, leave out the list of failures at the end and leave out the captured output, so that the output of the unfinished starter stays short. Leave it as it is. In `main.py`, the settings (`HOST`, `PORT`, `TRACE_PATH`, `MAX_BODY_BYTES`, `MAX_MESSAGE_CHARS`, `THREAD_ID_PATTERN`, `REQUEST_TIMEOUT_SECONDS`, `RECURSION_LIMIT`, `MAX_CONNECTIONS`, `KEEP_ALIVE_SECONDS`, `SHUTDOWN_SECONDS`, `MAX_TRACE_TEXT`, `MAX_TRACE_ITEMS`, `MAX_TRACE_DEPTH`, `REDACTED`, `SECRET_KEY_WORDS`, `REDACTION_PATTERNS`, `RECORD_KEYS`), `make_model`, the shop (`ORDERS`, `order_status`, `return_check`, `make_tools`, `make_bot`), the classes (`ApiError`, `TraceFileError`, `SpanNode`, `TraceSummary`, `ChatRequest`, `ChatReply`, `ShopService`, `Run`, `ThreadLocks` apart from `hold`), `message_summary`, `fail_span`, the chain and error hooks and `on_tool_start` of the recorder, `summarise_trace`, `check_browser_request`, `read_chat_request`, `prepare_run`, `sse_event`, `error_response`, `log_unexpected`, the three endpoints, `http_error_handler`, `external_tracing_enabled` and `main` are written for you. Write twenty functions. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

Redaction (part 1):

- `redact_text(text)` replaces each secret shape with a label.
- `is_secret_key(key)` says whether a dictionary key names a secret.
- `redact_value(value)` makes any value safe and small.

Tracing (parts 1 and 2):

- `TraceWriter.write(record)` is the only way into the file, and redacts first.
- `TraceRecorder.start_span` and `TraceRecorder.end_span` open and close a span; `on_chat_model_start`, `on_llm_end` and `on_tool_end` are the hooks that carry content.
- `read_trace(path)`, `build_tree(records)` and `render_tree(nodes)` read the file back into a tree and draw it.

Serving (part 3):

- `parse_chat_request(data)` checks a request, and `read_body(request, limit)` reads a body without trusting its declared size.
- `ThreadLocks.hold(thread_id)` takes one thread's turn.
- `answer_chat(service, chat)` and `stream_events(service, chat)` run the graph for a question, answering and streaming, with the lock and the time limit.
- `guarded(endpoint)` turns every error into a safe JSON response.
- `create_app(model, trace_path)` builds the app, and `server_config(app, host, port)` makes the server settings and refuses a host that is not on this computer.

The tests use the scripted fake model, a folder of the test's own for traces and Starlette's in-memory test client, so they need no Ollama and no network, and none opens a port. They take a few seconds.

Then run it for real. Make sure Ollama is running and `ollama pull llama3.2` has finished (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/14/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and start the service:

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
- Ask with a made-up key and email address in the message. Open `traces.jsonl` in an editor and look for them. Then, in `TraceWriter.write`, write `record` in place of `redact_value(record)`, restart, ask again, look again, and run the tests to count the failures. Put it back.
- Send a bad request: `curl -i -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"thread_id": "a b", "message": "x"}'`, and a body over 4,096 bytes. Read the status lines and the JSON.
- Send what a web page could send. Without the header `Content-Type: application/json` (`curl -i -X POST http://127.0.0.1:8000/chat -H "Content-Type: text/plain" -d '{"thread_id": "a", "message": "x"}'`) the answer is `415`. With an `Origin` header (`-H "Origin: https://evil.example"`) it is `403`. Without one, as in the first curl commands, it works.
- Look at the trace file's mode with `ls -l traces.jsonl` (on Linux or macOS): it starts `-rw-------`.
- Ask for an order that does not exist (`ord-9999`). In the tree, find the `tool order_status` line and its `error=ToolError`. Then change `on_tool_end` to treat every result as `ok` and see which test fails.
- In `create_app`, change `debug=False` to `debug=True` and ask for a path that raises: the guard still catches the errors of endpoints, so make a route that does not use it (copy the debug test) to see the traceback arrive.
- Set `REQUEST_TIMEOUT_SECONDS` to `1` and ask something that takes a small model longer. Look for the 504, and then for `CancelledError` in the tree.
- In `server_config`, call it with `"0.0.0.0"` in a Python prompt and read the error. (Do not start a server there.)

## Recap and next

You made an agent observable and ran it as a service on your computer. A `TraceRecorder` callback handler writes one JSON line for each step of a run, with run ids, parent ids, timings, token usage when the model reports it, tool calls and errors, and you read the file back into a tree and a summary. Every record goes through one redaction door before it reaches the file, which replaces keys, emails, long numbers, tokens and passwords with labels, redacts before it cuts, and is a net with holes (the lesson lists them, and the false positives) that you still back with discipline. A thread id is a name and not a password, so a real service needs sign-in. You saw that LangChain swallows a handler's errors, and that a handled tool error arrives as a normal tool result. The service answers `POST /chat`, streams `POST /chat/stream` as server-sent events and says `GET /health`; it listens on localhost only, refuses a request from a web page on another site (JSON only, and an `Origin` that is this computer), writes its trace file for its owner only, limits the size of a body (including a chunked one), limits the time of a question, shares one checkpointer, gives each thread one lock, hides tracebacks and exception text from clients, and keeps secrets out of its logs. Nothing in the lesson sends data off your computer, and LangSmith, OpenTelemetry and Langfuse are named only as things you can add. **Next:** lesson 15 is the capstone: a support agent that combines retrieval, tools, memory and human approval.
