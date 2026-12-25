# Observability

## Concept

So far the shop support bot has run inside a test or a terminal, where you can watch it. A bot that other programs talk to is different: it runs when nobody is looking, and when a customer says "it gave me a strange answer", you have to find out what happened after the fact. This lesson makes the bot **observable**. Lesson 15 then runs the same bot as a small web service on your own computer, and writes a trace of every question with the code that you write here.

**Observability** means being able to find out what a program did from the records that it leaves behind, without running it again. For an agent the useful record is a **trace**: the story of one question, step by step. Each step is a **span**: one timed piece of work, such as "the model was called", "the `order_status` tool ran" or "the graph's `tools` node ran". A span has a name, a start time, a duration, a status (worked or failed), the input and output that matter, and, for a model call, how many tokens it used. Every span has a **run id**, a unique label that LangChain gives each step, and the id of its **parent**, the step that started it. Those two ids are enough to turn a flat list of spans back into a tree: the whole question at the top, the nodes of the graph under it, and the model calls and tool calls under the nodes.

LangChain lets you listen to every step through a **callback**: an object whose methods LangChain calls when something happens, such as `on_chat_model_start` when a model call begins and `on_tool_end` when a tool finishes. A class that inherits from `BaseCallbackHandler` is a **callback handler**. You hand it to a run in the run's config, `{"callbacks": [handler]}`, and LangChain calls it for the whole run, including the steps inside the graph. This lesson builds a handler, `TraceRecorder`, that writes one **JSON line** for every finished span. JSON lines is a file format with one JSON object on each line, which a program can append to cheaply and read back one line at a time.

The tracing here is on your own computer and free: a file, written by a small piece of Python. The lesson ends by naming bigger tools that you can add later.

A trace holds what customers type, what tools return and what errors say, so much of this lesson is about keeping **secrets** (passwords, keys, tokens, and personal data such as an email address) out of it. **Redaction** is replacing such text with a label before it is written down: `sam@example.com` becomes `[redacted: email address]`.

```text
ONE QUESTION, FROM THE BOT TO THE TRACE FILE

 python main.py "Where is order ord-1002?"
        │
        ▼
   ask(...) ──► the graph (the agent of lesson 5, with its two tools)
                   │
   callbacks: the same run id for every step
                   ▼
            TraceRecorder  ──►  redact  ──►  traces.jsonl
                                                │
              python main.py show:  read_trace ► build_tree ► render_tree
                                                ▼
                                   chain LangGraph 14.0 ms ok
                                     chain tools 2.3 ms ok
                                       tool order_status 0.7 ms ok
```

## Theory

**What was checked.** Everything below was checked by running it against the installed packages: `langchain` 1.7.1, `langgraph` 1.3.5, `langchain-core` 1.9.6 and `langsmith` 0.18.2. `langsmith` is installed because `langchain-core` needs it. Nothing was added for this lesson.

### Part 1: what a callback handler is told

You write a handler by inheriting from `BaseCallbackHandler` (from `langchain_core.callbacks`) and writing the methods for the events that you care about. These are the ones that this lesson uses, with the arguments that LangChain passes (read from `langchain_core.callbacks.base`, and each one printed from a real run of the bot):

| Hook | Called when | What it gets |
|---|---|---|
| `on_chain_start` / `on_chain_end` / `on_chain_error` | the whole graph, and each node of it, starts, ends or fails | `run_id`, `parent_run_id`, `metadata`, and the step's name in `kwargs["name"]` (`LangGraph` for the graph, `model` and `tools` for the nodes of the agent) |
| `on_chat_model_start` | a chat model is about to be called | `messages` (a list of lists of messages), `run_id`, `parent_run_id`, and `kwargs["invocation_params"]`, which holds the model's own type name |
| `on_llm_end` / `on_llm_error` | the model answered, or failed | the `LLMResult`, whose `generations[0][0].message` is the reply |
| `on_tool_start` / `on_tool_end` / `on_tool_error` | a tool is called, returns, or raises | `serialized["name"]`, `inputs` (the arguments as a dictionary), and the output |

`run_id` and `parent_run_id` are the two ids of a span. In a real run of the bot the graph's own step has no parent, each node's parent is the graph, and each model call and tool call has a node as its parent. `metadata` holds the `thread_id` of the conversation, so every span can say which conversation it belongs to.

**Where the run id comes from.** LangChain makes a run id for every step. For the outermost step you can choose it: put `"run_id": some_uuid` in the config and the graph's own span has exactly that id (checked by running it). `ask` in `main.py` (written for you) does this, so the **trace id** that it prints is the run id of the top span, and `traces.jsonl` can be searched for it. Lesson 15 does the same for every question that the service answers.

**Token usage.** A model that reports how many tokens it read and wrote puts them in `AIMessage.usage_metadata`, a dictionary of `input_tokens`, `output_tokens` and `total_tokens` (a token is a small piece of text that a model reads or writes, as in lesson 1). `ChatOllama` fills it from the counts that Ollama returns (`prompt_eval_count` and `eval_count`, in the installed `langchain_ollama` source). The scripted fake model of this course reports nothing, so a test that wants usage gives its scripted reply a `usage_metadata`. A trace therefore says `None` for a model call that reported nothing, and `summarise_trace` counts those calls, because a token total that leaves some calls out is a lower bound and not the true cost.

**Traps with callbacks, each seen by running it.**

- **A bug in a hook does not stop the run.** LangChain catches an error that a handler raises, logs a warning (`Error in TraceRecorder.on_chain_start callback: ...`) and carries on. A handler with a mistake in every hook (a hook that took an argument called `name` twice) still let the bot answer. That is right for production (tracing must never break answers) and it hides your bugs: the symptom is an empty or short trace file and one line in the log. The tests of this lesson therefore watch LangChain's log for hook failures (`watching_hooks` in `test_main.py`).
- **`raise_error = True` does not help with `NotImplementedError`.** The handler setting `raise_error` makes LangChain re-raise a hook's error. A hook that raises `NotImplementedError` is not re-raised even then, because LangChain reads that error as "this handler has no such hook". That is why an unfinished starter shows up as a hook-failure message and not as a crash.
- **A tool error that the tool node handles looks like a success.** The two shop tools use `handle_tool_error=True` (lessons 5 and 13), so a `ToolException` is turned into a `ToolMessage` with `status="error"` and the model is told. `on_tool_error` is not called: `on_tool_end` is, with that message. A recorder that treats every `on_tool_end` as success shows a failed lookup as `ok`. `on_tool_end` checks the status. An error that is not a `ToolException` (a `RuntimeError` inside the tool) does call `on_tool_error`, and then the graph raises.
- **A sync handler runs on another thread when the graph runs async.** With `graph.ainvoke`, the hooks of a plain (not `async def`) handler ran on a worker thread (its name was `asyncio_0`) and not on the thread of the event loop. So two runs at once can write at the same time (the service of lesson 15 runs many), and `TraceWriter` takes a lock. (An **event loop** is the part of Python that runs async code. A **thread** is one line of execution inside a program; several can run at once. A **lock** lets one thread or task at a time into a piece of code.) For a handler that must wait for the network, LangChain has an async version, `AsyncCallbackHandler`; a file append is quick enough for the plain one.
- **A cancelled run is still reported.** When a question runs out of time (lesson 15 gives each question a time limit), `on_llm_error` and then `on_chain_error` (for the node and for the graph) are called with `CancelledError` (the error that stops a cancelled async task), so the trace shows where the time went. `fail_span` stores it like any other error.

**What a span records, and what it does not.** `TraceRecorder` follows one rule: record what you need to find a fault, and nothing else. The graph and its nodes record only a name, a time and a status. The state of the graph holds the whole conversation, and copying it into every span would make a large file and a large risk. A model call records how many messages it was sent and the last one (the question that it was just asked), and its reply and tool calls. A tool call records its arguments and its result. An error records its type and its message, never a traceback, which holds file paths and lines of code.

**Redaction: the only way into the file.** A trace holds what customers type, what tools return and what errors say, and all three can hold secrets. A key pasted into a chat, an email address in a question, a database password inside an error message: each ends up in the trace unless something removes it. The rule of the lesson is **redact by default, at one door**: every record goes through `redact_value` inside `TraceWriter.write`, and there is no setting that switches it off and no second way to write to the file. If you need raw text to debug one problem, do it deliberately, on your own computer, in code that you remove after. `redact_value`:

- replaces the **value** of any dictionary key that names a secret (`api_key`, `apiKey`, `x-api-key`, `Authorization`, `accessToken`, `password`) with `[redacted]`, without reading it. The key is split into words first, so `input_tokens` (a number that you want to keep) is not mistaken for `token`;
- runs `redact_text` on all text: it replaces each match of a pattern with `[redacted: <what it was>]`. The patterns find an email address, a run of ten or more digits (a phone or card number), a key with a well-known start (`sk-`, `pk-`, `ghp_`, `gho_`, `ghs_`, `github_pat_`, `glpat-`, Slack's `xox`, `AKIA` and `AIza`), a `Bearer` token, an `Authorization: Basic` login, a JSON web token (the three-part `eyJ...` text that carries a login), settings written as text (`password=...`, `token: ...`, `"password": "..."` in JSON text, and `password is ...`), and the password in `https://user:pass@host`. A whole number is checked too: `redact_value` turns a number of ten or more digits, such as a card number sent as a JSON number, into `[redacted: long number]`, and leaves a short one as the number;
- keeps the ids of the trace itself. A run id is a **UUID**, a label of 32 hexadecimal digits in groups (`94857231-9126-4bc7-8a3e-0123456789ab`), and about 1 in 85 of them starts with two groups made only of digits, which the pattern for long numbers would cut up (`[redacted: long number]-4bc7-...`). Then the trace id that `ask` prints would not be in the file, and "search the file for the trace id" would fail for those questions. So a value under the key `run_id`, `parent_run_id` or `trace_id` is kept as it is when it is exactly a UUID. A UUID has only the digits 0 to 9 and the letters a to f, so it cannot hold a secret. Any other value under those keys, and a UUID under any other key, is redacted like all text;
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

**Testing it with no model and no network.** The tests use the scripted fake model and a folder of their own for the trace file. An automatic fixture makes `socket.bind` and `socket.connect` fail, so a test that tried to use the network would fail, and another fixture switches LangSmith tracing off (below). `watching_hooks` fails a test when LangChain logs that a hook failed (see the traps above). Each test has a time limit of 20 seconds. On Linux and macOS an alarm interrupts a test that hangs, where it hangs, and fails it with a message. Windows has no such alarm, so there a test is failed only after it returns, and for a test that never returns (or hangs where an alarm cannot reach) a separate timer ends the whole run, with a traceback of every thread, after 60 seconds.

**Not sending traces anywhere.** Nothing in this lesson sends data to another computer: the trace is a file in the lesson's folder. One thing in the installed packages deserves a warning. `langsmith` is installed, and in the installed source `langsmith.utils.tracing_is_enabled()` is true when an environment variable such as `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is set to `true`. Whether anything is then sent depends on settings that this course never makes (a key and a destination), but the check is easy, so `main()` refuses to start when it is on, and the tests switch it off. Your own redaction would not apply to traces that another tool made.

**Next steps that you can add.** None of these is used in this course. What is said here is only what the installed packages show.

- **LangSmith.** Its Python client, `langsmith`, is installed (as above), and the switch described above is how LangChain would use it. The course does not use it.
- **OpenTelemetry.** Its Python packages (`opentelemetry`) are **not installed** here.
- **Langfuse**, including a copy that you run yourself. Its Python package (`langfuse`) is **not installed** here.

Each would be a new dependency, so add one in its own change, pin the version in `pyproject.toml` and `requirements.lock`, read its own documentation for what it sends and where, and try it with made-up conversations first. The shape that you built (a handler, spans with ids and parents, redaction at one door) is the part that you would keep.

**What to expect from a small local model.** `python main.py "..."` asks the bot with `llama3.2` through Ollama, which is free and runs on your computer. A small model may skip a tool or answer in different words, and the trace shows what it did. A paid provider charges for every model call and for the tokens that a trace tells you about; a trace is how you would notice a loop of calls that costs money. The tests use only the scripted fake model.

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
id: redact-order
prompt: Why does redact_value redact text before it cuts it, and why is a redaction pattern not a guarantee?
answer: If it cut first, a secret that straddled the cut would be left as half a key that no pattern recognises, and half a secret would be written down. A pattern finds only the shapes it knows, so a name, an address or a secret of an unknown shape passes through, and it can also remove harmless text such as a long order number.
explanation: >-
  Redaction is a net with holes. It lowers the risk and does not remove it, which is why the lesson also keeps secrets out of
  questions and URLs, records only what it needs, and has one door through which every record is written.
```

```question
id: one-door
prompt: Why does every record reach the trace file through TraceWriter.write, and why is the file made with mode 0600?
answer: TraceWriter.write is the one door, and it runs redact_value on every record, so no record can reach the file without being redacted and there is no switch that turns redaction off. Mode 0600 lets only the file's owner read and write it, so the other users of the computer cannot read what customers typed. It is a second layer, not a replacement for redaction.
explanation: >-
  A rule that holds only when every caller remembers it fails the first time one forgets. Putting redaction inside the one method that
  writes makes it impossible to skip. The file mode protects what redaction misses, because redaction is a net with holes.
```

```question
id: trace-id-is-run-id
prompt: How does ask make sure that the trace id it prints can be found in traces.jsonl?
answer: It makes a UUID, passes it to the run as "run_id" in the config and gives the same id to the TraceRecorder as the trace id. LangChain gives the outermost step exactly that run id, so the top span's run_id and every record's trace_id are the printed id.
explanation: >-
  LangChain makes a run id for every step, and for the outermost one you may choose it. Choosing it and using it as the trace id joins
  the answer to its records. redact_value keeps a value of the shape of a UUID under the id keys, so the id is not cut up as a long number.
```

## Hands-on

Open **Your code**. This lesson has one more file in the folder, `pytest.ini`, which makes pytest print each failure in a short form, leave out the list of failures at the end and leave out the captured output, so that the output of the unfinished starter stays short. Leave it as it is. In `main.py`, the settings (`MODEL_NAME`, `TRACE_PATH`, `RECURSION_LIMIT`, `MAX_TRACE_TEXT`, `MAX_TRACE_ITEMS`, `MAX_TRACE_DEPTH`, `REDACTED`, `ID_KEYS`, `UUID_SHAPE`, `SECRET_KEY_WORDS`, `REDACTION_PATTERNS`, `RECORD_KEYS`), `make_model`, the shop (`ORDERS`, `order_status`, `return_check`, `make_tools`, `make_bot`), the classes (`TraceFileError`, `SpanNode`, `TraceSummary`), `message_summary`, `fail_span`, the chain and error hooks and `on_tool_start` of the recorder, `summarise_trace`, `external_tracing_enabled`, `ask` and `main` are written for you. Write twelve functions. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

Redaction (part 1):

- `redact_text(text)` replaces each secret shape with a label.
- `is_secret_key(key)` says whether a dictionary key names a secret.
- `redact_value(value)` makes any value safe and small.

Tracing (parts 1 and 2):

- `TraceWriter.write(record)` is the only way into the file, and redacts first.
- `TraceRecorder.start_span` and `TraceRecorder.end_span` open and close a span; `on_chat_model_start`, `on_llm_end` and `on_tool_end` are the hooks that carry content.
- `read_trace(path)`, `build_tree(records)` and `render_tree(nodes)` read the file back into a tree and draw it.

The tests use the scripted fake model and a folder of the test's own for traces, so they need no Ollama and no network. They take a few seconds.

When you first run the tests on the starter, 7 of the 44 pass and 37 fail. That is expected, and nothing is broken. The 7 that pass check code that is written for you (the settings, `make_model`, `message_summary`, `summarise_trace`, the LangSmith check and the shop's tools) and the fixture that keeps the tests off the network, so they need none of your functions. The 37 that fail are the ones that your twelve functions make pass. Many of them fail with `A callback hook failed: NotImplementedError ...`: that is LangChain reporting that a hook of your unfinished recorder raised (see the traps in Part 1).

Then run it for real. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/14/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and ask the bot a question:

```sh
python main.py "Where is order ord-1002?"
python main.py show
```

The first command prints the answer and its trace id, and adds the trace of the question to `traces.jsonl`. The second prints the trace tree of every question in that file. The double quotes work the same way in the Command Prompt and in PowerShell on Windows.

Try these:

- Ask a question with a made-up key and email address in it (`python main.py "My key is sk-test0000000000000000 and my email is sam@example.com. Where is ord-1001?"`). Open `traces.jsonl` in an editor and look for them. Then, in `TraceWriter.write`, write `record` in place of `redact_value(record)`, ask again, look again, and run the tests to count the failures. Put it back.
- Look at the trace file's mode with `ls -l traces.jsonl` (on Linux or macOS): it starts `-rw-------`.
- Ask for an order that does not exist (`ord-9999`). In the tree, find the `tool order_status` line and its `error=ToolError`. Then change `on_tool_end` to treat every result as `ok` and see which test fails.
- Search `traces.jsonl` for the trace id that `ask` printed. Every record of that question carries it, and the top record's `run_id` is the same id.

## Recap and next

You made an agent observable. A `TraceRecorder` callback handler writes one JSON line for each step of a run, with run ids, parent ids, timings, token usage when the model reports it, tool calls and errors, and you read the file back into a tree and a summary. Every record goes through one redaction door before it reaches the file, which replaces keys, emails, long numbers, tokens and passwords with labels, redacts before it cuts, and is a net with holes (the lesson lists them, and the false positives) that you still back with discipline. The file is made for its owner only. You saw that LangChain swallows a handler's errors, and that a handled tool error arrives as a normal tool result. Nothing in the lesson sends data off your computer, and LangSmith, OpenTelemetry and Langfuse are named only as things you can add. **Next:** lesson 15 runs the same bot as a web service on your own computer, with limits, streaming and safe errors, and writes a trace of every question with the recorder of this lesson.
