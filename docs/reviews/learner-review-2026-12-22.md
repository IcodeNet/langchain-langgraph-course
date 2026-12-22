# Learner review: 22 December 2026

**Reviewer:** an independent fresh-eyes reviewer that did not write the course. The review reads the course as a capable Python developer who is new to LangChain would read it.

**What was reviewed:** every lesson in `course/exercises/01` to `15` and the recap step `16`. For each one: the lesson text, the check questions and their answers, the hands-on instructions, the starter (`problem/`), the tests and the solution. The README and `AGENTS.md` were read too.

**Numbering.** This report uses the numbers that the course had when it was reviewed. Lesson 14, Observability and running it, is split in two (see finding 1 under "Larger problems"): lesson 14 is Observability and lesson 15 is Running it as a service, so the capstone that this report calls lesson 15 is lesson 16, and the recap that it calls step 16 is step 17. The file paths in the tables point to the current files.

**How claims were checked:** the pinned packages were installed from `requirements.lock` into a fresh virtual environment (Python 3.13), and the specific API claims were checked by running small scripts against them and by reading the library source in `site-packages`. Examples: the default recursion limit (10007), the order in which middleware hooks run, the `PIIMiddleware` output for each strategy, the `Command(resume=None)` error, the store's 10-item default for `search`, the error messages that the lessons quote, the fake-embedding scores that lessons 7 and 15 quote, and the `interrupt(..., response_schema=...)` signature. Nearly every claim matched the installed versions.

## Summary and verdict

**Verdict: ready to list once the fixes in this branch are merged. No blocking issues.**

The course is accurate and careful. Its "checked by running it" claims hold up: of the several dozen API facts that were checked against the installed packages, six statements were wrong: one check question (lesson 11), one hands-on hint that could not work as written (lesson 6), two cross-references (lessons 14 and 15), a recap example that did not match lesson 3 (step 16), and a test-time estimate (lesson 12). All six are fixed. Each lesson builds on the one before it, and terms are explained when they first appear. The capstone uses what lessons 1 to 14 taught, apart from two small LangGraph helpers that it explains where it uses them.

The weak points are about the difficulty curve, not about correctness. Lesson 14 asks for twenty functions and brings in web serving, HTTP, browser security and threads all at once. Lesson 6 introduces checkpointers and interrupts three lessons before they are taught in full. And because every test uses a fake model, nobody has yet measured how `llama3.2` does on the prompts, the structured output and the tool calls (see "Needs a real model").

**Counts:** 0 blocking, 7 should fix, 16 nice to have. 14 are fixed in this branch: 13 fully and 1 partly. The follow-up PR #39 fixes 4 more and adds to the partial fix in lesson 15.

### Test results

| Command | Result |
|---|---|
| `pytest` in each `solution/` folder, steps 01 to 15 | All pass: 8, 17, 29, 42, 63, 58, 79, 73, 67, 111, 69, 54, 95, 85 and 85 tests |
| `pytest` in each `problem/` folder | Every starter fails, as it should |
| `python -m pytest` at the root | 18 passed |
| `npm run setup` in `course/` | Passed: "Ready: 16 steps, every check passed" |
| `npm run validate` | Valid course: 16 steps, 78 check questions |
| `npm test` (engine acceptance) | "Acceptance passed: 16 steps, 30 variants, learner journey through engine ae16c90" |

Surprises:

- Some starters already pass a lot of tests: lesson 10 passes 58 of 111, lesson 15 passes 20 of 85 and lesson 11 passes 18 of 69. These tests cover code that is written for the learner, or LangGraph behaviour, so this is correct. But a learner may expect every test to fail at the start, and no lesson says that some will pass (see the lesson 10 table).
- The lesson 7 starter reports "35 errors" as well as 36 failures, because test fixtures call unfinished functions. A newcomer may read "error" as "my set-up is broken".
- Lesson 12's tests take about 30 to 38 seconds, not "about twenty". The lesson now says "about half a minute".

## Findings by lesson

The **Kind** column says what sort of problem it is: an *error* (something wrong), *clarity* (hard to follow) or *flow* (order or difficulty). **Severity** says how much it matters: *blocking* (stops a learner), *should fix* or *nice to have*. Line numbers are the line numbers after this branch's changes.

### Lesson 1: Set-up and the first model call

No issues found. The claims about `init_chat_model`, `.text` (a property in langchain-core 1.9.5) and the fake model match the installed packages.

### Lesson 2: Messages, prompts and streaming

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "Try changing `persona` in `main()`", but `main()` does not pass a persona, so there is nothing to change. It now says to pass `persona="pirate"` to `stream_answer`. | clarity | nice to have | yes | `course/exercises/02/README.md:153` |

The `KeyError` claim for a missing template variable was checked against the installed version.

### Lesson 3: Structured output

No errors. The claims about `with_structured_output` (the default ignores `method`, binds with `tool_choice="any"` and returns `None` when no tool is called) and `ChatOllama`'s default `json_schema` match the source. See "Needs a real model": with Ollama, structured output takes the JSON-schema path and not the tool-calling path that the fake tests.

### Lesson 4: Tools and tool calling

No issues found. `add.args`, the `ToolMessage` returned by `invoke(tool_call)`, the missing-docstring `ValueError` and the claim that `ChatOllama` ignores `tool_choice` all match the installed packages.

### Lesson 5: The first agent

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The starter uses `__tracebackhide__ = True` lines to keep the output short, and lessons 6 to 15 use a `pytest.ini` file instead. Two different methods for one purpose, a lesson apart. | flow | nice to have | no | `course/exercises/05/README.md:189` |

The recursion limit default (10007), the node names, the default `stream_mode` (`updates`) and the unknown-tool error text were all checked.

### Lesson 6: Middleware

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "Look at the audit log for the email. The model should have seen `[REDACTED_EMAIL]`." The audit log records only message counts, tool calls and tool results, so the email never shows there. The hint now prints the saved conversation from `get_state`, which does show `[REDACTED_EMAIL]` (checked). | error | should fix | yes | `course/exercises/06/README.md:240` |
| "`make_support_agent` builds the agent ... with all of these" suggests that the summariser is included. It is not: it comes in only through `extra_middleware`. | clarity | should fix | yes | `course/exercises/06/README.md:222` |
| The lesson is long (six hooks, five built-in middleware, then checkpointers, thread ids, interrupts and `Command(resume=...)`), and it brings in persistence and interrupts three and four lessons before lessons 9 and 10 teach them. | flow | nice to have | no | `course/exercises/06/README.md:111-144` |

The order in which hooks run, the node names, the `PIIMiddleware` output for each strategy, the limit messages, the summary prefix, the rejection message, the resume error without a checkpointer and the resume with nothing waiting were all checked by running them.

### Lesson 7: Retrieval and RAG

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The starter's output shows "35 errors" as well as failures (fixtures that call unfinished functions), and the lesson does not say why. The lesson now gives the counts of the first run and explains a fixture error. | clarity | nice to have | yes, in #39 | `course/exercises/07/README.md:162` |
| The lesson text uses the API's spelling "artifact" in prose, where the course's rule is British "artefact". It is the library's own term (`response_format="content_and_artifact"`, `message.artifact`), so this is a judgement call. | clarity | nice to have | no | `course/exercises/07/README.md:77` |

The fake-embedding scores that the hands-on relies on were checked: "Can I swap this for another one?" tops out at 0.104 (below `MIN_SCORE`), and "How do I send an item back?" finds `returns#1` at 0.37.

### Lesson 8: LangGraph basics

No issues found. Every listed trap was reproduced: a node that returns a list (`InvalidUpdateError`), `Annotated[int, max]` (`ValueError`), an unknown key silently ignored, a label that is not in the path map (`KeyError`), an unknown node name with no map (a warning only), a duplicate node and a graph with no edge from `START`.

### Lesson 9: Persistence and memory

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "In `chat`, pass the same thread id for every call." The thread ids are chosen in `main`'s `script`, not in `chat`. | clarity | nice to have | yes | `course/exercises/09/README.md:221` |

The store traps (a value that is not a dictionary, the full-stop and empty labels, the 10-item default, namespace prefixes) and the checkpointer errors were checked.

### Lesson 10: Human in the loop

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| 58 of the starter's 111 tests already pass, and the lesson does not say that some tests check code that is written for you. Lessons 10, 11 and 15 now give the counts of the first run and say why some tests pass. | clarity | nice to have | yes, in #39 | `course/exercises/10/README.md:190`, `11/README.md:164`, `16/README.md:193` |

The "before, before, after" replay, the `UnboundLocalError` for `Command(resume=None)`, the error outside a runnable context, the static breakpoint and the `response_schema` parameter were all checked.

### Lesson 11: Multi-agent graphs

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The check question `shared-keys` said that the subgraph "receives order_id only". A subgraph added as a node receives every key in both schemas, so it also receives `order_report` (and the lesson's own `start_input` sets it to `""`). This was checked by running it. The option and the answer now say "order_id and order_report". | error | should fix | yes | `course/exercises/11/README.md:90,93` |
| "A sentence goes to `escalate`, because `parse_choice` reads only the first word." A sentence whose first word is `orders` goes to `orders`. It now says "unless its first word is one of the three". | clarity | nice to have | yes | `course/exercises/11/README.md:72` |

### Lesson 12: MCP tools in agents

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "They take about twenty seconds in all." They took 31 to 38 seconds here. | error | nice to have | yes | `course/exercises/12/README.md:163` |
| The cancel exercise asks about `ord-1002`, then says "Order `ord-1001` was delivered" with no instruction to try it. | clarity | nice to have | yes | `course/exercises/12/README.md:180` |

The `describe_tool` one-liner in the hands-on was run and prints the three tools.

### Lesson 13: Testing and evaluation

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The hands-on opens with a list of about 40 names that are "written for you" in one paragraph. That is hard to scan. A bullet list grouped by purpose would read better. | clarity | nice to have | no | `course/exercises/13/README.md:164` |

### Lesson 14: Observability and running it

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "such as the SQLite or Postgres ones that lesson 9 names". Lesson 9 names only Postgres. | error | should fix | yes | `course/exercises/15/README.md` (Running it as a service) |
| `handle_tool_error=True` was credited to lesson 13. It is taught in lesson 5. | clarity | nice to have | yes | `course/exercises/14/README.md:75` |
| This is the biggest jump in the course: 20 functions to write, and Starlette, ASGI, uvicorn, HTTP status codes, server-sent events, CORS preflight, file modes, threads and locks all at once, none of them taught before. It is also the longest lesson (277 lines). | flow | should fix | yes, split into two lessons | `course/exercises/14/README.md`, `course/exercises/15/README.md` |
| The `curl` commands quote JSON with single quotes, which does not work in Windows `cmd` or PowerShell. The lesson mentions `curl.exe` but not the quoting. It now gives `Invoke-RestMethod` forms, and `curl.exe` with the body read from a file. | clarity | nice to have | yes, in #39 | `course/exercises/15/README.md` (Running it as a service) |

### Lesson 15: Capstone

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| "Nothing here is new in kind", but `ToolNode` and `InjectedState` are used for the first time here (no earlier lesson mentions them). Part 2 explains both, so the text now names them as the two new helpers, and #39 explains each in plain English with a documentation link. Teaching them in an earlier lesson would remove the exception. | flow | should fix | partly, more in #39 | `course/exercises/16/README.md:7,58-62` |
| `ToolNode(..., handle_tool_errors=True)` was credited to "lessons 4 and 13", which never use `ToolNode`. It now points at the `tools` node of `create_agent` and `handle_tool_error=True` (lessons 5 and 13). | error | nice to have | yes | `course/exercises/16/README.md:60` |

The claims about `BagOfWordsEmbeddings` scores (0.20 and 0.52, and nothing for the colour question) and the step count of a looping run (15) were checked.

### Step 16: Recap

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The recap of step 1.3 says that code needs fields "such as an order id and a reason". Lesson 3's schema is category, priority and summary. | error | should fix | yes | `course/exercises/17/README.md:23` |

### README

| Issue | Kind | Severity | Fixed | File and line |
|---|---|---|---|---|
| The README says that the fake chat model is "in `tests/fakes.py`". That file only re-exports it from `src/course_support/fakes.py`. | clarity | nice to have | yes | `README.md:97` |
| "Run it locally" says that `npm run doctor` checks Python and Ollama. The command table says that it checks Node.js and npm, and that `npm run doctor:python` checks Python and Ollama. Both places, and lesson 1, now describe what the commands do. | clarity | nice to have | yes, in #39 | `README.md:48-51,91-92`, `course/exercises/01/README.md:131` |

## Larger problems not fixed, with a suggested fix

1. **Lesson 14 is too big for one step.** (Fixed: lesson 14 is split into lesson 14, Observability, with twelve functions to write, and lesson 15, Running it as a service, with eight. Lesson 15's `main.py` holds lesson 14's tracing code, written for you.) Split it in two: 14a, tracing (callbacks, spans, redaction, reading the tree), and 14b, serving (Starlette, limits, locks, errors). Or keep one step and make most of the serving code written for the learner, leaving `parse_chat_request`, `ThreadLocks.hold`, `answer_chat` and `guarded` as the exercise. Each new web term (status code, header, preflight) deserves one line of explanation in a short glossary at the top.
2. **Lesson 6 runs ahead of lessons 9 and 10.** Keep the human-approval middleware, but move most of the interrupt detail (the rules for `__interrupt__`, resume and resuming with nothing waiting) to a short "you will meet this properly in lesson 10" note, or move the approval part of lesson 6 after lesson 10.
3. **`ToolNode` and `InjectedState` appear first in the capstone.** Add a paragraph and a test to lesson 8 or 11 that uses `ToolNode`, and one to lesson 13 that injects state into a tool, so that the capstone is purely an assembly.
4. **Starters that pass many tests.** (Fixed in #39 for lessons 7, 10, 11 and 15. Lesson 13's starter passes 26 of 95 tests and does not say so yet. Lessons 14 and 15 give the counts of their first run: 7 of 44 and 7 of 48.) Add one sentence to lessons 10, 11 and 15 (and wherever more than a few starter tests pass): "Some tests already pass: they check code that is written for you." Do the same for the fixture "errors" in lesson 7.
5. **No real-model evidence.** The course never records a run with `llama3.2`. Before listing, run `python main.py` in lessons 3, 4, 5, 7, 8, 11, 13 and 15 (and `python main.py eval` in 15) on a laptop with Ollama, and record the pass rates and the failures in a review. Retune `MIN_SCORE` for `nomic-embed-text` in lessons 7 and 15, or say plainly what value the learner should expect.
6. **Windows commands.** (Lesson 14 is fixed in #39. The lesson 12 one-liner is still unchecked on PowerShell.) Give `curl.exe` examples with escaped double quotes (lesson 14), and check the `python -c "..."` one-liner in lesson 12 on PowerShell.
7. **The two "doctor" commands.** (Fixed in #39.) Make the README say once, consistently, which command checks what.

## Needs a real model

The tests use scripted fakes, so they cannot show what a small local model does. These are the places where a real model such as `llama3.2` is likely to behave differently from the script. Each one should be tried by hand before the course is listed.

| Lesson | Where | What may go wrong with a real model |
|---|---|---|
| 3 | `extract_ticket` with `ChatOllama` | `ChatOllama` defaults to the `json_schema` method, not tool calling, so a real run takes a different code path from the tests. A bad answer arrives as `OutputParserException` and never as `None`. The retry catches both, but the `None` branch is never exercised against Ollama. The 80-character `summary` limit is easy for a small model to break. |
| 4 | `run_tool_loop` | `llama3.2` may skip the tool, change the case of a SKU (`mug-01`), or ask for `price_for` again after it has the answer. The lesson says to expect this, but the four-step limit may be reached on a two-tool question. |
| 5 | `create_agent` with two tools | The same tool-calling weaknesses. `max_tool_rounds=4` may not be enough when the model repeats a call, which turns into `AgentStepLimitError`. |
| 6 | `HumanInTheLoopMiddleware`, `cap_order_size` | The approval step fires only if the model calls `place_order` with sensible arguments. A small model may answer "I've placed your order" without calling the tool. `SummarizationMiddleware` relies on the model to write a good summary. |
| 7 | `RAG_SYSTEM_PROMPT`, `AGENT_SYSTEM_PROMPT`, `MIN_SCORE` | Citing in `[source]` brackets after every fact is an instruction that small models follow unevenly, so `unknown_citations` may fire often. The agent may skip `search_help_centre`, which turns into a refusal. `MIN_SCORE = 0.15` is tuned for the fake embeddings, and `nomic-embed-text` scores unrelated text much higher, so nearly nothing may be refused until it is retuned. |
| 8 | `DRAFT_SYSTEM_PROMPT` | "Keep the whole answer under 120 characters" is a length rule that small models often break, so the loop may give up more often than not. |
| 9 | `system_prompt_for` | The model has to use the "What you know about this customer" line. A small model may ignore it, or say that it does not know a name that it was given. |
| 10 | `SUMMARY_PROMPT` | "One short sentence" may come back as a paragraph. The person still sees the facts, so this is harmless. |
| 11 | `SUPERVISOR_PROMPT`, `parse_choice` | "Reply with one word only" is the riskiest prompt in the course for a small model. Any sentence that does not start with the word goes to `escalate`, so many real questions may end with a person. |
| 12 | MCP tools, `SYSTEM_PROMPT` | The model chooses tools only from the server's descriptions. With `cancel_order` allowed, a small model may call it on a vague request. |
| 13 | `OFF_TOPIC_ANSWER` with `expect_exact`, `JUDGE_PROMPT`, `expect_contains` | The off-topic case needs the exact sentence word for word, which a small model rarely produces. The judge must reply with exactly "Score: N", and any extra words raise `JudgeError` and stop the run. Phrase checks such as "12 days ago" and "can be returned" fail on paraphrases. |
| 14 | `REQUEST_TIMEOUT_SECONDS = 30`, streaming | The first call after Ollama starts loads the model, which can take longer than 30 seconds on a slow laptop or in a codespace, so the first question may get a 504. `stream_mode="messages"` with `ChatOllama` is not covered by any test. |
| 15 | `issue_refund`, `GOLDEN_CASES`, `SYSTEM_PROMPT` | The model must turn "£19.99" into `amount_pence=1999` itself. A small model may send `19.99`, `"1999"` or `1999.0`, and the strict check refuses all three, so the `small-refund` case may never pass. That case's trajectory is strict (`return_check`, then `issue_refund`), so a model that calls `order_status` first fails it. "could not find" (the `unknown-order` case) and "help" (the `greeting` case) are exact phrases that a real model may word differently. Citing a `[source]` after policy answers is the same weak instruction as in lesson 7. With all of this, the 0.8 bar and the per-case floor may be out of reach with `llama3.2`. |
