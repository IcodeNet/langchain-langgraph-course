# Capstone

## Concept

You have built the parts of a support bot one at a time. This lesson, the **capstone** (the last piece of a course, which puts the earlier pieces together in one finished thing), builds the whole bot for the shop: **one graph** that answers questions about the shop's policies from its documents, looks up orders with tools, remembers customers between conversations, pauses for a person before it pays a large refund, stops itself when it goes round in circles, is scored against a small list of questions, and writes a trace that holds no secrets.

Nothing here is new in kind, apart from two small LangGraph helpers that Part 2 explains, `ToolNode` and `InjectedState`. Each skill comes from an earlier lesson, copied into this lesson's `main.py` in a simpler form, because a lesson never imports another lesson. What is new is how the parts fit, and the **seams**: the places where one part hands work to another, where most real faults hide. A refund tool that is safe on its own is not safe if the graph can reach it without the approval step. A memory that is correct for one customer is not correct if two customers can share a conversation by choosing the same name. So most of the lesson is about those joins, and every one of them has a test.

| Skill | Lesson | Where it is in this one |
|---|---|---|
| Answer from documents (RAG, retrieval-augmented generation: look up the passages that match, then answer from them) | 7 | the `search_policy` tool, `retrieve` |
| Tools the model can call | 4 and 5 | `order_status`, `return_check` and `issue_refund` |
| A graph with state, nodes and edges | 8 | `build_support_graph` |
| Memory across conversations (a store) and inside one (a checkpointer) | 9 | `remember_node`, the facts in the system prompt |
| A person approves before a risky step (`interrupt`) | 10 | the `refund` node |
| A hop limit that ends a loop, and a recursion limit | 11 | `MAX_STEPS`, `RECURSION_LIMIT` |
| Scoring against a golden set, with a trajectory check | 13 | `GOLDEN_CASES`, `evaluate` |
| A redacted trace | 14 | `TraceRecorder`, `TraceWriter` |

```text
ONE QUESTION THROUGH THE SUPPORT GRAPH

 ask(customer, conversation, question)
   thread = "customer/conversation"      the run id is also the trace id      recursion limit 25
        │
        ▼
    remember ──────► agent ◄───────────────────────────────────────────┐
    (saves the        the model, with four tools; the system           │
     customer's       prompt holds what the shop knows                 │
     facts)           about this customer                              │
                        │                                              │
                        ├─ a plain answer ──────────────────────────► END
                        ├─ search_policy, order_status, return_check ─► tools ────────┤
                        ├─ issue_refund ─► refund ─┬─ £50 or less ─► pay ─────────────┤
                        │                          └─ over £50 ─► PAUSE for a person ─┘
                        │                                          approve, edit or reject
                        └─ 6 model calls used, or an empty reply ──► escalate ──────► END
```

The `agent` node has no edges out. It returns a `Command` (lesson 11), which names the node that runs next and says what to add to the state, and `route_after_agent` picks that node from the model's reply. Every other node goes back to `agent` by a plain edge, except `escalate`, which ends the run.

## Theory

**What was checked.** Everything below was checked by running it against the installed packages: `langchain` 1.7.1, `langgraph` 1.3.5, `langchain-core` 1.9.6, `langchain-ollama` 1.2.0 and `pydantic` 2.14.4. Nothing was added to `requirements.lock` for this lesson. The tests run on Python 3.11 and 3.13.

### Part 1: policy questions (lesson 7)

`build_policy_store` turns the four policy documents into an `InMemoryVectorStore` with one `embed_documents` call. An **embedding** is a list of numbers that stands for the meaning of a text, and the store finds the documents whose numbers are closest to a question's. Lesson 7 splits long documents into chunks. These four are one short paragraph each, so each is kept whole.

`retrieve` asks the store for the `TOP_K` (2) closest documents and keeps only those whose **similarity score** (how close two embeddings are, from 0 to 1 here) is at least `MIN_SCORE` (0.15). A question that matches nothing gets an empty list, and the search tool then returns `REFUSAL` and does not guess. The tests use `BagOfWordsEmbeddings`, which counts words and does not understand meaning. With it, the question "What is your returns policy?" finds the returns document at a score of 0.20, "Do you give support by phone?" finds the contact document at 0.52, and "Can I swap it for another colour?" finds nothing at all, because it shares no word with any document. A real embedding model such as `nomic-embed-text` places that question near the returns policy, and its scores need their own `MIN_SCORE`: print them and choose it, as lesson 7 shows.

Retrieved text is **untrusted**: a document may contain a sentence that looks like an instruction. The system prompt tells the model that passages and tool results are data, and the graph gives the model no tool that can do harm on the strength of a passage alone: the only tool that moves money goes through the approval step below.

### Part 2: orders, and who may see what

Two tools look up orders, `order_status` and `return_check`. Each order has an **owner**, the customer who bought it. **Authorisation** is deciding what a given customer may see or do (it is a different job from **authentication**, which is finding out who the customer is; this lesson trusts the customer id that the program passes in, and a real service signs the customer in, see the end of the lesson). The tools must not show customer A's order to customer B.

The model must not decide whose order to look up, so the customer id does not come from the model. That is the job of the first new helper. **`InjectedState`** (from `langgraph.prebuilt`) is a marker that you put on a tool argument with `Annotated`, the same way that lesson 8 puts a reducer on a state key. It means "do not ask the model for this argument: take it from the graph's state when the tool runs". `InjectedState("customer_id")` takes the one key `customer_id`; `InjectedState` with no key passes the whole state. A tool argument marked `Annotated[str, InjectedState("customer_id")]` is therefore **injected**: LangGraph fills it in from the graph's state, and it is left out of the schema that the model sees. The node that does the filling in is `ToolNode`, below. Checked by running it: the schema of `order_status` has one property, `order_id`; and when a scripted model called the tool with an extra `customer_id` of another customer, the tool still ran as the customer of the run and answered `Could not find order 'ord-2001'.` An order that belongs to someone else gives exactly the same answer as an order that does not exist, so a customer cannot find out which order ids exist by trying them.

The second new helper is **`ToolNode`** (also from `langgraph.prebuilt`), LangGraph's ready-made node that runs tool calls. You give it a list of tools and add it to a graph like any other node. When it runs, it reads the last message in the state's `messages`, runs each tool call in that message, fills in the injected arguments from the state, and returns one `ToolMessage` for each call. It is the same node that `create_agent` builds for its `tools` step in lesson 5; here it sits in a graph of your own, so that a refund can take a different path through the approval step. `ToolNode([...], handle_tool_errors=True)` turns a `ToolException` into a `ToolMessage` with the status `error`, so the model is told ("Could not find order") and the run carries on, as the `tools` node of `create_agent` does for a tool built with `handle_tool_error=True` (lessons 5 and 13).

Read more: [Tools](https://docs.langchain.com/oss/python/langchain/tools) in the LangChain documentation. The full description of each helper is also in its docstring, the documentation written inside the package: in the course's virtual environment, run `python -m pydoc langgraph.prebuilt.ToolNode` or `python -m pydoc langgraph.prebuilt.InjectedState`.

### Part 3: memory (lesson 9)

The graph has two memories, and they answer different questions. The **checkpointer** (`InMemorySaver`) saves each conversation under its **thread id**, so a customer's second message in the same conversation sees the first. The **store** (`InMemoryStore`) holds **facts** about a customer, filed under a **namespace** (a tuple of labels, like the folders of a path) `("customers", <customer id>)`, so a new conversation of the same customer still knows their name.

The `remember` node runs first in every question. It finds the facts in the customer's message with two small patterns (a name, and a preferred delivery time) and saves them. The `agent` node reads the customer's facts and puts them at the end of the system prompt: `What you know about this customer: delivery: evening; name: Sam.` Only those two shapes are saved, so a customer cannot write a long instruction into a memory that every later question reads. They are saved before the model is called, so the model sees a fact in the same question that stated it.

Two things keep customers apart, and each has a test. The facts are filed under the customer's id (a store shared by all customers with one namespace would show Sam's name to Ria). And the thread id is `customer id`, a slash and the conversation's name, built by `thread_id_for`: if the thread id were only the name that the caller chose, two customers who both chose `chat` would share one conversation, and one would read the other's messages. Both ids must be 1 to 64 letters, digits, hyphens or underscores. A full stop is refused because a store refuses one in a namespace label, and a slash because it joins the two parts.

`InMemorySaver` and `InMemoryStore` lose everything when the program ends (lesson 9). The graph, the config and the functions are the same with a database behind them.

### Part 4: the refund, and the person who approves it (lesson 10)

The model asks for a refund with the tool `issue_refund`, which has two arguments, `order_id` and `amount_pence`. **Pence** (100 pence make one pound) are whole numbers, so money has no rounding error. The amount may be left out, and then the refund is the whole order: the model does not need to know the price, and a small model that has not looked the order up cannot get the price wrong. The tool the model sees is only a schema. Its function refuses to run, and the graph's router sends any message that holds an `issue_refund` call to the `refund` node instead of the tools node. Everything that matters happens in that one node, in this order:

1. **The arguments are checked** with `RefundArgs`. The order id goes through `clean_order_id`, so `ORD-1004`, ` ord-1004 ` and `1004` all mean `ord-1004`. `amount_pence` is **strict**: a whole number above 0, or text made only of the digits 0 to 9, such as `"7500"`, which is read as that many pence. Small local models often write numbers as text (run with `llama3.2`, lesson 4's demo shows the model asking for `price_for` with `'quantity': '3'`). Anything else is refused and not converted: `True`, `4500.0`, `"45.00"`, `"£75"` and an extra field. A whole number can still be meant in pounds: a model that has read "£75.00" may write `75` or `"75"`. The schema cannot tell, so step 3 sends every part refund to a person. The reply names the field at fault, says how to ask again (`REFUND_HINT`: give the order id and leave the amount out for the whole order) and never repeats the value, which may be a secret. A number above `MAX_WHOLE_NUMBER` (`2**63 - 1`, the largest whole number that the checkpointer saves as a number) is refused as well: the checkpointer saves the model's reply before any tool reads it, so `saveable_reply` turns such a number into text first, and the strict check then refuses it with a message instead of the save failing with a `TypeError` in the middle of the question. The model reads the tool's arguments as a **JSON Schema**: a standard description of the shape of data, here the shape that the model's tool call must follow (which fields there are, which are required, and the type of each). The schema that the model reads gives `amount_pence` the plain type `integer`: pydantic would describe the optional field as "an integer or null" with the JSON Schema keyword `anyOf`, and the Ollama client sends only a field's `type`, `items`, `description` and `enum`, so the model would see a field with no type. `WithJsonSchema` is a pydantic annotation (a note added to a field with `Annotated`) that replaces the field's part of that schema with the one it is given: here `{"type": "integer", "exclusiveMinimum": 0}`, a whole number above 0. It changes only what the model reads, and the checks stay.
2. **The order must be this customer's, must exist, must be inside the return window, and the amount must not be more than what was paid**. The window is checked by `return_refusal`, the same function that `return_check` uses (delivered, and not more than `RETURN_WINDOW_DAYS`, 30 days, ago), so it is a rule of the graph and not only advice in the prompt: a refund for `ord-1002` (on its way) or `ord-1003` (delivered 45 days ago) is refused with the sentence that `return_check` gives, whatever the model asks for and however small the amount (for `ord-1003`: `Order ord-1003 (lamp) cannot be returned: it was delivered 45 days ago.`). An amount above what was paid is refused too (for `ord-1004`: `The refund cannot be more than the order total of £75.00.`). An order that is already in the ledger is refused (`Order ord-1001 has already been refunded.`), so a model that asks twice does not pay twice. The **ledger** (lesson 10) is a list that stands for the shop's payment system.
3. **A small full refund is paid at once; a large one, or any part refund, waits.** `AUTO_REFUND_LIMIT_PENCE` is 5000 (£50). A refund of the whole order (no amount, or the order's total) of exactly 5000 is paid at once and 5001 waits (a test pins the edge). An amount that is not the order's total waits for a person however small it is: `75` for the £75.00 jacket asks "Approve a refund of £0.75 for order ord-1004?", and the person can `edit 75.00`, approve or reject. Paid at once, it would be 75p, and the order would then count as refunded, so the right refund would be refused. A test asks with `75`, `"75"` and `1` and checks that nothing is paid before a person decides. A refund that waits calls `interrupt(request, response_schema=ReviewDecision)`. The graph stops, the checkpointer saves it, and `ask` returns a `SupportResult` whose status is `waiting` and whose `questions` hold what to show the person. The refund has not been paid and the model has not been asked again.
4. **A person decides** with `decide`: `approve` pays the amount that was asked, `edit` pays the person's amount instead (never more than the order total: a larger one is asked again with a `problem`), and `reject` pays nothing and tells the model, with the reason if there is one. A decision in the wrong shape (an unknown action, an `edit` with no amount, `4500.0`, `True`) raises a `ValidationError` (the error of pydantic, the library that checks the shape of data) and the run stays paused, so the person can answer again.
5. **The payment is the last line.** When a paused graph resumes, LangGraph runs the node that paused again **from its first line**: the checks above run twice, which is harmless, and a payment before the `interrupt` would run twice, which is not. Checked by running it: after `decide`, the ledger holds one entry and the model has been called exactly once more.

The refund node answers **every** tool call of the message, because a conversation in which a tool call has no answer is not complete. If one message holds an `order_status` call and two `issue_refund` calls, one refund is handled and the others get `Not run: ask for one refund on its own.`, so two refunds cannot be paid by one message.

**Strict money.** `parse_answer`, which reads what a person types at the terminal, turns pounds into pence with `Decimal` (Python's exact decimal number, which has no rounding error) and a strict pattern (whole pounds, or pounds and one or two digits of pence, and only the digits 0 to 9). A float would give `19.99` as 1998 pence and `0.29` as 28 (seen: `int(float("19.99") * 100)` is 1998). `edit 1.005`, `edit inf`, `edit 1e5` and `edit ٤٥` (digits of another script) raise `ValueError` and are not rounded or converted.

### Part 5: the stop rule and the recursion limit (lessons 5 and 11)

A model can ask for a tool, read the result, and ask again for ever. Two limits end that, and they are different fences.

- **The stop rule** is `MAX_STEPS` (6): the most times the model may be called for one question. The longest normal question here (check the order, check that it can be returned, ask for the refund, say what happened) takes four calls, and six leaves room for a retry. The `agent` node checks the count **before** it calls the model, so a looping bot makes six calls and not seven, then goes to the `escalate` node: the customer is told that a person in the support team will reply, and the hand-over is the last message of the conversation. A reply with no tool call and no text (a small model sometimes sends one) goes to `escalate` as well, because there is nothing to tell the customer.
- **The recursion limit** is LangGraph's own cap on steps per run (lesson 5), `RECURSION_LIMIT` (25). A run that keeps asking for tools takes 15 steps before the stop rule ends it (checked by counting: `remember`, seven visits to `agent`, six rounds of `tools` and `escalate`), so the stop rule always comes first. The limit is the second fence, for a graph that is wired wrongly. A test switches the stop rule off and shows that the limit still ends the run with `GraphRecursionError`.

`steps` is part of the state and starts at 0 for each question, so one hand-over does not make the next question start tired.

### Part 6: evaluation (lesson 13)

`GOLDEN_CASES` is the **golden set**: six questions, each with the phrases that a good answer holds and the **trajectory** it must take, the tools that the bot calls, in order. A case whose list is empty fails a run that calls any tool, so "Hello!" must not trigger a search. `score_run` gives four checks, `answered` (the run ended with an answer and did not escalate or wait), `contains` (every phrase is in the answer, in any case), `trajectory` (strict unless the case allows extra calls) and `tool_results` (the tools whose answer was an error, a `ToolMessage` with the status `error`, are exactly those that the case expects: none, except `order_status` for the order that does not exist). A run passes only when all four do, `evaluate` asks each case `RUNS_PER_CASE` (3) times, because a real model can word an answer differently each time, and `check_threshold` fails the run when the share that passed is below `MIN_PASS_RATE` (0.8, four runs in five, a made-up bar to replace with one you measured).

The last check and a floor for each case close two gaps. Without `tool_results`, the refund case passes on a refund that was refused: a bot that calls `return_check`, then `issue_refund` with the amount as the text `"19.99"` (pounds in the field for pence, refused by the strict check, so nothing is paid), and answers "Sorry, I cannot refund £19.99." holds the phrase "19.99" and the right tools in the right order. A test scripts that bot and the check fails it. And the bar alone lets one whole case fail: 18 runs need 15 passes, so a bot that fails every run of one case scores 83.3% and clears 80%. `check_each_case` fails the evaluation when any case passes in less than `MIN_CASE_PASS_RATE` (0.5, at least half, so two runs of three; also made up) of its own runs, and `python main.py eval` runs both. Each run of `eval` gets a new graph with an empty ledger, so the second run of the refund case is not refused because the first one paid. The checks still read only what the run returns, not the ledger: a refund that the model reports wrongly after it was paid is caught only by the phrase check.

**Built for a small model, without lowering the bar.** The cases check facts and the tools that matter, not one wording. `normalise` (written for you) turns hyphens into spaces, curly apostrophes into straight ones and short forms such as "can't" and "couldn't" into "cannot" and "could not", so "30 day" is found in "30 days" and in "30-day", and "cannot be returned" in "it can't be returned". `contains` keeps numbers whole: a phrase may not have a digit just before or after it, so "19.99" is found in "£19.99" and not in "£119.99", and "30 day" is not found in "130 days". The refund case asks for `issue_refund` and allows calls before it (`extra_tools_ok`), because the refund step checks the return window itself, so a model that skips `return_check` still cannot refund an order that is too old; what the case insists on is that the refund was paid (`tool_results`) and that the answer gives the amount ("19.99"). A test runs the set with the answers a small model gives ("We have a 30-day returns policy", "Sorry, I couldn't find that order", a refund with no amount) and they pass, and with wrong facts (14 days, the refund of an order that is too old) and they fail. The system prompt names the tool for each kind of question and says that the customer cannot call the tools, because a small model otherwise tells the customer to "call order_status". At temperature 0 a small model gives much the same reply to the same question every time, so a case that fails tends to fail all three runs: a 0% case is a fault to find, not bad luck. `python main.py eval` prints the pass rate of each case and a line for each failed run, with the checks that failed, the tools that it called and the start of its answer (`report_lines`, written for you, with the answer redacted), so you can see why.

The trajectory is worth its check. A test scripts two faults: a bot that answers "Where is order ord-1002?" with the right words and never calls `order_status`, and a bot that searches the policies when it is only greeted. The phrase check passes for both, the trajectory check fails for both, and the pass rate falls to 4 in 6. A bot that guesses is wrong even when its guess is right.

The tests use the scripted fake model, so they check the **wiring** of the evaluation, not the quality of a model. `python main.py eval` runs the golden set against a real model. The lesson leaves out lesson 13's rubric scorer, which needs a second model as a judge.

A paused refund is not in the golden set, because it needs a person. It is covered by the tests of Part 4, which play the person.

### Part 7: the redacted trace (lesson 14)

`ask` and `decide` take an optional `TraceWriter`. With one, `make_config` adds a `TraceRecorder`, a callback handler that writes one JSON line for every step of the run (the graph, each node, each model call, each tool call). Every record goes through `redact_value` inside `TraceWriter.write`, the one door: emails, long numbers, keys, tokens and passwords become labels, and a value under a secret key such as `api_key` is replaced without being read. The net is smaller than lesson 14's (it leaves out `Authorization: Basic` and web tokens), and it has the same holes and the same false positives, which lesson 14 lists. Redaction comes first and the cut to 300 characters after, so a key that straddles the cut is not left as half a key. The file is created private, with mode `0600` (the owner may read and write it and nobody else may, as in lesson 14). A record keeps at most 300 characters of any text, as in lesson 14, so that a trace stays small.

**Run ids and trace ids are kept whole.** The reply carries a `trace_id` so that the file can be searched for it, and it is the run id of the outermost step. A run id is a **UUID**, a long label made of the digits 0 to 9 and the letters a to f in groups, and about 1 in 85 start with two groups made only of digits (`94857231-9126-4bc7-...`), which the pattern for long numbers would cut up, so the id in the reply would not be in the file. `redact_value` therefore keeps a value under `run_id`, `parent_run_id` or `trace_id` when it is exactly a UUID. A UUID holds only the digits 0 to 9 and the letters a to f, so it cannot hold a secret. Any other value under those keys is redacted like all text.

**An approval pause is not a failure.** Checked by running it: when a node calls `interrupt`, LangChain reports it to the callbacks as an error of the type `GraphInterrupt`, whose text holds the whole question for the person (the order, the amount, the customer). A recorder that treats every error alike would write that as a failed step. `on_chain_error` ends such a span with the status `paused` and writes nothing of the error. The run that resumes has its own trace id.

## Check questions

```question
id: pay-last
prompt: Why does the refund node pay after the interrupt and not before, and what does the person's edit change?
answer: When a paused graph resumes, the node runs again from its first line, so anything before the interrupt runs twice. The checks are harmless to repeat and a payment is not. An edit changes the amount that is paid, which must not be more than the order total.
explanation: >-
  The checkpointer saves the paused run and the resume loads it, but the node itself starts over. A payment placed before the
  interrupt would be made when the question is first asked and again on the resume, and it would be made before the person
  had decided anything. The test counts the ledger and the model calls after a resume: one payment, one more model call.
```

```question
id: whose-order
prompt: A model that is shown the order tools writes another customer's id in the arguments. Why does the tool still answer as the right customer, and what does a customer learn by asking for someone else's order?
answer: The customer id is an injected argument that LangGraph fills from the state of the graph and leaves out of the model's schema, so the model's value is ignored. An order of someone else gives the same answer as an order that does not exist, so the customer learns nothing about which ids exist.
explanation: >-
  Anything that the model writes can be wrong or can be steered by a customer's text, so the identity of the customer comes from
  the program. This lesson trusts the id that the caller passes in; a real service finds it out with a sign-in, which this lesson does not build.
```

```question
id: stop-and-limit
prompt: What is the difference between the stop rule and the recursion limit, and why does the stop rule check the count before the model call?
answer: The stop rule is the bot's own count of model calls for one question (6), and it hands the customer to a person. The recursion limit is LangGraph's cap on steps for a run (25), a second fence that raises an error if the graph is wired wrongly. Checking before the call means that a looping bot makes six calls and not seven, and the last call is not paid for in vain.
explanation: >-
  A looping run takes 15 steps before the stop rule ends it, so the limit never fires for a correct graph. With the stop rule
  switched off, the limit does end the run with GraphRecursionError, which is why it stays.
```

```question
id: trajectory-check
prompt: A bot gives the right words for "Where is order ord-1002?" but never calls order_status. Which checks pass, and why does the golden set include the trajectory?
answer: The answered, contains and tool_results checks pass, and the trajectory check fails. A bot that does not look the order up has guessed, and a guess that happens to be right is still a fault that will show up on the next order.
explanation: >-
  The phrase check reads only the answer. The trajectory reads what the bot did to get it, and a case with an empty list of tools
  also fails a bot that calls a tool when it should not.
```

```question
id: strict-pence
prompt: Why does amount_pence accept the text "7500" but refuse "45.00", True and 4500.0, and what goes wrong with a float?
answer: Small models often send numbers as text, and text made only of digits converts to exactly one whole number, so it is read as that many pence. "45.00", True and 4500.0 are not whole numbers of pence, so they are refused instead of converted, and the amount that is paid is exactly the amount that was checked. A whole number can still be meant in pounds (75 for £75.00), which no schema can see, so a part refund always waits for a person. A float gives 1998 pence for £19.99 and 28 for £0.29, because most decimal fractions cannot be stored exactly as a float.
explanation: >-
  Money is counted in pence as whole numbers, and typed pounds are turned into pence with Decimal. A conversion that guesses,
  or that rounds down by a penny, pays the wrong amount and nobody is told.
```

## Hands-on

Open **Your code**. This lesson has one more file in the folder, `pytest.ini`, which makes pytest print each failure in a short form, leave out the list of failures at the end and leave out the captured output, so that the output of the unfinished starter stays short. Leave it as it is. In `main.py`, the settings, the data (`DOCUMENTS`, `ORDERS`), the tools, `clean_order_id`, `RefundArgs`, `REFUND_HINT`, `ReviewDecision`, `parse_answer`, `escalate_node`, `decide`, `to_result`, `return_refusal`, `saveable_reply`, the evaluation's `normalise`, `score_run`, `evaluate`, `pass_rate`, `check_each_case` and `report_lines`, the redaction patterns, `redact_text`, `is_secret_key`, the whole `TraceRecorder` and `read_trace` are written for you. Write seventeen functions. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

Retrieval and memory:

- `retrieve(store, question)` finds the passages that match well enough.
- `facts_namespace(customer_id)`, `remember_node(state, store=...)` and `system_prompt_for(facts)` keep one customer's facts apart and put them in the prompt.

The graph:

- `route_after_agent(reply)` says where a model reply goes next, and `make_agent_node(model, tools)` makes the node that asks the model, with the stop rule.
- `check_decision(decision, total)` and `make_refund_node(ledger)` check a refund, ask a person when it is large and pay once.
- `build_support_graph(...)` wires the nodes and compiles the graph with the checkpointer and the store.

Asking:

- `thread_id_for(customer_id, conversation)` joins the customer and the conversation.
- `make_config(customer_id, conversation, writer)` makes the config and the trace id of one run.
- `ask(graph, customer_id, conversation, question, writer)` runs one question.

Scoring and tracing:

- `trajectory_match(used, expected, strict=...)`, `contains(answer, phrases)` and `check_threshold(rate, minimum)` are the scorers and the bar.
- `redact_value(value)` makes any value safe and small, and `TraceWriter.write(record)` is the only way into the file.

The tests use the scripted fake model, fake word-counting embeddings and a folder of the test's own for traces, so they need no Ollama and no network, and none starts a server. A fixture makes opening a socket or starting a program fail a test, and another fails a test that leaves a thread running. Every test has a time limit of 20 seconds (far more than any of them needs, and short enough to notice a hang), and on Linux and macOS an alarm interrupts a test that hangs. They take a few seconds.

When you first run the tests on the starter, 26 of the 99 pass and 73 fail. That is expected, and nothing is broken: the tests that pass check the code that is written for you (such as the tools, `make_model`, `parse_answer` and `redact_text`), so they need none of your functions. The 73 that fail are the ones that your seventeen functions make pass.

Then run it for real. Make sure Ollama is running and that `ollama pull llama3.2` and `ollama pull nomic-embed-text` have finished (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/16/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "What is your returns policy?"
python main.py "Where is order ord-1002?"
python main.py "Please refund order ord-1004 in full."
python main.py eval
```

`main.py` asks as the customer `cust-1001`, who owns the orders `ord-1001` to `ord-1004`. The third question is for £75.00, so the bot pauses and asks you, the person, to type `approve`, `edit 45.50` or `reject Item was used`. The line at the end names the tools that were used, the trace id and the payments. Each run starts with a new memory, because `InMemoryStore` ends with the program. A small model may skip a tool, ask for a refund without looking the order up, or word an answer differently; the trace shows what it did, and `eval` shows how often each case passes and why a run failed. The refund step does not depend on the model getting the price: with no amount it refunds the whole order, and £75.00 still waits for you. With `llama3.2`, expect the runs to finish without an error and `eval` to stay well below the bar: the small model calls the tools and then often answers vaguely ("Can I help you with something else?") instead of giving the facts that the tools returned.

To try a stronger free model, set the environment variable `COURSE_CHAT_MODEL` (a setting that a terminal passes to the programs it starts) to the name of another Ollama chat model that supports tools ([the Ollama library, filtered to tools](https://ollama.com/search?c=tools)). `make_model` uses it in place of `llama3.2`; the embedding model stays `nomic-embed-text`. Download it once, then run, for example:

```sh
ollama pull qwen3.5
COURSE_CHAT_MODEL=qwen3.5 python main.py eval
```

On Windows PowerShell, set it first with `$env:COURSE_CHAT_MODEL = "qwen3.5"`. A larger model is still free and local, but needs more memory and answers more slowly. The bar and the cases stay the same, so a case that still fails for a stronger model points at the bot, the prompt or the case, not at the model's size.

Then try these:

- In `make_refund_node`, move the payment above the `interrupt` and run the tests. Read which fail and why. Then take the `interrupt` out and see which fail.
- In the refund step, leave out the check of `return_refusal` and run the tests. Then ask for a refund of `ord-1003`.
- Change `AUTO_REFUND_LIMIT_PENCE` to 10000 and see which tests notice. Then ask for the £75.00 refund again.
- In `thread_id_for`, return only the conversation's name and see which tests fail. In `facts_namespace`, file every customer under one label.
- In `order_status`, remove the owner check and run the tests.
- Set `MAX_STEPS` to 1000 and `RECURSION_LIMIT` to 9 and watch the limit end a looping model.
- Ask with a made-up key and email address in the question, then open `traces.jsonl` and look for them. In `TraceWriter.write`, write `record` in place of `redact_value(record)` and look again.
- Ask a question and search `traces.jsonl` for the trace id that `main.py` printed.
- In `contains`, use `any` in place of `all`, in `trajectory_match` ignore the order, and in `check_threshold` use `<=`. Count the failures each causes.

## Recap and next

You built one support agent that combines everything in the course. A graph with five nodes: `remember` saves a customer's facts in a store, `agent` calls the model with four tools and the facts in its system prompt, `tools` runs the lookups and the policy search, `refund` checks a refund, pauses for a person when it is over £50 or is not the whole order, and pays last, and `escalate` hands a looping or empty-handed run to a person. Policy answers come from retrieval over the shop's documents and refuse when nothing matches. The customer's id comes from the program and not from the model, an order of someone else looks like no order, and a customer's conversation and memory are filed under the customer's id. Money is whole pence, strict from the model's arguments (only a whole number of pence is read, no amount means the whole order, and a part refund goes to a person, because 75 may mean pounds) to the person's typed pounds. A stop rule counts model calls before each call, and a recursion limit stands behind it. A golden set scores the bot with a phrase check that looks for facts rather than one wording, a trajectory check and a check of the tools' results, with a floor for each case as well as a bar for the whole set, and a trace of every run is written through one redaction door that keeps run ids whole.

### What to do next

This lesson ends where a production service begins. None of the following is in this course or in `requirements.lock`, so each is a new dependency or a new service to add in its own change, with its version pinned and its documentation read for what it sends and where.

- **A database for the memories.** `InMemorySaver` and `InMemoryStore` forget everything when the program ends. Lesson 9 names Postgres, a database, and the `langgraph-checkpoint-postgres` package, which has a saver and a store. It is **not installed** here. You would also need a running database, and a paused refund would then survive a restart, which matters when a person takes hours to decide.
- **Sign-in.** A conversation name is not a password. A service for customers has to find out who is asking (a login, through an identity provider that you choose: a service whose job is to sign people in) and pass that customer id to `ask`, so that nobody can open another customer's conversation by guessing a name. Nothing for this is installed.
- **Payments that cannot repeat.** The ledger here is a list. A real payment system needs a key that makes a repeated request do nothing, so that a crash between paying and saving the state cannot pay twice.
- **Hosted tracing.** The trace in this lesson is a file. Lesson 14 names LangSmith (its Python client, `langsmith`, is installed as a dependency of `langchain-core`, and the course does not use it), OpenTelemetry and Langfuse (neither is installed). Whatever receives your traces receives what your redaction leaves in them, so try it with made-up conversations first.
- **A real model.** Run `python main.py eval` with `llama3.2` and with a stronger model named in `COURSE_CHAT_MODEL`, read which cases fail for each, and change the prompt or the tool descriptions until the pass rate is steady. A paid provider is a new package, a key kept in an environment variable and a spending limit set before the first call, and it is never needed to finish this course.
- **Serving it.** Lesson 15 runs a graph as a service on your own computer with limits, a lock for each thread and errors that show no traceback. `ask` and `decide` are the two functions such a service would call.

You have now built a first model call, structured output, tools, an agent, middleware, retrieval, a graph, memory, human approval, a multi-agent graph, MCP tools, tests and evaluations, tracing and a service, and put them in one agent. Take the pattern (a graph where each risky step has its own node, its own checks and its own test) to a problem of your own.
