# Multi-agent graphs

## Concept

One agent with every tool and a long prompt is easy to start and hard to keep good. The more it must know, the more it muddles: the rules for returns leak into an answer about delivery, and a change to one prompt breaks the other topic. A common way out is to split the work between **specialists**: small agents, each with one job, one set of tools and one short prompt. Something must then decide which specialist gets a question. That is the **supervisor**: a node that reads the question and what the specialists have reported so far, and chooses who works next, or that the answer is ready.

LangGraph draws this as a graph inside a graph. A **subgraph** is a compiled graph that you use as a node of another graph. The graph that holds it is its **parent graph**. Each specialist is a subgraph, with its own state and its own nodes, and the supervisor sits in the parent graph. Lesson 5 showed that an agent is a graph, so a specialist can be an agent from `create_agent` too.

A **hand-off** is a node passing control to another node. In this lesson the supervisor hands work to a specialist, and a specialist can hand the question back early. LangGraph does this with a **`Command`**: an object that a node returns to say where the run goes next (`goto`), what to change in the state (`update`), and, with `graph=Command.PARENT`, that this applies to the parent graph and not to the graph that the node is in.

Why it matters: each specialist is small enough to test on its own, to change without touching the other, and to reuse. But a supervisor that decides by asking a model can also go round for ever, so the hand-offs need a stop rule that does not depend on the model. This lesson builds both.

```text
THE SUPPORT GRAPH (the parent graph)

                     ┌───────────────────────────────────────────────────────┐
                     ▼                                                       │
START ─► supervisor ─┬─ Command(goto="orders",  update={"hops": n + 1}) ─► orders  ─┤   (a subgraph, used as a node)
                     ├─ Command(goto="returns", update={"hops": n + 1}) ─► returns ─┘   (a subgraph behind a wrapper)
                     ├─ Command(goto="finish")   ─► finish   ─► END      the reports answer the question
                     └─ Command(goto="escalate") ─► escalate ─► END      a person takes over (also when the model's choice is
                                                                          not in the choices left, or hops reaches MAX_HOPS)

INSIDE THE SPECIALISTS

orders:   find_order ─► describe_order                                  shares order_id and order_report with the parent
returns:  check_delivered ─┬─ delivered ─► check_window                 has its own state, so a wrapper node translates
                           └─ not delivered: Command(graph=Command.PARENT, goto="supervisor", update={...})
                              leaves the subgraph at once and goes to the parent's supervisor
```

A **wrapper** is a small function that is a node of the parent graph. It calls the returns subgraph for the parent and translates the state in and out, because the two have different state keys. The Theory section builds it in full.

## Theory

**The words, in plain English.** Everything below is checked against the installed packages (langgraph 1.3.5, langchain 1.7.1), by running it and by reading the source. The official guides are the [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api), [streaming](https://docs.langchain.com/oss/python/langgraph/streaming) and [persistence](https://docs.langchain.com/oss/python/langgraph/persistence). The installed package does not include a ready-made supervisor helper, so this lesson builds the supervisor from the pieces of lessons 8 to 10.

- A **supervisor** is the node that chooses the next worker. Here it asks a model for one word, `orders`, `returns` or `finish`, and reads the reply with plain Python. With the question it sends the **choices left**: the specialists that have not reported yet, and `finish` once there is a report.
- A **specialist** is a worker with one job. Here the orders specialist says where an order is, and the returns specialist says whether an item can be sent back. Each writes a short **report** into the state, and the supervisor reads the reports.
- A **subgraph** is a compiled graph used as a node. You pass it to `add_node` as it is: `parent.add_node("orders", orders_graph)`.
- **`Command(goto=..., update=..., graph=...)`** (from `langgraph.types`) is returned by a node in place of a plain update. `update` changes the state, as a node's usual return value does. `goto` names the next node (or a list of them). `graph` is `None` for the graph that the node belongs to, or `Command.PARENT` (the text `"__parent__"`) for the closest parent graph. Lesson 10 used the same class to resume (`Command(resume=...)`).
- A **hop** is one hand-off from the supervisor to a specialist. `hops` in the state counts them.

**A node that returns a Command names its own edges.** The supervisor has no edge out of it in the graph. Its `Command` says where to go, so LangGraph needs to know the possible places to draw and check the graph. You tell it with the return annotation: `-> Command[Literal["orders", "returns", "finish", "escalate"]]`. Without the annotation the run still works, but `get_graph()` shows no edges out of the node, so the drawing is wrong (the test `test_a_node_that_names_the_next_node_without_the_annotation_is_missing_from_the_drawing` shows it).

**Two ways to pass state into a subgraph.** A parent and a subgraph each have a **state schema**, the `TypedDict` that lists the keys of the state (lesson 8). What the subgraph sees depends on how the two schemas relate.

1. **Shared keys: add the subgraph as a node.** When the subgraph's schema has keys with the same names as the parent's, LangGraph does the translation itself. The subgraph is given only the keys that are in *its* schema (the parent's `question` never reaches the orders specialist), and when it finishes, only the keys that are in *the parent's* schema go back. The orders specialist shares `order_id` (in) and `order_report` (out). Its key `order`, which holds the order that `find_order` looked up, is **private**: the parent has no key of that name, so it never arrives. A test pins this: the parent's final state has no `order`.
2. **A different schema: a wrapper node.** When the two share nothing, write a small function that is a node of the parent. It builds the subgraph's input from the parent's state, calls `returns_graph.invoke(...)`, and turns the result into an update for the parent. This is `make_returns_node`. The wrapper is also the place to use a subgraph that has its own idea of state, such as an agent from lesson 5, whose state is a list of `messages`: the test `test_an_agent_from_lesson_5_is_a_graph_too_so_it_can_be_a_specialist_behind_a_wrapper` does it.

**Going back up: `Command.PARENT`.** A node inside a subgraph returns `Command(graph=Command.PARENT, goto="supervisor", update={"return_report": ...})` to leave the subgraph at once. `goto` then names a node of the parent graph, and `update` is about the parent's state (here the key `return_report`, which the returns subgraph does not have). The rest of the subgraph is skipped. It works whether the subgraph is a node itself (orders) or is called from a wrapper (returns): the test `test_a_command_to_the_parent_travels_through_the_wrapper_and_skips_the_rest_of_the_subgraph` runs the wrapper case. The returns specialist uses it for an item that has not been delivered yet: there is nothing for the rest of the subgraph to check, so it reports that and goes back to the supervisor.

**Helping a small model choose.** A small local model such as `llama3.2` reads a long sentence of instructions loosely. Given the question "Where is my order, and can I send it back?" and the orders report, it may answer `orders` again and again, although the orders specialist has already said all it can. Two things help it. The first is a clearer prompt: `SUPERVISOR_PROMPT` gives each specialist a line of its own that says what it can tell, and says that a specialist reads the same order every time, so asking it again tells nothing new. The second is the message itself: below the reports, `choices_left(state)` lists only the choices that still make sense, here `returns, finish`. A model picks better from a short list in front of it than from a rule that it must apply itself.

The prompt helps, but the model can still ignore it, so one rule is plain Python: the supervisor uses a choice only when it is in `choices_left(state)`, the same list that the model was shown. A specialist that has already reported is not in that list, whichever hand-off it had: nothing has changed since it reported, so it would write the same report and use up a hand-off. Nor is `finish` before any report, because there is nothing to answer with. When the model's choice is not in the list, the supervisor sends the question to `escalate`, as it does with any reply that it cannot use. So the code keeps the rule that the prompt states, and a model that answers `orders`, `returns`, `orders` reaches a person at the third choice.

**A stop rule that cannot loop for ever.** The supervisor goes to a specialist, the specialist goes back to the supervisor, and the supervisor asks the model again: a loop, an edge that goes back. The rule above means that each specialist reports at most once, so with two specialists a run has at most two hand-offs, and the supervisor's choices alone cannot keep it going round. But that rests on every specialist writing a report and on the rule staying as it is. A specialist that writes an empty report (after a change to its code, for example) still counts as not reported, so it stays in the choices left and can be sent again and again; a change to the supervisor's code could also let a specialist through twice. So the supervisor counts as well, as a second line of defence. Its first line is the stop rule: when `hops` has reached `MAX_HOPS` (3: one more than the two hand-offs that the choices allow, so it never stops a run that the rule above lets through), it goes to `escalate` **without asking the model**. Each hand-off adds one to `hops`. The count lives in the state, as lesson 8's `attempts` did, because the state is the only thing that nodes share. A test builds a graph with an orders specialist that writes an empty report, and shows that the count ends the run after three hand-offs.

The recursion limit is still the safety net (lesson 8): the longest honest run is 6 steps, because a subgraph counts as one step of its parent (the supervisor, two rounds of a specialist and the supervisor, then `finish` or `escalate`), so that run needs a recursion limit of at least 7 (with a limit of 6 it fails and with 7 it passes: LangGraph checks the limit once more after the last step, as lesson 5 explained), and `RECURSION_LIMIT = 25` is far above it. Without the stop rule, two nodes that hand off to each other run until the limit and then raise `GraphRecursionError`, the error that LangGraph raises when a run goes over the limit (a test shows it with a pair of nodes called `ping` and `pong`). Note that a hand-off that goes directly from a specialist to another specialist, and not through the supervisor, skips the supervisor's stop rule. This lesson sends every hand-off through the supervisor for that reason.

**Streaming the steps inside the specialists.** `graph.stream(input, config, stream_mode="updates")` gives one dictionary per step, as in lesson 8, and a subgraph shows up as one step. Add `subgraphs=True` and every chunk becomes a pair `(namespace, update)`. The **namespace** is a tuple of text that names the subgraphs the chunk came from: `()` for the parent graph, and `("orders:<id>",)` for a node inside the orders subgraph. The part after the colon is an id that is new in every run, so never write one into code: keep the part before it, as `stream_support` does, and it gives the list `supervisor`, `orders/find_order`, `orders/describe_order`, `orders`, `supervisor` and so on. When a specialist leaves early with a `Command` to the parent, the trail shows `returns` and then `supervisor`, with no `check_window`.

**Checkpoints and subgraphs.** Lesson 9's checkpointer belongs to the parent: you pass it to the parent's `compile`, and a subgraph compiled with no checkpointer uses the parent's. (The `compile` documentation says that with `None` a subgraph may inherit the parent's checkpointer.) The parent saves one checkpoint for each of its steps, so a subgraph is one step: a run with one specialist has steps -1 to 4 (lesson 9: step -1 is the saved input, step 0 is the input applied, then each finished node adds one step). A pause inside a subgraph (lesson 10's `interrupt`) is saved too. `graph.get_state(config, subgraphs=True)` then shows the subgraph's own checkpoint under `snapshot.tasks[0].state`, with its own `next`; resuming runs the node that paused again from its first line and does not run the subgraph's finished nodes again. Without a checkpointer on the parent, the pause cannot be resumed (`RuntimeError`), as in lesson 10.

**Traps, each seen by running it.**

- **A key with a reducer that both graphs share is added twice.** (A reducer, from lesson 8, is the function that merges an update into what the key already holds, such as `operator.add` for lists.) The subgraph is given the parent's list, adds to it, and returns the whole list, and the parent's reducer adds it again: a parent holding `["earlier"]` ends with `["earlier", "earlier", "from the subgraph"]`. That is why the specialists here write a plain key of their own (`order_report`, `return_report`) and never share a list.
- **A key that the parent does not declare is dropped without an error.** The subgraph's `order_report` vanished when the parent had no such key, as a misspelt key does in lesson 8. Test the final state.
- **A subgraph that sends a `Command` to its parent cannot run alone.** `build_returns_graph().invoke(...)` for an undelivered item raises `ParentCommand`, because there is no parent. (`ParentCommand` is the exception that LangGraph uses to carry a `Command` up to the parent graph; the parent catches it, and a subgraph that runs alone has nobody to catch it.) Test the delivered path on its own and the early exit inside a parent.
- **A bare `except Exception` around a subgraph swallows the hand-off.** `ParentCommand`, the exception that carries the hand-off, is an ordinary exception that travels up through your wrapper, as `GraphInterrupt` did in lesson 10. A wrapper that catches everything stops the hand-off.
- **A counter in the state outlives the question.** With a checkpointer, a thread keeps its state, so a second question on the same thread starts with the first question's `hops` and reports: the supervisor sees a report, says `finish`, and the customer gets the old answer for the new question. `start_input` sets every key to a fresh value, and `ask_support` uses it.
- **Two nodes that hand off to each other never stop by themselves.** See the stop rule above.
- **A reply that the supervisor cannot read must go somewhere safe.** `parse_choice` sends anything that is not one of the three words to `escalate`, so a model that rambles reaches a person, and does not crash the run or pick a specialist by luck.

**Testing a multi-agent graph.** Each part is tested alone: the specialists' nodes as plain functions, each subgraph with `invoke`, the supervisor node with a scripted model and a state dictionary. Then the whole graph runs with scripts such as `scripted("orders", "returns", "finish")`, which stand for what the model says on each turn, and `model.calls` shows how often and with what it was asked. A model that keeps naming the same specialist is scripted as twenty times `orders`, and the test checks that the orders specialist runs once and the model is asked twice. A model that answers `orders`, `returns`, `orders` is refused at the third choice, and the test checks that the question reaches a person after two hand-offs. The hop count is tested with a specialist that writes an empty report, which is offered again and again, and the test checks that the model is asked exactly `MAX_HOPS` times.

**What to expect from a small local model.** The specialists and the stop rule are plain Python and never depend on the model. The supervisor's choice does: a small model may answer with a sentence, repeat itself or call the wrong specialist. A sentence goes to `escalate` unless its first word is one of the three, because `parse_choice` reads only the first word; a specialist that has already reported, or `finish` before any report, is refused and the question goes to a person; a wrong choice gives a report that does not answer the question, which the next turn can correct. So the worst case is a question handed to a person, which is the behaviour you want. Ollama is free and local; a paid provider charges for every model call, and the supervisor makes at most three calls for each question (one before each of the two hand-offs and one more to finish), with `MAX_HOPS` as the cap if a code change ever allows more hand-offs.

## Check questions

```question
id: why-a-supervisor
prompt: Why split one agent into a supervisor and two specialists, and what must the supervisor have that the specialists do not need?
answer: Each specialist has one job, so its prompt and tools stay short and it can be tested and changed alone. The supervisor needs a stop rule, because it is the node that decides to go round again.
explanation: >-
  A single agent with every tool and rule mixes topics, and one change can break another. The cost of splitting is a
  decision point, the supervisor, that can loop. A counter in the state that the supervisor checks first, before it asks
  the model, ends the loop whatever the model says. The recursion limit stays as a safety net.
```

```question
id: shared-keys
prompt: A subgraph is added as a node. Its state has order_id, order_report and a private key called order. The parent state has question, order_id and order_report. What does the subgraph receive, and what comes back?
options:
  - It receives order_id and order_report, the keys in both schemas, and order_id and order_report come back; question is not passed in and order stays private
  - It receives the whole parent state, and every key of the subgraph comes back
  - It receives nothing, because a subgraph needs a wrapper function to get any state
answer: It receives order_id and order_report, the keys in both schemas, and order_id and order_report come back; question is not passed in and order stays private
explanation: >-
  LangGraph matches keys by name. The subgraph is given the keys that are in its own schema, and only keys that are in the
  parent's schema go back, so order, which the parent does not have, is dropped without an error. When no keys match, or
  you want to change them on the way, write a wrapper node.
```

```question
id: command-parent
prompt: A node inside a subgraph returns a Command with graph=Command.PARENT, goto="supervisor" and an update to the key return_report. What happens, and what must be true of the names?
answer: The run leaves the subgraph at once, without running its other nodes, applies the update to the parent's state and carries on at the parent's node called supervisor. So supervisor must be a node of the parent graph, and return_report a key of the parent's state.
explanation: >-
  Command.PARENT points goto and update at the closest parent graph instead of the graph that the node is in. It also
  works when the subgraph is called inside a wrapper node, as long as the wrapper does not catch the exception that
  carries it. A subgraph that does this cannot run alone, because there is no parent to receive the command.
```

```question
id: stop-rule
prompt: The supervisor's model replies orders, returns, orders, returns and so on. What ends the loop, and what are MAX_HOPS and the recursion limit still for?
options:
  - The third reply, orders, is not in the choices left, so the supervisor goes to escalate; MAX_HOPS ends a run that the choices do not stop, such as a specialist that writes an empty report, and the recursion limit raises GraphRecursionError if both fail
  - MAX_HOPS ends the loop after three hand-offs, and the choices left play no part
  - The recursion limit ends the loop, and the supervisor does not need to check anything
answer: The third reply, orders, is not in the choices left, so the supervisor goes to escalate; MAX_HOPS ends a run that the choices do not stop, such as a specialist that writes an empty report, and the recursion limit raises GraphRecursionError if both fail
explanation: >-
  A loop in a graph is an edge that goes back, so it ends only when a router or a Command sends the run elsewhere. The
  supervisor uses only a choice in the choices left, so each specialist reports once and the third reply goes to a person
  after two hand-offs. The hop count, which the supervisor checks before it asks the model, is a second line of defence
  for a run that the choices do not stop. The recursion limit ends a runaway run too, but with an error and after many
  more steps.
```

```question
id: stream-subgraphs
prompt: What does graph.stream(..., subgraphs=True) change, and why should your code never compare a namespace with a fixed text?
answer: Each chunk becomes a pair (namespace, update), and the namespace says which subgraph the chunk came from, such as ("orders:<id>",) for a node inside the orders subgraph. The text after the colon is an id that changes in every run, so keep only the part before it.
explanation: >-
  Without subgraphs=True a subgraph is a single step of its parent, and you see only the parent's nodes. With it you see
  the steps inside every specialist as well. An empty namespace is the parent graph itself.
```

## Hands-on

Open **Your code**. In `main.py`, the settings (`MODEL_NAME`, `ORDERS`, `RETURN_WINDOW_DAYS`, `SPECIALISTS`, `MAX_HOPS`, `RECURSION_LIMIT`, `SUPERVISOR_PROMPT`, `ESCALATION_ANSWER`), `make_model`, the three state classes (`SupportState`, `OrdersState` and `ReturnsState`), the result class `SupportResult`, `thread_config` (from lesson 9), `lookup_order`, `days`, `reports_of`, `choices_left`, `start_input` and `edges_of` are written for you. Write fourteen pieces, in this order. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

The orders specialist, a subgraph that shares keys with the parent:

- `find_order_node(state)` puts the order in the subgraph's private key.
- `describe_order_node(state)` writes the orders report.
- `build_orders_graph()` builds and compiles the subgraph.

The returns specialist, a subgraph with its own state:

- `check_delivered_node(state)` leaves for the parent with `Command.PARENT`, or carries on.
- `check_window_node(state)` gives the verdict.
- `build_returns_graph()` builds and compiles the subgraph.
- `make_returns_node(returns_graph)` makes the wrapper that translates the state both ways.

The supervisor and the parent graph:

- `parse_choice(text)` reads the model's reply as a choice.
- `make_supervisor_node(model)` makes the node that holds the stop rule and returns a `Command`.
- `finish_node(state)` and `escalate_node(state)` end the run.
- `build_support_graph(model, checkpointer)` adds the subgraphs as nodes and compiles.

Running it:

- `ask_support(graph, thread_id, question, order_id)` runs one question.
- `stream_support(graph, thread_id, question, order_id)` runs it with `subgraphs=True` and lists the nodes that ran.

The folder holds a file `pytest.ini`. It makes pytest print each failure in a short form, so the output of the unfinished starter stays short. Leave it as it is. The tests use plain Python nodes, the scripted fake model and the in-memory saver, so they pass without Ollama.

When you first run the tests on the starter, 19 of the 73 pass and 54 fail. That is expected, and nothing is broken. The tests that pass check the code that is written for you (such as `lookup_order`, `choices_left` and `start_input`) and show how LangGraph treats subgraphs on small graphs of their own, so they need none of your functions. The 54 that fail are the ones that your fourteen pieces make pass.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/11/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py ord-1001 "Can I send my mug back?"
```

The program prints every node that ran, the reports of the specialists and the answer. The orders are made up: `ord-1001` is a mug delivered 12 days ago, `ord-1002` is a kettle that is still on its way, and `ord-1003` is a lamp delivered 45 days ago. Try these:

- Run it with `ord-1002` and ask about a return. The returns specialist leaves early, and `returns/check_window` is not in the list.
- Run it with `ord-1003` and ask "Can I return it?" The lamp is outside the 30-day window.
- Set `MAX_HOPS` to 1 and ask a question that needs both specialists. The supervisor hands over to a person after the first.
- In `make_supervisor_node`, accept any specialist, not only those in `choices_left(state)`, and use a scripted model that always says `orders`: the orders specialist runs three times, writes the same report each time, and the question reaches a person only when `hops` reaches `MAX_HOPS`. This is the second line of defence at work.
- With that change still in place, move the stop rule below the model call: the model is asked once more before the rule applies, so `model.calls` holds 4 calls and not 3, and the question still ends at `escalate`. Put both back.
- In `build_support_graph`, compile with no checkpointer: nothing fails, because the graph keeps no memory between questions. Put it back, then remove the resets of `hops` and the two reports from `start_input` and ask two questions on one thread: the second one starts with the first one's count and reports.
- In `check_delivered_node`, remove `graph=Command.PARENT`. `goto="supervisor"` then names a node of the returns subgraph, which has none: LangGraph logs a warning that it wrote to an unknown channel (a channel is the place where LangGraph keeps the value of one state key) and ignores it, the subgraph ends with no verdict, and the wrapper fails with a `KeyError`.
- Wrap the call in `make_returns_node` in `try: ... except Exception:` and see the hand-off swallowed.
- Remove the return annotation of the supervisor and print `edges_of(graph)`.

A small model may answer with a sentence or choose the wrong specialist; the graph still ends, at worst with a hand-over to a person. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You split a support bot into a supervisor and two specialists. Each specialist is a compiled subgraph that the parent graph uses as a node: the orders specialist shares keys with the parent and keeps one key private, and the returns specialist has its own state, so a wrapper node translates it both ways. You made the supervisor a node that returns a `Command(goto=..., update=...)` and gave it a return annotation so that LangGraph can draw the edges. You sent a specialist back to the parent early with `Command(graph=Command.PARENT, ...)`. You helped a small model choose with a prompt that describes each specialist and a list of the choices left, and refused any choice that is not in that list. You kept a counter that the supervisor checks before it asks the model as a second line of defence against a loop, kept the recursion limit as a safety net, and sent anything that it could not read to a person. You streamed with `subgraphs=True` to see the nodes inside the specialists, and saw that the parent's checkpointer serves the subgraphs and that a thread's counts must be reset for each question. You met the traps: a shared reducer key added twice, a key that the parent does not declare, a subgraph that cannot run without its parent, a swallowed hand-off, and two nodes that pass work to each other for ever. All of it is tested with the scripted fake model. **Next:** lesson 12 covers MCP tools in agents: an agent that uses the tools of an MCP server.
