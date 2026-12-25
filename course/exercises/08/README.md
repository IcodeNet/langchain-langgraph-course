# LangGraph basics

## Concept

Every agent so far has been a loop that you did not write: `create_agent` asked the model, ran the tools, asked again and stopped when the model had nothing more to ask. That loop is a **graph**, and LangGraph is the library that runs it. Until now you used graphs that someone else drew. This lesson draws your own.

A graph here is a small program made of three things. The **state** is the data that the whole run shares: the question, the answer so far, a list of what has happened. A **node** is a Python function that reads the state, does one job and returns the changes it wants to make. An **edge** is an arrow from one node to the next, and it says what runs after the node finishes. Some edges always go to the same place. A **conditional edge** asks a small function to look at the state and choose where to go, so the run can take different paths for different inputs, or go back and repeat a node, which makes a loop.

Why it matters: when you write the graph yourself, the order of the steps is code that you can read, draw and test, and not something that a model decides. You use a model only inside the nodes where you want one. Later lessons build on exactly these pieces: lesson 9 saves the state between runs, lesson 10 pauses a graph for a person, and lesson 11 puts graphs inside graphs.

This lesson builds two graphs for the shop. The first routes a customer's question. The second asks a model for a short answer and goes round a loop until the answer is short enough, or gives up and hands the question to a person.

```text
SUPPORT GRAPH                                                      DRAFTING LOOP

START ─► clean ─► classify ─┬─ "delivery" ─► delivery ─┐           START ─► draft ─► check ─┬─ fits ───────────► END
                            ├─ "returns"  ─► returns  ─┼─► END                 ▲           ├─ too long, tries left ─┐
                            └─ "other"    ─► escalate ─┘                       └───────────┘                        │
                                                                                 too long, no tries left ─► give_up ─► END
```

## Theory

**The words of LangGraph, in plain English.** Everything below is checked against the installed packages (langgraph 1.3.5, langchain 1.7.1). The official guide is the [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api).

- **State** is the data that the nodes share. You describe it with a `TypedDict`, a Python class that lists the keys of a dictionary and the type of each value. A node does not make its own copy: LangGraph keeps one state for the run and hands the current one to each node.
- A **node** is a function that takes the state and returns a dictionary of **updates**: only the keys that it changes. It must return a dictionary, or `None` for "no change". Anything else, such as a list, raises `InvalidUpdateError`.
- A **reducer** says how an update is combined with what the state already holds. A key with no reducer is **overwritten**: the new value replaces the old one. A key marked with a reducer is **merged**: the reducer is a function of two arguments, the old value and the update, and it returns the new value. You attach it with `Annotated`, which adds a note to a type: `visited: Annotated[list[str], operator.add]` says that `visited` is a list and that updates are joined with `operator.add`, which for lists means "put the new items on the end". A node that returns `{"visited": ["clean"]}` therefore adds to the list, and the next node adds after it. Any function with two arguments works as a reducer, but not every built-in does: `Annotated[int, max]` fails with a `ValueError` when you build the `StateGraph`, because Python cannot read the signature of `max` (checked on Python 3.11 and 3.13, the versions tested here).
- An **edge** says which node runs next. `START` and `END` are two built-in names (they are the strings `"__start__"` and `"__end__"`): a run begins at `START`, and reaching `END` finishes it.
- A **conditional edge** is an edge that is chosen when the run gets there. You give it a **router**: a function that reads the state and returns a label. The graph turns the label into the next node.
- To **compile** a graph is to check it and turn it into something that you can run. You build a `StateGraph`, add nodes and edges, and call `compile()`. The result is a `CompiledStateGraph`, the same kind of object that `create_agent` returned in lessons 5 to 7. In fact an agent is a graph: `list(agent.get_graph().nodes)` is `['__start__', 'model', 'tools', '__end__']`, a `model` node and a `tools` node joined by conditional edges that go back and forth.

**Building a graph.** The core of the API is five kinds of call (the code is `build_support_graph` in the lesson):

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    question: str
    answer: str
    visited: Annotated[list[str], operator.add]

def clean(state: State) -> dict:
    return {"question": state["question"].strip(), "visited": ["clean"]}

graph = StateGraph(State)                       # 1. start from the state's shape
graph.add_node("clean", clean)                  # 2. a node: a name and a function
graph.add_edge(START, "clean")                  # 3. a normal edge: always from START to clean
graph.add_edge("clean", END)
app = graph.compile()                           # 4. check it and make it runnable
app.invoke({"question": "  Hello  "})           # 5. run it, from START to END
```

`add_conditional_edges(source, router, path_map)` adds the conditional edge. When the node `source` finishes, LangGraph calls `router(state)`. If you give a `path_map`, the router returns a label and the map says which node each label leads to: `{"delivery": "delivery", "other": "escalate"}`. Using a map keeps the router's answers (what the question is about) apart from the graph's layout (what the nodes are called). Without a map, the router must return a node name, or `END`; an unknown name is not an error, because the run just stops there, with a warning in the log. A list is a third form: `["draft", "give_up", END]` tells LangGraph, and the drawing of the graph, where the router may go. Give a path map, or write the router's return type as `Literal["draft", "give_up"]`, because without either, in this version, the drawing shows no branches from that node, so the picture is wrong, and `get_graph().edges` has no conditional edges for it.

**What `invoke` does.** `app.invoke({"question": "..."})` runs the graph from `START` and returns the final state as a dictionary, with every key. The input is the starting state. A few facts decide whether your code works, each checked against the installed version:

- A key with a reducer starts empty (`[]` for a list), so a node can add to it straight away. A key with no reducer is **absent** until a node sets it, so `state["topic"]` raises `KeyError` in the first node. Read it with `state.get("topic")`. The lesson's `make_draft_node` does that for `attempts`.
- A node that returns a key that is not in the state does not fail: the update is **silently ignored**. A typo such as `"anwser"` loses the answer without any error, so tests that check the final state are your safety net.
- Two nodes that run at the same time and write the same key, when that key has no reducer, raise `InvalidUpdateError` ("Can receive only one value per step"). A reducer is how they can both write: their updates are merged. This lesson's graphs run one node at a time, but the rule is the reason that reducers exist.
- A router that returns a label that is not in the `path_map` raises `KeyError`. Make a router total: every state gets an answer, even a state with no topic at all.
- `graph.get_graph()` describes the compiled graph: `.nodes` and `.edges` for code and tests, and `.draw_mermaid()` for text that a Mermaid viewer turns into a picture.
- Adding a node whose name is already used, or the reserved names `START` or `END`, raises `ValueError`. So does a graph with no edge from `START`.

**A step is one round of nodes.** LangGraph runs a graph in **steps**: in each step the nodes that are ready run, and their updates are applied together before the next step starts. In this lesson's graphs one node runs per step. The number of steps matters for loops.

**A loop is an edge that goes back.** The drafting graph has a conditional edge from `check` that can return `"draft"`, the node before it. That is the whole mechanism. What stops the loop is the **stop condition**, which is ordinary code in the router: `END` when the draft is approved, `"give_up"` when the tries are used up, `"draft"` otherwise. The count of tries lives in the state (`attempts`), because the state is the only thing that nodes and routers share. A loop without a stop condition does not run for ever, because LangGraph has a **recursion limit**: the number of steps after which LangGraph stops the run with `GraphRecursionError`. A run of n steps needs a limit of at least n + 1, as lesson 5 explains. You set it with `{"recursion_limit": 25}` in the config, the second argument of `invoke`; 25 is just a generous cap, because this loop takes at most 7 steps. The default is very high (10,007, LangGraph's own default in this version), so a runaway loop would run for a long time before it stopped. Use the limit as a safety net, as `ask_with_drafts` does, and the stop condition as the real rule, as lesson 5 did for agents. The error message is explained in the [recursion limit guide](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT).

**Nodes can call a model.** A node is any function, so one of them can call a model, like `draft` does with `model.invoke(messages)`. The node returns the model's text as an update. The rest of the graph stays plain Python, so you can test it without a model, and you can test the model node with the scripted fake of lesson 1. A node that needs something besides the state, such as the model, is made by a function that takes it and returns the node, like `make_draft_node(model)`. That is an ordinary Python closure (a function made inside another function, which remembers the values it was made with), and it is how this lesson hands a model to a node. The node factory `make_answer_node(name, text)` uses the same idea to make three similar nodes from one function.

**Streaming shows the steps as they happen.** `app.invoke` returns once, at the end. `app.stream(input, stream_mode="updates")` gives you a value after each step: a dictionary `{node name: update}` with the update that the node returned. You loop over it, and a screen can show "classifying..." and "answering..." while the run is still going. `stream_mode="values"` gives the whole state after each step instead, starting with the starting state. The stream modes are described in the [streaming guide](https://docs.langchain.com/oss/python/langgraph/streaming). Lesson 2 streamed the words of a model's answer; this streams the steps of a graph.

**Testing a graph.** Because nodes are functions of the state, you test them as functions: pass a dictionary, check the dictionary that comes back. Then test the graph's shape (`get_graph().nodes` and `.edges`) and run the graph with `invoke`, checking the final state and the `visited` list, which records the path. The tests of this lesson do all three, and use no model except the scripted fake.

**What to expect from a small local model.** The support graph's routing is plain Python and never fails. The drafting loop depends on the model: a small model may ignore "under 120 characters" (`MAX_REPLY_CHARS`) for all three tries (`MAX_ATTEMPTS`), and then the loop hands the question to a person, which is the behaviour you want. Ollama is free and local, so the three tries cost nothing; a paid provider charges for each call, and `MAX_ATTEMPTS` is the cap on that cost.

## Check questions

```question
id: state-and-reducer
prompt: A state has a key called visited, declared as Annotated[list[str], operator.add]. A node returns an update that sets visited to the list ["classify"] when the list already holds ["clean"]. What is visited afterwards, and what would it be without the reducer?
answer: With the reducer it is ["clean", "classify"], because the update is added to the end of the list. Without a reducer it is ["classify"], because an update overwrites the old value.
explanation: >-
  A reducer is the rule for combining the old value with an update. Without one, LangGraph replaces the value. The same
  rule is what lets two nodes that run in the same step both write to one key, because their updates are merged
  and not in conflict.
```

```question
id: what-a-node-returns
prompt: What does a node return, and what happens to a key that it returns but that is not in the state?
options:
  - A dictionary of only the keys it changes (or None for no change); an unknown key is silently ignored
  - The whole new state; an unknown key raises KeyError
  - A string with the name of the next node; an unknown key is added to the state
answer: A dictionary of only the keys it changes (or None for no change); an unknown key is silently ignored
explanation: >-
  A node returns partial updates, and LangGraph applies them to the state. Choosing the next node is the job of edges
  and routers, not of the node. An update for a key that the state does not have is dropped without an error, so a
  typo in a key name loses data quietly, which is why you test the final state.
```

```question
id: conditional-edge
prompt: What do you give add_conditional_edges, and what does LangGraph do with it?
answer: You give it the node that the edge leaves, a router function and, usually, a path map. When the node finishes, LangGraph calls the router with the state. The router returns a label, and the path map turns the label into the name of the next node (or END).
explanation: >-
  The decision is made at run time, from the state, by ordinary code. The path map keeps the router's labels (what the
  question is about) apart from the node names. A router that returns a label that is not in the map raises
  KeyError, so a router should return an answer for every state.
```

```question
id: loop-stop
prompt: The drafting graph has an edge from check back to draft. What stops the loop, and what is the recursion limit for?
options:
  - The stop condition in the router (an approved draft, or the tries used up) is the rule; the recursion limit is a safety net that raises GraphRecursionError if the rule fails
  - The recursion limit is the stop condition, so the graph always runs until it reaches the limit
  - Nothing stops the loop; LangGraph ends it when the model stops answering
answer: The stop condition in the router (an approved draft, or the tries used up) is the rule; the recursion limit is a safety net that raises GraphRecursionError if the rule fails
explanation: >-
  A loop is an edge that goes back, so the loop ends only when a router sends the run to END or somewhere else. Keep
  the count of tries in the state and check it in the router. The recursion limit, set in the config, ends a run
  that has taken too many steps, but it does so with an error, and its default is very high.
```

```question
id: invoke-or-stream
prompt: When would you use app.stream(input, stream_mode="updates") instead of app.invoke(input)?
answer: When you want to see each step as it happens, for example to show progress to a person or to log which node ran. It gives a dictionary of the node's name and its update after every step, while invoke returns only the final state, once, at the end.
explanation: >-
  Both run the same graph and reach the same final state. stream_mode="updates" exposes what each node returned, in
  order. stream_mode="values" would give the whole state after each step instead.
```

## Hands-on

Open **Your code**. In `main.py`, the settings (`MODEL_NAME`, `TOPIC_KEYWORDS`, the three fixed answers, `MAX_REPLY_CHARS`, `MAX_ATTEMPTS`, `RECURSION_LIMIT`, `DRAFT_SYSTEM_PROMPT`), the two state classes (`SupportState` and `DraftState`), `make_model`, and three helpers that look inside a graph (`node_names`, `edges_of` and `draw`) are written for you. Write thirteen pieces, in this order. The tests are the specification, so read `test_main.py` first, and read the comment above each function.

The support graph:

- `clean_node(state)` is a node that strips the question and rejects a blank one.
- `topic_of(question)` finds the topic of a question from `TOPIC_KEYWORDS`.
- `classify_node(state)` is a node that puts the topic in the state.
- `route_by_topic(state)` is the router of the conditional edge. It never fails.
- `make_answer_node(name, text)` makes a node that writes a fixed answer.
- `build_support_graph()` adds the five nodes, the normal edges and the one conditional edge, and compiles.
- `ask_support(graph, question)` runs the graph with `invoke`.
- `stream_support(graph, question)` runs it with `stream` and returns the steps.

The drafting loop:

- `make_draft_node(model)` makes a node that asks the model for a draft, or for a rewrite of the last draft.
- `check_node(state)` approves a draft that fits in `MAX_REPLY_CHARS` characters.
- `route_after_check(state)` holds the stop condition.
- `build_draft_graph(model)` builds the loop with the edge that goes back.
- `ask_with_drafts(graph, question)` runs it with a recursion limit in the config.

The folder holds a file `pytest.ini`. It makes pytest print each failure in a short form, so the output of the unfinished starter stays short. Leave it as it is. The tests use plain Python nodes and the scripted fake model, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/08/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "Where is my parcel?"
```

The program prints the graph as Mermaid text, streams the steps of the support graph, prints the final state, and then runs the drafting loop with the real model and prints every draft with its length. Try these:

- Paste the Mermaid text into a Mermaid viewer and compare the picture with the diagram in this lesson.
- Ask "Where is my parcel? I want a refund." and read the path. Then swap the order of the topics in `TOPIC_KEYWORDS` and ask again.
- Ask "What are your opening hours?" and see the question go to `escalate`.
- Change `visited` in `SupportState` to a plain `list[str]` (no `Annotated`), run it and look at the path. Only the last node's name is left, because every update overwrites.
- In `classify_node`, misspell the key `"topic"` as `"topik"`. Nothing fails, and the router sends every question to `other`.
- Set `MAX_REPLY_CHARS` to 40 and watch the drafting loop use its tries and give up. Then set `MAX_ATTEMPTS` to 1.
- Change `route_after_check` so that it never gives up, set the recursion limit in `ask_with_drafts` to 5 and see `GraphRecursionError`.

A small model may ignore the length limit, so the loop gives up more often than the lesson's scripts suggest; the graph still ends. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You drew your own graph with LangGraph. You described the state with a `TypedDict` and a reducer (`operator.add`) that adds to a list instead of overwriting it. You wrote nodes that return partial updates, joined them with normal edges from `START` to `END`, and added one conditional edge whose router and path map send a question to one of three branches. You compiled the graph, ran it with `invoke`, and watched its steps with `stream(..., stream_mode="updates")`. You built a loop as an edge that goes back, stopped it with a condition in the router that reads the count of tries from the state, and kept the recursion limit as a safety net. You saw that an agent is such a graph. All of it is tested with plain Python nodes and a scripted fake model. **Next:** lesson 9 covers persistence and memory: a checkpointer that saves the state after every step, so that a graph can resume a conversation.
