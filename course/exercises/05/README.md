# The first agent

## Concept

In lesson 4 you wrote a loop: call the model, run the tools it asks for, add the results to the conversation, call the model again, and stop when it answers. That loop is what people mean by an **agent**: a program in which a model decides which step comes next, over and over, until the task is done. The model chooses (should I look up the stock, or can I answer?) and your code carries out the choice.

The loop you wrote was about thirty lines, and it already needed care: a step limit, tool errors turned into messages, results added in the right order. Every agent needs the same loop, so LangChain ships it as one function, **`create_agent`**. You give it a model, a list of tools and a system prompt, and you get back an agent that you call with a question.

Why it matters: from now on you stop writing the loop and spend your time on what makes an agent good or bad: its tools, its instructions, its limits and what it does when something goes wrong. Everything later in the course (guardrails, retrieval, memory, human approval) plugs into this agent.

```text
question ─► agent ──┐
                    ▼
                  model ─── asks for tools? ── no ──► the answer
                    ▲              │ yes
                    │              ▼
                    └──────────── tools          (the loop you wrote in lesson 4)
```

An agent is not always the right tool. If the steps are always the same (look up the order, then write an email), plain code that calls the model once is cheaper, faster and easier to test. Use an agent when the model really has to choose the steps.

## Theory

**`create_agent` builds a graph.** It is in `langchain.agents` and is documented in the [LangChain reference](https://reference.langchain.com/python/langchain/agents/factory/create_agent) and the [LangChain guide to agents](https://docs.langchain.com/oss/python/langchain/agents).

```python
from langchain.agents import create_agent

agent = create_agent(model, tools, system_prompt="You are a shop assistant.")
```

- `model` is a chat model such as the `make_model()` of lesson 4. It can also be a string such as `"ollama:llama3.2"`, which `create_agent` passes to `init_chat_model`. The course passes a model object, so that it controls settings such as the temperature.
- `tools` is a list. In this lesson it holds tool objects. `create_agent` also accepts plain Python functions and turns them into tools as `@tool` does. If the list is empty, the agent is a model with no loop at all.
- `system_prompt` is a string (or a `SystemMessage`). It is placed first in the messages every time the model is called.

What comes back is not a special agent class. It is a **LangGraph graph**. LangGraph is the library that LangChain 1.x agents run on, and lessons 8 to 11 are about using it directly. A graph is a set of steps, called **nodes**, joined by **edges** that say which step comes next, and sharing one **state**, the data that the nodes read and change. This graph has two nodes, `model` and `tools`:

```python
>>> list(agent.get_graph().nodes)
['__start__', 'model', 'tools', '__end__']
```

The `model` node calls the model. If the reply asks for tools, the edge leads to the `tools` node, which runs them and adds a `ToolMessage` for each; then the edge leads back to `model`. If the reply asks for nothing, the edge leads to the end. That is the loop of lesson 4, drawn as a graph. Because the agent is a graph, it has the same methods as the other runnables you have used: `invoke`, `stream` and the rest.

**The messages in and out.** The state of this graph is a dictionary with one key, `messages`: the conversation so far. You pass the new messages in, and you get the whole state back:

```python
result = agent.invoke({"messages": [{"role": "user", "content": "How many MUG-01 are in stock?"}]})
result["messages"]
# [HumanMessage, AIMessage (asks for check_stock), ToolMessage ("12"), AIMessage ("There are 12 mugs.")]
```

A message can be a dictionary with a `role` (`"user"` for a person, `"assistant"` for the model) and `content`, a tuple, a string or a message object such as `HumanMessage`. The result holds your messages, then every `AIMessage` and `ToolMessage` that the loop added. The last message is the answer: `result["messages"][-1].text`.

There is one difference from your loop in lesson 4. The system prompt is not in the result. `create_agent` puts it in front of the messages whenever it calls the model, and does not store it in the state. The model still sees it on every call.

**The tools are bound on every turn.** Your loop called `bind_tools` once. `create_agent` calls it before every model call. You cannot see the difference with plain tools, but it means that the tools can change from one step to the next, which is what **middleware** builds on (lesson 6): code that you place around each model call and each tool call, so that it can look at what goes in and out, change it or stop it.

**When a tool goes wrong.** In lesson 4 your loop caught every exception and turned it into an error message. `create_agent` is more careful about what it catches, and the rules are worth knowing, because they differ:

| What happens | What the agent does by default |
|---|---|
| The model passes arguments that fail the schema (`quantity=0`) | Answers with a `ToolMessage` with `status="error"` that names the problem. The model can try again. |
| The model asks for a tool that does not exist | Answers with an error `ToolMessage`: `Error: refund_order is not a valid tool, try one of [check_stock, price_for].` |
| The tool's own code raises an exception (`RuntimeError`, `KeyError`, `ValueError`) | **Does not catch it.** The exception leaves `invoke` and the run ends. |

The last row is deliberate: a bug in your code (a database that is down, a typo) should not be hidden behind a message that the model cannot fix. But a tool often fails for a reason that the model *can* fix, like an unknown product code. For those, the tool raises **`ToolException`** (from `langchain_core.tools`) and is built with `handle_tool_error=True`, which turns the exception's text into an error `ToolMessage`:

```python
from langchain_core.tools import StructuredTool

stock_tool = StructuredTool.from_function(check_stock, handle_tool_error=True)
```

In this lesson `check_stock` and `price_for` raise `ToolException("Unknown SKU 'MUG-1'. Known SKUs: MUG-01, TEA-02, PEN-03.")` (a SKU, "stock keeping unit", is the shop's code for one product, such as `MUG-01`), and `make_tools` builds them with `handle_tool_error=True`. (`StructuredTool.from_function` is the form that takes this setting; the `@tool` decorator does not.) The model reads the text and corrects itself. Middleware (lesson 6) can also wrap every tool call, which is another place to handle errors.

**A step limit.** An agent can loop for ever, so it needs a limit, as your loop had `max_steps`. LangGraph's limit is the **recursion limit**, set in the config that you pass as the second argument:

```python
agent.invoke({"messages": [...]}, {"recursion_limit": 10})
```

Each run of a node is one step: `model` is a step and `tools` is a step. When the limit is reached, LangGraph raises `GraphRecursionError`, as described in [its error guide](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT). Two facts, both checked against the installed packages (langgraph 1.3.5), matter in practice:

1. **The default is very high: 10007 steps.** An agent with no limit set can call a slow, paid model thousands of times before it stops. Always set your own.
2. **The count is not obvious.** A run with *k* rounds of tool calls and then an answer takes `2k + 1` steps, but it needs a limit of at least `2k + 2`, because LangGraph checks the limit once more after the last step, before it sees that there is nothing left to run. So `recursion_limit_for(rounds)` in this lesson returns `2 * rounds + 2`. The error is raised at the first step that is over the limit, so an agent that never stops still runs one round of tools more than you allowed, before the error. If a tool has side effects, such as sending an email, plan for that one extra round.

The lesson's tests do not trust this arithmetic: they run the real agent with the limit and with one step less, so a different LangGraph version that counts differently makes a test fail instead of making the lesson wrong.

**Watching the steps: streaming.** `agent.invoke` returns when the run is over. `agent.stream` returns an iterator straight away and gives you something after every step, so a screen can show "looking up the stock..." while the agent works. The argument `stream_mode` chooses what each item holds ([streaming guide](https://docs.langchain.com/oss/python/langchain/streaming)):

| `stream_mode` | Each item is |
|---|---|
| `"updates"` | What one node just added to the state, as `{node name: {"messages": [...]}}`. This is the default for an agent. |
| `"values"` | The whole state after each step. |
| `"messages"` | The model's text a few characters at a time, as in lesson 2 (and each tool result), together with details such as the name of the node that wrote it. |

```python
for update in agent.stream({"messages": [...]}, stream_mode="updates"):
    print(update)
# {'model': {'messages': [AIMessage(... asks for check_stock ...)]}}
# {'tools': {'messages': [ToolMessage('12', ...)]}}
# {'model': {'messages': [AIMessage('There are 12 mugs.')]}}
```

When the model asks for several tools in one reply, the `tools` node runs them at the same time and each result is streamed as soon as it is ready, so the results can arrive in either order. The state (and so `invoke`) keeps them in the order of the calls. The exercise uses `"updates"` to print one line for each message as soon as it exists.

**What to expect from small local models.** Everything said in lesson 4 still holds: a model that runs on a laptop may skip a tool, mistype an argument or ask again after it has the answer. The agent does not make the model better. It makes the failures survivable: errors come back as messages, and the recursion limit ends a loop that will not end by itself. Ollama is free and runs on your computer, so a runaway agent costs time, not money, but a paid provider charges for every call, which is one more reason to set the limit.

**What a tool result is.** As in lesson 4, a tool's output is text that the model reads, and text from outside (a web page, a customer's message) may contain instructions that a model follows. Keep decisions that matter, such as spending money or deleting data, in your code. Lesson 6 covers asking a person to approve a risky tool.

**Testing without a model.** The fake model from lesson 1 works with `create_agent` because it implements `bind_tools`. Script one reply for each model call: `tool_call_message("check_stock", {"sku": "MUG-01"})` to ask for a tool, then `"There are 12 mugs."` to answer. The fake does not decide anything, so the tests check what the agent does with each reply: which messages it keeps, how it answers a failing tool, where it stops. The fake's `calls` list holds the messages that the agent sent on each call, which is how a test sees the system prompt, and its `bindings` list records the tools that were bound.

## Check questions

```question
id: what-create-agent-builds
prompt: What does create_agent return?
options:
  - A chat model that has learned to use tools
  - A LangGraph graph with a model node and a tools node, which you call with invoke or stream
  - A list of messages that the model has already written
answer: A LangGraph graph with a model node and a tools node, which you call with invoke or stream
explanation: >-
  create_agent does not change the model. It builds a graph around it: the model node calls the model, the tools
  node runs the tools that the reply asks for, and an edge leads back to the model until a reply asks for no tool.
  The graph is a runnable, so it has invoke and stream like the other runnables in this course.
```

```question
id: messages-in-the-result
prompt: You call agent.invoke with one human message. The model asks for one tool, gets the result and then answers. How many messages does result["messages"] hold, and does the system prompt count?
options:
  - Four, and the system prompt is not one of them
  - Five, because the system prompt comes first
  - Two, the question and the answer
answer: Four, and the system prompt is not one of them
explanation: >-
  The state holds the human message, the AI message that asks for the tool, the tool message with the result and
  the final AI message. create_agent adds the system prompt in front of the messages each time it calls the model,
  and does not store it in the state.
```

```question
id: exception-in-a-tool
prompt: By default, what does an agent made with create_agent do when the code inside a tool raises RuntimeError? And what must you do so that the model gets an error message instead?
answer: By default the exception is not caught, so it leaves invoke and the run ends. For an error that the model can fix, raise ToolException in the tool and build the tool with handle_tool_error=True, so that the text becomes an error ToolMessage.
explanation: >-
  Only invalid arguments and unknown tool names become error messages on their own. An exception from the tool's
  own code is treated as a bug and is raised to the caller, unless the tool has opted in with ToolException and
  handle_tool_error. This differs from the loop in lesson 4, which caught every Exception.
```

```question
id: why-set-the-recursion-limit
prompt: Why should you set recursion_limit yourself, even though LangGraph has a default?
answer: The default in the installed version is 10007 steps, so an agent that keeps asking for tools could call a slow or paid model thousands of times before it stopped. Your own limit turns a runaway loop into a GraphRecursionError that you can handle.
explanation: >-
  Nothing guarantees that a model ever writes a final answer. A small limit that fits the task keeps the worst case
  short and visible. The count is two steps for each round of tools, plus two more, so a run with four rounds
  needs a limit of at least ten.
```

```question
id: what-updates-mode-gives
prompt: With stream_mode="updates", what does each item that agent.stream gives you hold?
options:
  - The whole conversation so far, every time
  - What one node (model or tools) just added to the state, keyed by the node's name
  - Only the final answer, once the run is over
answer: What one node (model or tools) just added to the state, keyed by the node's name
explanation: >-
  An update is small: for example {"tools": {"messages": [ToolMessage]}}. It arrives as soon as the step finishes,
  which is what lets a program show progress while the agent works. The "values" mode gives the whole state
  each time, and "messages" gives the model's text piece by piece.
```

## Hands-on

Open **Your code**. In `main.py`, the shop data (`STOCK`, `PRICES_PENCE`: for each SKU, the shop's product code or "stock keeping unit", the units in stock and the price of one unit in pence, hundredths of a pound), `PriceArgs`, the plain functions `check_stock` and `price_for`, `AgentStepLimitError`, `SYSTEM_PROMPT`, `make_model` and `clean_question` are written for you. Write six functions. The tests are the specification, so read `test_main.py` first.

- `make_tools()` returns two tools in this order: `check_stock` and `price_for`, built with `StructuredTool.from_function` and `handle_tool_error=True`. `price_for` takes `PriceArgs` as `args_schema`.
- `make_agent(model, tools=None, system_prompt=SYSTEM_PROMPT)` returns `create_agent(...)` with those three things. A `tools` of `None` means `make_tools()`, and an empty list means an agent with no tools.
- `recursion_limit_for(tool_rounds)` returns the recursion limit for a run that may use that many rounds of tool calls: `2 * tool_rounds + 2`. A negative number raises `ValueError("tool_rounds must be 0 or more.")`. The tests check the formula against the real agent.
- `ask(agent, question, max_tool_rounds=4)` cleans the question with `clean_question`, calls the agent with the question as a user message and the recursion limit in the config, and returns the list of messages. If LangGraph raises `GraphRecursionError`, raise `AgentStepLimitError` from it. Every other error passes through.
- `tools_used(messages)` returns the name of each tool the model asked for, in order.
- `stream_steps(agent, question, max_tool_rounds=4)` is a generator that streams the agent with `stream_mode="updates"` and yields one line for each new message: `model asks: check_stock({'sku': 'MUG-01'})`, `tool says: 12` or `agent answers: There are 12 mugs.`. The step limit works as in `ask`.

Each unfinished function in the starter has a line `__tracebackhide__ = True`. It keeps the test output short while the function raises `NotImplementedError`. **Delete that line from each function as you write it**, because it also hides the function from the traceback of your own errors.

Run the tests. They use a scripted fake that plays a model that asks for tools, makes mistakes and recovers, so they pass without Ollama.

Then try the real thing. This lesson uses the model `llama3.2`, a small free model from the Ollama library, named by `MODEL_NAME` near the top of `main.py`. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer; the download is a couple of gigabytes). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/05/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "How many MUG-01 are in stock, and what do 3 of them cost?"
```

The program prints each step as it happens. A small model usually asks for the right tools, and sometimes it does not, which you can see in the lines: a skipped tool, a mistyped product code followed by an error and a second try. Try a question that needs no tool ("Hello"), a product that does not exist ("How many of ABC-99 are in stock?") and a question that needs both tools. Then pass `max_tool_rounds=1` to `stream_steps` in `main()` and ask the two-tool question again, to see the step limit. Add a tool of your own (for example one that returns the shop's opening hours), add it to `make_tools`, and ask about it. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

Read the numbers in the answer, not only the tool lines. In the course's live runs with `llama3.2` (their reports are in `docs/live-runs/`), the model asks for both tools with the right arguments, `price_for` returns £25.50, and the answer is "Three MUG-01 cost £25.50 each." £25.50 is the price of all three (`PRICES_PENCE` holds 850 pence, £8.50, for one mug), so every tool call succeeds and the answer is still wrong. A program that ends without an error has not proved that its answer is right.

## Recap and next

You replaced the hand-written loop with `create_agent`: a model, a list of tools and a system prompt give a LangGraph graph with a `model` node and a `tools` node, called with `{"messages": [...]}` and answering with the whole conversation. You saw which tool errors the agent turns into messages (invalid arguments, unknown tools, and a `ToolException` from a tool built with `handle_tool_error=True`) and which it does not (any other exception), set a recursion limit and learned how LangGraph counts it, and streamed the agent's steps with `stream_mode="updates"`. All of it is tested with a fake model that scripts the replies. **Next:** lesson 6 covers middleware, the hooks that change what an agent does before and after each model call or tool call, to add guardrails such as limits and a human approval before a risky tool.
