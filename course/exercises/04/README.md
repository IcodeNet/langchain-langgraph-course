# Tools and tool calling

## Concept

A model on its own can only write text. It cannot look up today's stock, check an order or add up a bill, and when it tries to answer from memory it may guess. A **tool** fixes that. A tool is a Python function that you describe to the model, so that the model can ask your program to run it.

The important word is *ask*. The model never runs your code. It writes a reply that says "please run `check_stock` with `sku="MUG-01"`", and then it waits. Your program runs the function, puts the result into the conversation, and calls the model again. The model reads the result and either asks for another tool or writes its answer. This is called **tool calling** (some providers call it function calling).

Why it matters: tools let a model use facts and actions that live outside its text, such as a database, a calculator or a web service, while your code stays in charge of what really runs. That makes tool calling the base of every agent you will build later. An agent (lesson 5) is a loop around exactly what this lesson builds by hand.

```text
question ─► model ─► reply asks for check_stock(sku="MUG-01")   ◄─ a request, not a result
                           │
              your code runs the function ─► 12
                           │
12 (a tool message) ─► model ─► "There are 12 mugs in stock."   ◄─ the final answer
```

## Theory

**A tool has three parts.** A name, a description and an argument schema (the names and types of the inputs). The model sees only these three, never the Python code. It reads the description to decide when to use the tool and the schema to decide what to pass. Schemas work as in lesson 3: a Pydantic model, or the type hints of a function.

**`@tool` makes a tool from a function.** The decorator `tool` in `langchain_core.tools` is described in the [LangChain reference](https://reference.langchain.com/python/langchain-core/tools/convert/tool) and in the [LangChain guide to tools](https://docs.langchain.com/oss/python/langchain/tools).

```python
from langchain_core.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Add two whole numbers."""
    return a + b
```

- The **name** is the function's name, `add`.
- The **description** is the docstring. It is required: a function without a docstring raises `ValueError` ("Function must have a docstring if description not provided"). Write the docstring for the model, not only for people. Say what the tool does and when to use it.
- The **argument schema** is inferred from the type hints. `add.args` is `{'a': {'title': 'A', 'type': 'integer'}, 'b': {'title': 'B', 'type': 'integer'}}`.

`add` is a tool object (a `StructuredTool`), not a plain function, so call it with `add.invoke({"a": 1, "b": 2})`. The decorator is an ordinary function call, so `tool(add_function)` does the same to a function you already have, which is what this lesson's exercise does.

**A Pydantic schema gives you more control.** Pass the class as `args_schema`, and the limits and the descriptions of the fields travel to the model and are checked when the tool runs:

```python
class PriceArgs(BaseModel):
    sku: str = Field(description="The product code, for example MUG-01.")
    quantity: int = Field(ge=1, le=100, description="How many units the customer wants, from 1 to 100.")

price_tool = tool("price_for", args_schema=PriceArgs)(price_for)
```

Here `ge=1, le=100` means "at least 1, at most 100". The first argument of `tool` is the name; the description still comes from the function's docstring. With `args_schema`, the field descriptions appear in `price_tool.args`, and a call with `quantity=0` fails the check.

**`bind_tools` tells a model which tools exist.** `model.bind_tools(tools)` returns a new runnable, an object you call with `.invoke(...)`, that sends the tools' names, descriptions and schemas along with every request. The original `model` is unchanged. You saw `bind_tools` in lesson 3: `with_structured_output` is built on it. Chat model classes implement it (the base class raises `NotImplementedError`), and each one converts the tools into the format its provider expects. For a tool, that format looks like this (from `convert_to_openai_tool`):

```python
{"type": "function", "function": {"name": "add", "description": "Add two whole numbers.",
 "parameters": {"properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"], "type": "object"}}}
```

`bind_tools` also takes an optional `tool_choice`, which asks the provider to force a tool (`"any"` means any one tool). Providers differ here, and `ChatOllama` ignores it. The reference for [`bind_tools`](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel/bind_tools) lists it.

**The model's reply holds the request.** When the model wants a tool, the `AIMessage` it returns has a non-empty `tool_calls` list. Each item is a dictionary:

```python
{"name": "add", "args": {"a": 1, "b": 2}, "id": "call_1", "type": "tool_call"}
```

`name` and `args` say what to run, and `id` identifies this request. The message's text is often empty. An empty `tool_calls` list means the model is not asking for anything: its text is the final answer. A model can also produce a request that cannot be read, for example arguments that are not valid JSON. LangChain puts those in `invalid_tool_calls`, not in `tool_calls`. The loop in this lesson does not look at them, so a real program should (and could return an error message for each, in the same way as for tool errors below).

**Running a tool gives you a `ToolMessage`.** A tool's `invoke` behaves in two ways, depending on its input:

```python
add.invoke({"a": 1, "b": 2})                                                   # 3: the plain result
add.invoke({"name": "add", "args": {"a": 1, "b": 2}, "id": "call_1", "type": "tool_call"})
# ToolMessage(content='3', name='add', tool_call_id='call_1')   (shortened)
```

If the input is a whole tool call, a dictionary whose `type` is `"tool_call"`, the tool returns a `ToolMessage`: a message that carries the result back to the model. Its `content` is the result as text, its `name` is the tool's name, and its `tool_call_id` is copied from the request. The `ToolMessage` documentation says the id is "used to associate the tool call request with the tool call response", so when the model asks for two tools in one reply, it can tell which answer belongs to which request. The tool calls in `AIMessage.tool_calls` always have `type` set to `"tool_call"`, so passing one to `invoke` returns a message. A `ToolMessage` also has a `status`, `"success"` or `"error"`.

**The loop.** You call the model, add its reply to the conversation, and if the reply has tool calls, run each one and add its `ToolMessage`. Then you call the model again with the longer conversation:

```text
system  ─ the instructions
human   ─ "How many mugs are in stock, and what do 3 cost?"
ai      ─ tool_calls: check_stock(sku="MUG-01")         id call_1
tool    ─ "12"                                           tool_call_id call_1
ai      ─ tool_calls: price_for(sku="MUG-01", quantity=3) id call_2
tool    ─ "£25.50"                                       tool_call_id call_2
ai      ─ "There are 12 mugs, and 3 cost £25.50."        no tool calls: the answer
```

The model has no memory of its own between calls. The conversation, passed in full each time, is its only memory. That is why every `AIMessage` and every `ToolMessage` is added to the list.

**Stop after N steps.** A loop that runs until the model stops asking for tools can run for ever: a confused model may ask for the same tool again and again, and every step costs time (and money, with a paid provider). So the loop has a limit, `max_steps`, and raises an error of its own when the limit is reached, so the caller can decide what to do.

**Tools fail, and the loop must not.** Three things go wrong, and all three come from the model, which writes the request:

1. **The arguments are invalid.** The model passes `quantity=0` or text instead of a number. The tool checks its arguments against the schema, and `invoke` raises a Pydantic `ValidationError` (a subclass of `ValueError`).
2. **The tool itself fails.** For example, `check_stock("MUG-1")` raises `ValueError` because there is no such product. An exception from the function's code reaches the caller of `invoke`.
3. **The tool does not exist.** A model can ask for a name you never gave it. Your dictionary of tools has no such key.

Letting any of these crash the program is the wrong choice: the model could correct a typo in a product code if it knew about it. So catch the error and answer the request with a `ToolMessage` that has `status="error"` and the error text as content, with the same `tool_call_id`. The model reads the text and tries again, or tells the user. Catch `Exception` and not everything: a `KeyboardInterrupt` (a person pressing Ctrl+C) must still stop the program.

LangChain can also do this inside the tool. A tool raises `ToolException`, and if its `handle_tool_error` setting is on (for example `StructuredTool.from_function(..., handle_tool_error=True)`; the `@tool` decorator does not take that argument), the tool returns an error `ToolMessage` by itself. The same applies to invalid arguments with `handle_validation_error`. The exercise catches the errors in the loop instead, because that works for every tool, including ones you did not write.

**What a tool result is.** It is text that the model reads. If a tool returns data from outside, such as a web page, a file or a customer's message, that data can contain sentences that look like instructions, and a model may follow them. Treat tool output as untrusted, and keep decisions that matter, such as spending money or deleting data, in your code. Lesson 6 covers asking a person to approve a risky tool.

**What to expect from small local models.** Models that run on a laptop are weaker at tool calling than the large paid ones. They may skip a tool and guess, pick the wrong tool, mistype an argument or ask for a tool again after they have the answer. The loop above, with its error messages and its step limit, is what makes that survivable. Ollama's [tool calling documentation](https://docs.ollama.com/capabilities/tool-calling) explains the feature. Before you try a different model, check on its page in the Ollama library that it supports tools.

**Testing without a model.** The fake model from lesson 1 plays the model's side of the loop. `tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="call_1")` is a scripted reply that asks for a tool, and `scripted("There are 12.")` is a final answer. For a reply with two requests, build the message yourself: `AIMessage(content="", tool_calls=[...])`. The fake does not decide anything: it returns the next scripted reply whatever the tools are, and it does not check that the arguments fit a schema. That is the point. The tests check what your code does with each reply, and the fake's `bindings` list records which tools your code bound. A real model's choices are for you to try by hand.

## Check questions

```question
id: who-runs-the-tool
prompt: A model "calls" the tool check_stock. What actually happens?
options:
  - The model runs the Python function itself, on its own server
  - The model's reply names the tool and its arguments, and your program runs the function
  - LangChain guesses the answer and tells the model
answer: The model's reply names the tool and its arguments, and your program runs the function
explanation: >-
  A model only writes messages. A tool call is a request inside an AIMessage (its tool_calls list). Your
  program decides whether and how to run it, and sends the result back as a ToolMessage. That is why your code
  stays in control of what really runs.
```

```question
id: why-the-docstring
prompt: Why should the docstring of a tool say what the tool does and when to use it?
options:
  - Python needs a docstring to run any function
  - The docstring is sent to the model as the tool's description, and the model reads it to decide when to use the tool
  - The docstring is the code that the model runs
answer: The docstring is sent to the model as the tool's description, and the model reads it to decide when to use the tool
explanation: >-
  The model never sees the function's code. It sees the name, the description and the argument schema. A vague
  description leads to a tool being skipped or used at the wrong time. The @tool decorator also refuses a
  function with no docstring and no description.
```

```question
id: matching-ids
prompt: Why must a ToolMessage carry the same tool_call_id as the tool call that it answers?
answer: The id pairs each result with its request. When one reply asks for several tools, the model uses the ids to tell which result belongs to which call.
explanation: >-
  A tool call has an id, and the ToolMessage that answers it must carry the same id as its tool_call_id.
  Without the pairing, two results in one turn could be confused. Passing the whole tool call to the tool's invoke copies the id for you.
```

```question
id: error-as-message
prompt: The model asks for check_stock with the product code "MUG-1", which does not exist, and the function raises ValueError. What should the loop do?
options:
  - Let the exception end the program, because the model made a mistake
  - Answer the request with a ToolMessage that has status "error" and the error text, and call the model again
  - Ignore the request, and call the model again without an answer
answer: Answer the request with a ToolMessage that has status "error" and the error text, and call the model again
explanation: >-
  The error text ("Unknown SKU 'MUG-1'. Known SKUs: ...", where a SKU is a stock keeping unit, the shop's product code) is exactly what the model needs to correct itself.
  Crashing throws the conversation away, and ignoring the request leaves a call with no answer. The message
  keeps the tool_call_id of the request, so the conversation stays valid.
```

```question
id: why-max-steps
prompt: Why does the loop stop after a fixed number of steps, even though the model usually answers after one or two?
answer: A model can keep asking for tools, for example the same tool again and again, and an unlimited loop would never end and would keep costing time, and money with a paid provider. A limit turns that into an error the caller can handle.
explanation: >-
  Nothing in tool calling guarantees that the model ever writes a final answer. Small models in particular can
  repeat a request. A step limit, with an error of its own when it is reached, keeps the worst case small and
  visible instead of silent.
```

## Hands-on

Open **Your code**. In `main.py`, the shop data (`STOCK` and `PRICES_PENCE`: for each SKU, the shop's product code or "stock keeping unit", the units in stock and the price of one unit in pence, hundredths of a pound), `PriceArgs`, the plain functions `check_stock` and `price_for`, `ToolLoopError`, `SYSTEM_PROMPT` and `make_model` are written for you. Write five functions. The tests are the specification, so read `test_main.py` first.

- `make_tools()` returns two tools in this order: `check_stock`, with the schema inferred from its type hints, and `price_for`, with `PriceArgs` as `args_schema`. Both take their descriptions from their docstrings.
- `describe_tools(tools)` returns one line per tool, `name(argument, argument): description`, made from the tool's `name`, `args` and `description`. It is what the model is told.
- `make_tool_model(model, tools)` returns the model with the tools bound, using `bind_tools`.
- `run_tool_call(tools_by_name, call)` runs one tool call and returns the `ToolMessage` for it, with the call's `id` as its `tool_call_id`. An unknown tool name becomes an error message that starts with `Unknown tool` and lists the tools that exist. An exception from the tool, including a failed argument check, becomes an error message that starts with `Error:`. Both have `status="error"`. Nothing the model asks for crashes the function.
- `run_tool_loop(model, tools, question, max_steps=4)` strips the question (a blank one raises `ValueError("The question must not be empty.")`), starts the conversation with a system message made from `SYSTEM_PROMPT` and a human message, binds the tools once, and repeats up to `max_steps` times: call the model, add its reply, and, if the reply has tool calls, run each one with `run_tool_call` and add the results in order. A reply with no tool calls ends the loop, and the function returns the whole conversation. If the model still asks for tools after the last step, raise `ToolLoopError`.

Run the tests. They use a scripted fake that plays a model that asks for tools, makes mistakes and recovers, so they pass without Ollama.

Then try the real thing. This lesson uses the model `llama3.2`, a small free model from the Ollama library, named by `MODEL_NAME` near the top of `main.py`. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer; the download is a couple of gigabytes). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/04/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "How many MUG-01 are in stock, and what do 3 of them cost?"
```

The program prints each tool request, each tool result and the final answer. A small model usually asks for the right tools, and sometimes it does not: it may skip a tool and guess, or mistype a product code, which you can see in the `tool says:` lines as an error that the model then reacts to. Try a question that needs no tool, such as "Hello", and one with a product that does not exist, such as "How many of ABC-99 are in stock?". Add a tool of your own (for example one that returns the shop's opening hours), add it to `make_tools`, and ask about it. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

Read the numbers in the answer, not only the tool lines. In the course's live runs with `llama3.2` (their reports are in `docs/live-runs/`), the model asks for both tools with the right arguments, `price_for` returns £25.50, and the answer is "Three MUG-01 cost £25.50 each." £25.50 is the price of all three (`PRICES_PENCE` holds 850 pence, £8.50, for one mug), so every tool call succeeds and the answer is still wrong. A program that ends without an error has not proved that its answer is right.

## Recap and next

You described Python functions to a model as tools, with `@tool` and with a Pydantic schema, bound them with `bind_tools`, read the requests in `AIMessage.tool_calls`, ran them and answered each with a `ToolMessage` that carries the same `tool_call_id`, and wrote a loop that stops after a set number of steps and turns tool errors into messages the model can read. All of it is tested with a fake model that scripts the requests. **Next:** lesson 5 covers the first agent, which runs this loop for you with `create_agent`.
