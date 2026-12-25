# Structured output

## Concept

So far a model has answered in free text. Free text is easy for a person to read and hard for a program to use. Suppose a customer writes "I was charged twice this month and I need a refund today." A support tool needs to know the **category** (billing), the **priority** (high) and a one-line **summary**, as separate values it can sort, count and route. Reading those out of a sentence the model worded differently every time is fragile: one run says "Priority: High", the next says "this looks urgent".

**Structured output** asks the model for an answer in a fixed shape and hands your program a checked Python object, not a string to pick apart:

- A **schema** describes the shape: which fields exist, their types, and which values are allowed.
- **Pydantic** is the Python library that holds the schema. You write a class, and Pydantic checks any data against it.
- **Validation** is that check. Data that fits becomes an object; data that does not raises an error you can handle.

Why it matters: a model is a text writer, and text writers sometimes get the shape wrong. If the rest of your program receives a `Ticket` object that has already been checked, it can trust the fields. If the answer is wrong, you find out at once, at the edge, with an error that says which field failed, instead of three steps later with a confusing crash.

```text
free text ──► model + schema ──► raw answer ──► Pydantic check ──► Ticket(category, priority, summary)
                                                    │
                                                    └─ fails ──► error you handle: try again, or give up
```

## Theory

**A Pydantic model is the schema.** You write a class that inherits from `BaseModel` and lists its fields with types. The [Pydantic documentation](https://pydantic.dev/docs/validation/latest/concepts/models/) covers models in full.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    """A support ticket: the customer's message sorted into a category and a priority, with a short summary."""

    category: Literal["billing", "technical", "account", "other"] = Field(description="The kind of problem.")
    priority: Literal["low", "medium", "high"] = Field(description="How urgent it is for the customer.")
    summary: str = Field(min_length=1, max_length=80, description="One short sentence that says what the customer needs.")
```

- `Literal[...]` lists the only allowed values. Anything else fails validation.
- `Field(min_length=1, max_length=80)` adds rules to a string. `Field(description=...)` adds a plain-English explanation of the field.
- The class docstring and the field descriptions are not decoration. They are sent to the model as part of the schema, so the model reads them. Good descriptions improve the answers.

Creating a `Ticket` checks the data at once:

```python
Ticket(category="billing", priority="high", summary="Charged twice.")   # works
Ticket(category="shipping", priority="high", summary="Parcel is late.")  # raises pydantic.ValidationError
```

The `ValidationError` names the field (`category`) and says what was wrong (the value is not one of the allowed ones).

**`with_structured_output()` connects the schema to a model.** Every LangChain chat model has the method `with_structured_output(schema)`, but the default version works through `bind_tools`, so a model class without `bind_tools` raises `NotImplementedError` (this is why the course's fake model implements it). The method is described in the [LangChain reference](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel/with_structured_output). It returns a new runnable, an object you call with `.invoke(...)` like a model, but whose result is a `Ticket` instead of a message.

```python
extractor = model.with_structured_output(Ticket)
ticket = extractor.invoke("I was charged twice this month and I need a refund today.")
print(ticket.category, ticket.priority)   # billing high
```

**What happens under the hood.** The method does three jobs: it tells the model about the schema, it asks for an answer in that shape, and it parses the answer back into your class. How it does the first two depends on what the model supports, and the three common ways are:

| Method | How the schema reaches the model | Used when |
|---|---|---|
| Tool calling (`function_calling`) | The schema is sent as a **tool**, a function the model is allowed to call (lesson 4 covers tools). The model "calls" it, and the arguments of that call are your data. | The default for most chat models, and what the fake model in this course does. |
| JSON schema (`json_schema`) | The schema is sent as a setting that makes the server produce JSON that fits it. The reply text is that JSON. | The default for `ChatOllama`, which uses Ollama's [structured outputs](https://ollama.com/blog/structured-outputs). |
| JSON mode (`json_mode`) | The server only promises that the reply is valid JSON, not that it fits your schema, so your prompt must describe the fields. | A server that can return valid JSON but accepts neither a schema nor tools. |

Choose one with `with_structured_output(Ticket, method="json_mode")`, which works on provider classes such as `ChatOllama`; LangChain's default version ignores `method` and always uses tool calling. If you leave `method` out, LangChain uses the model's default. In every case, the last step is the same: the answer goes into `Ticket(...)`, so Pydantic checks it.

With tool calling, the steps for `model.with_structured_output(Ticket)` are: the model is **bound** to a tool named `Ticket` whose parameters are the schema (`bind_tools`), it is told it must call a tool (`tool_choice="any"`), and a parser takes the arguments of the call and builds a `Ticket` from them. You can read this in `with_structured_output` in `langchain_core/language_models/chat_models.py`.

**When the model returns bad data.** Models are not guaranteed to follow a schema, and small local models slip more often. Three things can happen:

1. **A validation error.** The data has the wrong shape, for example `category` is `"shipping"`. Pydantic raises `ValidationError`. When the answer arrives as JSON text, as with `json_schema`, a parser raises `OutputParserException` instead, with the `ValidationError` (or the JSON error) as its cause. Both are subclasses of Python's `ValueError`, so `except ValueError` catches either.
2. **`None`.** With tool calling, a model can answer in plain text and not call the tool at all. The parser then returns `None`, not an error. Check for it.
3. **Nothing wrong.** You get a `Ticket`.

The usual handling is a **retry**: ask again, and say what went wrong. Add the error message to the conversation as a new human message, so the model sees its mistake, and call it again. Limit the number of attempts, for example two, because a model that fails twice with the same prompt will often fail a third time, and every attempt costs time (and money, with a paid provider). After the last attempt, raise your own error, so the caller can decide what to do: show a message, queue the ticket for a person, or log it. Catch only the errors you expect, here `ValueError`. A bug elsewhere should not be hidden by a retry loop.

```python
messages = build_messages(text)
for attempt in range(max_attempts):
    try:
        ticket = extractor.invoke(messages)
    except ValueError as error:
        messages = [*messages, HumanMessage(f"That answer was not valid: {error}")]
    else:
        if ticket is not None:
            return ticket
raise TicketError("No valid ticket.")
```

Validation proves the shape of the data, not that it is true. A model can return a perfectly valid ticket with the wrong priority. Validation catches broken output; checking the facts is a matter of tests and evaluation, which lesson 13 covers.

**Testing without a model.** The fake from lesson 1 supports structured output. `tool_call_message("Ticket", {...})` scripts a reply in which the model calls the tool `Ticket` with those arguments, which is what a real model does under `with_structured_output`. The fake's `bindings` list records which tool names and `tool_choice` the code bound, so a test can check that the schema was used. A plain-text reply such as `scripted("It is billing.")` plays a model that ignores the schema, so `with_structured_output` returns `None`. The tests do not check what a real model would write; they check what your code does with each kind of answer.

## Check questions

```question
id: why-structured-output
prompt: Why ask a model for structured output instead of parsing its free-text answer?
options:
  - Structured output makes the model more intelligent
  - The program receives separate, checked fields it can trust, so it does not depend on how the model worded a sentence
  - Free text cannot be read by a program at all
answer: The program receives separate, checked fields it can trust, so it does not depend on how the model worded a sentence
explanation: >-
  Free text changes wording from run to run, so code that picks values out of it breaks easily. A schema fixes
  the fields and their allowed values, and validation rejects anything that does not fit. The model is no
  smarter; its answer is easier to use safely.
```

```question
id: literal-validation
prompt: The Ticket schema allows the priorities "low", "medium" and "high". The model returns the priority "urgent". What happens?
options:
  - The Ticket is created with "urgent", because the value is a string
  - Pydantic raises a ValidationError that names the priority field
  - Pydantic changes "urgent" to the closest allowed value
answer: Pydantic raises a ValidationError that names the priority field
explanation: >-
  A Literal field accepts only the values it lists. Pydantic does not guess or repair a value: it raises an
  error that says which field failed, so your code can retry or report it.
```

```question
id: how-it-works
prompt: A model supports tool calling. What does with_structured_output(Ticket) do under the hood?
options:
  - It sends the schema as a tool and requires the model to call it, then builds a Ticket from the arguments of that call
  - It trains the model on the Ticket class
  - It asks for free text and then looks for the words billing, technical and account
answer: It sends the schema as a tool and requires the model to call it, then builds a Ticket from the arguments of that call
explanation: >-
  The schema becomes the parameters of a tool named Ticket, the model must call a tool, and a parser turns the
  arguments of the call into a Ticket, which Pydantic checks. Models without tool calling use JSON schema or
  JSON mode instead, and the last step is still a Pydantic check.
```

```question
id: no-tool-call
prompt: With the tool-calling method, the model replies in plain text and never calls the Ticket tool. What does the structured runnable return?
options:
  - It raises a ValidationError
  - A Ticket with empty fields
  - None
answer: None
explanation: >-
  No tool call means no arguments to check, so there is no validation error. The parser returns None, and your
  code must treat None as a failed attempt, in the same way as a validation error.
```

```question
id: why-tell-the-model
prompt: When a retry follows a failed attempt, why add the error message to the conversation?
answer: The model sees what was wrong with its last answer, for example which field failed, so its next answer can fix it. Without that, it is likely to repeat the same mistake.
explanation: >-
  A model answers from the messages it receives. A retry with the same messages is the same question and tends
  to give the same answer. Adding the error as a human message gives it new information. Limit the attempts, so
  a model that keeps failing does not loop for ever.
```

## Hands-on

Open **Your code**. In `main.py`, the `Ticket` schema, `TicketError`, `PROMPT`, `RETRY_NOTE` and `make_model` are written for you. Write four functions. The tests are the specification, so read `test_main.py` first.

- `build_messages(text)` fills `PROMPT` with the customer's text, stripped of spaces around it, and returns the messages. A blank text raises `ValueError("The ticket text must not be empty.")`.
- `make_extractor(model)` returns `model.with_structured_output(Ticket)`.
- `extract_ticket(model, text, max_attempts=2)` builds the messages and the extractor, and calls it. An attempt fails if the call raises a `ValueError` or returns `None`. After a failed attempt it adds a human message made from `RETRY_NOTE` (with `{problem}` replaced by what went wrong) and tries again. After the last attempt it raises `TicketError`, with the original error as its cause when there is one. It does not catch other errors.
- `format_ticket(ticket)` returns one line such as `[HIGH] billing: Charged twice and wants a refund.`

Run the tests. They use a scripted fake that plays a model returning good data, bad data and plain text, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/03/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "I was charged twice this month and I need a refund today."
```

A small model usually fills the ticket correctly, and sometimes it does not: it may pick a different category, or fail validation so that a retry happens. That is why the tests check your code and not the model's choices. Try a message with no clear problem, such as "Hello", and watch what the model does. Change `Ticket` (add a category, or lower the summary limit to 20) and see how the answers and the failures change. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You described the shape of an answer with a Pydantic model, asked a model for it with `with_structured_output`, handled a validation error, a missing tool call and a failed retry, and tested all of it with a fake model that scripts good and bad answers. **Next:** lesson 4 covers tools and tool calling, so the model can ask your program to run a Python function.
