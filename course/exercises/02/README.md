# Messages, prompts and streaming

## Concept

Lesson 1 sent one question to a model and waited for the whole answer. Real programs need three more things:

- **Messages** let you describe a whole conversation, not just one question: who is speaking, and what they say.
- **A prompt template** is a message with blanks, called variables. You write it once and fill the blanks each time, so the same instructions work for every question.
- **Streaming** shows the answer as the model writes it, piece by piece, instead of after a long wait.

Why it matters: a model often takes several seconds to finish an answer. If you wait for all of it, the screen looks frozen. A streamed answer starts to appear almost at once, which is how chat apps feel fast. And a template keeps your instructions in one place, so you can test exactly what your program sends.

```text
template + values  ──►  messages  ──►  chat model  ──►  chunk, chunk, chunk ...  ──►  the full answer
 "You are a {persona}"   [system, human]               each chunk is a few characters
```

## Theory

**Messages.** A chat model takes a list of messages and returns a message. Each message has a role, the speaker:

| Role | LangChain class | What it is |
|---|---|---|
| `system` | `SystemMessage` | Standing instructions: who the model is and how it answers. It comes first. |
| `human` | `HumanMessage` | What the user says. |
| `ai` | `AIMessage` | What the model says back. |

A conversation is a list in order, for example a system message, a human message, an AI message, then the next human message. The model reads the whole list each time, which is how it "remembers" what was said earlier in the conversation. Lesson 9 covers keeping that list between runs.

```python
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage("You are a patient tutor. Answer in at most 2 sentences."),
    HumanMessage("What is a token?"),
]
reply = model.invoke(messages)   # reply is an AIMessage
print(reply.text)
```

**Prompt templates.** Writing every message by hand does not scale. A `ChatPromptTemplate` holds messages with variables in curly brackets. It is `langchain_core.prompts.ChatPromptTemplate`, documented in the [LangChain reference](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate).

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {persona}. Answer in at most {max_sentences} sentences."),
        ("human", "{question}"),
    ]
)
messages = prompt.format_messages(persona="pirate", max_sentences=3, question="What is a token?")
```

Each pair is `(role, text)`. `format_messages` fills every variable and returns a list of message objects, ready for the model. `prompt.input_variables` lists the names it needs. If you forget one, you get a `KeyError` naming it, so a typo fails loudly and does not send a half-filled prompt.

**Streaming.** `model.invoke(messages)` returns after the model has finished. `model.stream(messages)` returns straight away with an **iterator**, an object you loop over, and each step of the loop gives a **chunk**, the next small piece of the answer. A chunk is an `AIMessageChunk`, and its `.text` is the new text in that chunk.

```python
for chunk in model.stream(messages):
    print(chunk.text, end="", flush=True)   # end="" keeps the pieces on one line; flush=True shows them at once
```

Three details matter:

- A chunk is a **piece** of the answer, not the answer so far. Joining all the pieces in order gives the full text.
- A chunk can be empty. Real models often end the stream with one chunk that carries only bookkeeping, such as why the model stopped. Skip chunks with no text.
- Pieces are usually a few characters or a word, depending on the model. The scripted fake in this course streams one word at a time, so a test can check the pieces without a model.

**Streaming does not make the model faster.** The whole answer takes about as long as before. You see the start sooner, and that is what makes a program feel quick.

**Testing without a model.** `scripted("answer one")` returns a fake chat model, as in lesson 1. It records every call in `model.calls`, so a test can check the exact messages your code sent. Its `stream` method replays the scripted answer word by word, so a test can check that streaming yields more than one chunk and that the chunks join up to the full answer.

## Check questions

```question
id: system-message-first
prompt: In a list of messages for a chat model, which message holds the standing instructions, and where does it go?
options:
  - A human message, in the middle of the list
  - A system message, at the start of the list
  - An AI message, at the end of the list
answer: A system message, at the start of the list
explanation: >-
  The system message sets the model's role and rules, so it comes first and applies to everything after it.
  Human messages carry what the user says, and AI messages carry what the model said.
```

```question
id: template-variables
prompt: What does prompt.format_messages(persona="pirate", question="Hi") do when the template also needs max_sentences?
options:
  - It uses an empty string for max_sentences
  - It raises a KeyError that names max_sentences
  - It asks the model to fill in max_sentences
answer: It raises a KeyError that names max_sentences
explanation: >-
  Every variable in the template must have a value. A missing one raises an error at once, before anything is
  sent to the model, so a typo cannot silently send a half-filled prompt.
```

```question
id: what-is-a-chunk
prompt: What does one chunk from model.stream(messages) contain?
options:
  - The whole answer so far
  - The next small piece of the answer
  - The messages that were sent
answer: The next small piece of the answer
explanation: >-
  Each chunk holds only the new text. Joining the chunks in order gives the full answer. Printing a chunk
  and then the next one, with no new line between them, shows the answer growing on the screen.
```

```question
id: why-skip-empty-chunks
prompt: Why does a streaming loop skip chunks whose text is empty?
options:
  - An empty chunk means the model has failed
  - Real models often end the stream with a chunk that carries only bookkeeping, and it adds no text
  - Empty chunks are repeated from the previous chunk
answer: Real models often end the stream with a chunk that carries only bookkeeping, and it adds no text
explanation: >-
  A final chunk can hold information such as why the model stopped, with no words in it. It is not an error,
  and skipping it keeps the output and the tests clean.
```

```question
id: why-stream
prompt: What does streaming change for the person using your program?
answer: The answer starts to appear almost at once and grows as the model writes it, so the program feels faster. The whole answer does not arrive any sooner.
explanation: >-
  Streaming shows each piece when it is ready, instead of holding everything until the model has finished.
  The total time is about the same, but the wait before anything appears is much shorter.
```

## Hands-on

Open **Your code**. In `main.py`, `PROMPT` (the template) and `make_model` are written for you. Write three functions. The tests are the specification, so read `test_main.py` first.

- `build_messages(question, persona, max_sentences)` fills `PROMPT` with `format_messages` and returns the messages. It strips spaces around the question. A blank question raises `ValueError("The question must not be empty.")`.
- `stream_answer(model, question, persona, max_sentences)` builds the messages, calls `model.stream(...)` and yields the text of each chunk, skipping empty ones.
- `answer(model, question, persona, max_sentences)` joins the pieces from `stream_answer` into one string.

Run the tests. They use a scripted fake that streams word by word, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing (Ollama is free and runs on your computer). Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/02/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "Why is the sky blue?"
```

The answer appears piece by piece. Its wording can differ from run to run, and a small model sometimes gets facts wrong. That is why the tests check your code, the messages it sends and the way it joins the pieces, and not the model's wording. Try passing `persona="pirate"` to `stream_answer` in `main()` and watch the answer change. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

## Recap and next

You described a conversation as system and human messages, filled a `ChatPromptTemplate` with variables, streamed an answer chunk by chunk with `.stream()`, and tested all of it with a fake model that needs no server. **Next:** lesson 3 covers structured output, so the model returns a checked Python object instead of free text.
