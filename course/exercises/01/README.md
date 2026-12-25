# Set-up and the first model call

## Concept

This course teaches you to build programs that use a large language model (LLM) with **LangChain** and **LangGraph**. An LLM is a program trained on a very large amount of text. You give it text, and it writes text back.

Lesson 1 gets your computer ready and sends the first message to a model. You will see three ideas:

- **LangChain** is a Python library. It gives every model, from every company, the same interface: you write the code once and change the model with one line.
- **Ollama** is a free tool that runs models on your own computer. Nothing leaves your machine, there is no account and there is no bill.
- **A fake model** is a stand-in that returns answers you wrote in advance. The tests in this course use fakes, so they run in a second, offline, and give the same result every time.

Why it matters: a real model is slow, its answers change from run to run, and a paid one costs money on every call. A program you can test only against a real model is a program you cannot test well. This lesson sets up both worlds from the start: a real local model for you to explore, and a fake for the tests.

```text
your code  ──►  LangChain chat model  ──►  Ollama (on your computer)  ──►  the model
tests      ──►  fake chat model (answers you scripted, nothing else runs)
```

## Theory

**Set-up.** You need three things. `npm run help`, in `course/`, shows which of them you already have and gives the next command. It changes nothing.

1. **Python 3.11 or later**, from [python.org](https://www.python.org/downloads/).
2. **This course's packages**, installed by `npm run setup` in `course/` (see the README). It makes a virtual environment, a private folder of packages for this course, so nothing is installed system-wide.
3. **Ollama**, from [ollama.com](https://ollama.com/download). After installing it, run this once, in `course/`. It starts Ollama if needed, downloads the model, and shows what to do when something is missing:

   ```sh
   npm run local-model
   ```

   `llama3.2` is a small model from the [Ollama library](https://ollama.com/library/llama3.2). It is a download of a couple of gigabytes, and it runs on an ordinary laptop. A bigger model answers better and runs more slowly. Ollama keeps a small server running in the background on port 11434, and LangChain talks to it there.

Ollama is free and local. You can finish the whole course with it and spend nothing. A paid provider (OpenAI, Anthropic and others) is optional and is never needed for the tests. If you try one, it costs money on every call, so set a spending limit with the provider first; each lesson that offers a paid model says so.

**Messages.** A chat model takes a list of messages and returns one message. Each message has a role:

| Role | LangChain class | What it is |
|---|---|---|
| `system` | `SystemMessage` | Standing instructions: who the model is and how it answers |
| `human` | `HumanMessage` | What the user says |
| `ai` | `AIMessage` | What the model says back |

The reply is an `AIMessage`. Its `.text` property is the answer as a string.

**One interface, many providers.** `init_chat_model` builds a chat model from a short name. The part before the colon is the provider, and the part after it is the model:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("ollama:llama3.2", temperature=0)
reply = model.invoke("Why is the sky blue?")   # one string becomes one human message
print(reply.text)
```

Another provider is the same line with another name (for example `"openai:..."`, which needs its own package and an API key, and costs money). Nothing else in your program changes. This is the reason to use LangChain.

**Temperature** controls how much the model varies its answer. `0` makes it pick the most likely words, so the answer is as steady as a model gets. Higher values make it more varied.

**Tokens.** A model reads and writes **tokens**, small pieces of text, often a short word or part of a word. Paid providers charge by the token; local models do not charge at all.

**Testing without a model.** `course_support.fakes.scripted("answer one", "answer two")` returns a fake chat model that replies with those strings in order. It also records every call in `model.calls`, so a test can check exactly what your code sent. LangChain's own fake models do not support tool calling, which later lessons need, so this course ships a fake that does.

## Check questions

```question
id: why-fake-model
prompt: Why do the tests in this course use a fake chat model?
options:
  - A real model is not allowed in tests
  - A fake gives the same answer every time, runs offline and costs nothing, so the test result depends only on your code
  - A fake model is more accurate than a real one
answer: A fake gives the same answer every time, runs offline and costs nothing, so the test result depends only on your code
explanation: >-
  A real model's wording changes between runs, it needs a server or an API key, and a paid one charges per call.
  A fake removes all three, so a failing test points at your code and not at the model.
```

```question
id: init-chat-model-name
prompt: In init_chat_model("ollama:llama3.2"), what do the two parts of the name mean?
options:
  - The provider (ollama), then the model (llama3.2)
  - The model (ollama), then the version (llama3.2)
  - The server address, then the port
answer: The provider (ollama), then the model (llama3.2)
explanation: >-
  The text before the colon picks the provider, the company or tool that serves the model. The text after it
  picks the model. Changing the string is how you change the provider.
```

```question
id: message-roles
prompt: Which message carries the standing instructions, such as "answer in one sentence"?
options:
  - The human message
  - The AI message
  - The system message
answer: The system message
explanation: >-
  The system message sets the model's role and rules for the whole conversation. The human message is what the
  user says, and the AI message is what the model replied.
```

```question
id: ollama-cost
prompt: What does it cost to run this course with Ollama?
answer: Nothing. Ollama is free and runs the model on your own computer. Only an optional paid provider costs money, and only if you choose one.
explanation: >-
  The model runs locally, with no account and no per-call charge. The price you pay is download size and your
  computer's speed. Paid providers charge per token, so they are optional and always labelled.
```

## Hands-on

Open **Your code**. In `main.py`, write two functions. The tests are the specification, so read `test_main.py` first.

- `make_model(name)` returns a chat model for Ollama. Use `init_chat_model` with the `"ollama:"` prefix and a temperature of `0`.
- `ask(model, question)` sends the system prompt (`SYSTEM_PROMPT`) and then the question, and returns the reply's text. It strips spaces around the question. A blank question raises `ValueError("The question must not be empty.")` and does not call the model.

Run the tests. They use a scripted fake, so they pass without Ollama.

Then try the real thing. Get Ollama and `llama3.2` ready: `npm run local-model`, in `course/`, starts Ollama if needed and downloads the model if it is missing. Your copy of `main.py` is saved in `course/.workshop/tracks/python/playgrounds/01/`. In a terminal, activate the course's virtual environment (in `course/`, run `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), go to that folder and run:

```sh
python main.py "Why is the sky blue?"
```

The answer is the real model's, so its wording can differ from run to run, and a small model sometimes gets facts wrong. That is the reason the tests check your code and not the model's wording. If the command fails with a connection error, Ollama is not running: start the Ollama app, or run `ollama serve`.

To check your whole set-up at once, run `npm run doctor` in `course/`. It checks Node.js, Python and the packages, and prints `Ready: ...` or what is missing. To see whether Ollama answers and has `llama3.2`, run `npm run doctor:python`: a missing Ollama is only a warning there, because the tests do not need it.

## Recap and next

You installed Python, the course packages and Ollama, sent a first message to a local model through `init_chat_model`, and tested the code with a fake model that needs no server. **Next:** lesson 2 covers messages, prompts and streaming, so the answer appears word by word.
