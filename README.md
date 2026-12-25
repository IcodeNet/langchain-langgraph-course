# LangChain and LangGraph: build LLM apps and agents in Python

A hands-on course for developers who write Python and want to build programs that use a large language model (LLM, a program that writes text when you give it text). It teaches **LangChain 1.x**, a library that gives every model the same interface and builds agents, and **LangGraph 1.x**, a library that runs agents as graphs that can pause, save their state and resume.

The 16 lessons build from a first model call to a capstone: a support agent that combines retrieval, tools, memory and human approval. Every lesson connects a concept, check questions with explained answers, working code and automated tests, in [Icode Workshop](https://github.com/IcodeNet/Icode-workshop), the course engine. You run the course on your own computer or in a GitHub codespace.

**Free to run.** The lessons use a free model on your own computer through [Ollama](https://ollama.com/download). The tests use fake models that return answers written in advance, so they need no model, no API key and no network. A paid provider is optional, always labelled with its cost, and never needed to finish the course.

> **Liked the course? We run it as a training workshop for your team.** The iCode team teaches it as a two-day training workshop, led by the team, on your own machines. We also offer a fixed-price **AI Engineering Assurance Audit** of an AI system you already run (from £4,500 + VAT, the UK sales tax), with a [sample report](https://icode.net/ai-assurance/sample-report/) you can read first. See [icode.net/training](https://icode.net/training/) and [icode.net/ai-assurance](https://icode.net/ai-assurance/), or write to [byron@icode.net](mailto:byron@icode.net).

## What it looks like

These are real captures of the course as it runs today in Icode Workshop, in a browser window 1,600 pixels wide.

![The course home page: the list of 16 lessons and the recap in Module 1, each with a circle that fills in as you finish it, and a Start the course button.](docs/screenshots/course-home-modules-and-lessons.webp)

*The course home: every lesson in order, with your progress beside each one.*

![Lesson 4, Tools and tool calling: the lesson text on the left and, on the right, the workbench with the starter code in main.py and a Run tests button.](docs/screenshots/lesson-04-beside-its-workspace.webp)

*A lesson beside its workbench: you read on the left and write your code on the right.*

![Lesson 5, The first agent, after the step's code is complete: the Test results panel says Tests passing, and the step's badge reads Your code: passing.](docs/screenshots/lesson-05-tests-passing.webp)

*A step's tests passing: the tests use fake models, so they need no model, no API key and no network.*

![A check question in lesson 4 answered correctly: answer B is marked as the correct answer, and a Why section explains that a model only writes messages and your program runs the tool.](docs/screenshots/lesson-04-check-question-answered.webp)

*A check question answered: each answer comes with an explanation of why it is right.*

![Lesson 16, the capstone: the lesson explains the support agent you build from the earlier lessons, beside the starter code that wires it together.](docs/screenshots/lesson-16-capstone.webp)

*The capstone, lesson 16: one support agent that brings together retrieval, tools, memory and human approval.*

## The lessons

All 16 lessons are written. The outline, with each lesson's learning goal, is kept in [`course/outline/`](course/outline/README.md).

| # | Lesson | You build | Status |
|---|---|---|---|
| 1 | Set-up and the first model call | Ollama running; a first chat with a local model | Written |
| 2 | Messages, prompts and streaming | A chat that streams its answer | Written |
| 3 | Structured output | An answer returned as a checked Python object | Written |
| 4 | Tools and tool calling | A model that calls a Python function | Written |
| 5 | The first agent | An agent with `create_agent` and two tools | Written |
| 6 | Middleware | Guardrails: masking personal data, limits, and a human approval before a risky tool | Written |
| 7 | Retrieval and RAG | A question-answering bot over a small document set | Written |
| 8 | LangGraph basics | A graph with state, nodes and edges | Written |
| 9 | Persistence and memory | Checkpoints, resuming a conversation, long-term memory | Written |
| 10 | Human in the loop | Interrupts: the graph pauses for a person and resumes | Written |
| 11 | Multi-agent graphs | A supervisor with two specialist subgraphs | Written |
| 12 | MCP tools in agents | An agent that uses an MCP server's tools | Written |
| 13 | Testing and evaluation | Fake models, a golden set of questions, scoring | Written |
| 14 | Observability | Tracing on a local, free stack, with redaction | Written |
| 15 | Running it as a service | The support bot as a service on your laptop | Written |
| 16 | Capstone | A support agent combining RAG, tools, memory and human approval | Written |

Module 1 ends with a recap step, [Recap: what we learned](course/exercises/17/README.md), which goes back over what each of the 16 lessons solved and what changes in production. It has no hands-on.

RAG is retrieval-augmented generation: answering from your own documents. MCP is the Model Context Protocol, a standard way to plug tools into an agent.

## What you need

- **Python 3.11 or later**, from [python.org](https://www.python.org/downloads/).
- **Node.js 22.13 or later**, with npm, because Icode Workshop runs on Node.js. You write Python; Node.js only runs the course engine.
- **Git.**
- **Ollama** (optional for the tests, needed to try a real model): [ollama.com/download](https://ollama.com/download). Then run `npm run local-model` in `course/`: it starts Ollama if needed and downloads `llama3.2`, once. The model is a download of a couple of gigabytes and runs on an ordinary laptop.

## Run it locally

```sh
git clone https://github.com/IcodeNet/langchain-langgraph-course.git
cd langchain-langgraph-course/course
npm run help     # shows the set-up step by step; it only looks, so run it whenever you are unsure
npm run setup    # installs the pinned Icode engine, then makes a Python virtual environment in course/.venv
npm run doctor   # checks the engine, Node.js, npm, Python and the pinned packages
```

`npm run doctor` prints one line: `Ready: ...` when every check passes, or the checks that failed. It includes the Python checks of `npm run doctor:python`, which also says whether Ollama answers. A missing Ollama is only a warning, because the tests do not need it, so to see that line run `npm run doctor:python`, or `npm run doctor -- --json` for every check in full.

`npm run setup` installs the exact package versions from [`requirements.lock`](requirements.lock). A virtual environment is a private folder of Python packages, so nothing is installed system-wide. The course's `.venv` is put first on the path for every course command; to use it in your own terminal, run `source .venv/bin/activate` (`.venv\Scripts\activate` on Windows).

## Run it in Icode Workshop

```sh
cd course
npm start        # opens the workshop at http://127.0.0.1:5173
```

Pick a lesson, edit **Your code** (`main.py`), then choose **Run tests**. The tests run with `pytest` inside the course's virtual environment, using fake models. Your work and progress are saved in `course/.workshop/` (git-ignored). **Reset your code to the starter** restores the starter and keeps a backup.

New to Icode Workshop? Watch the narrated walkthrough, filmed with this course: the [90-second version](https://github.com/IcodeNet/Icode-workshop/blob/main/docs/video/workshop-how-it-works-90s.mp4) or the [full 3-minute tour](https://github.com/IcodeNet/Icode-workshop/blob/main/docs/video/workshop-how-it-works-3min.mp4) of lessons, check questions, tests, reset, compare and the rest. The voice is AI-generated.

To update, run `git pull && npm start` in `course/`.

### Run it in the cloud (GitHub Codespaces)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/IcodeNet/langchain-langgraph-course)

The dev container comes with Node.js 22, Python 3.12 and Git. When the codespace is created it runs `cd course && npm run setup`; each time a client attaches, the workshop starts and opens in a browser tab (port 5173). Keep the forwarded ports private, the default.

Ollama is not installed in the codespace, because the tests do not need it. To try a real model there, run `bash .devcontainer/install-ollama.sh`. A codespace has no graphics card, so a model answers slowly; running Ollama on your own computer is faster. A codespace runs under your own GitHub account and uses its monthly allowance ([how Codespaces use is measured](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces)). Stop it when you take a break and delete it when you finish, after pushing your work.

## Free and paid

| | Cost | Notes |
|---|---|---|
| Ollama and a local model | **Free** | Runs on your computer. No account, no key, no per-call charge. The price is the download size and your computer's speed. |
| The tests | **Free** | Fake chat models, scripted answers, no network. The course's CI uses no API key and no Ollama. |
| A paid provider (OpenAI, Anthropic and others) | **Costs money** | Optional. A lesson that offers one says so and says how the provider charges (usually per token, the small pieces of text a model reads and writes). Set a spending limit with the provider before you try one. |

No lesson requires a paid provider. Never commit an API key: keep it in an environment variable, and use [`.env.example`](.env.example) as the template for a local `.env` file, which git ignores.

## Course commands

From `course/`:

| Command | What it does |
|---|---|
| `npm run help` | A set-up tutorial in the terminal: shows what is done, explains each step and gives the next command. It changes nothing |
| `npm run setup` | Clones the pinned engine, installs it and the course dependencies, then makes the Python environment (`setup:python`) |
| `npm run doctor` | Makes sure the engine is on its pinned commit (and moves it there if not), checks Node.js, npm and the course dependencies, finds Python, then runs `doctor:python`. Prints one line; `npm run doctor -- --json` shows every check |
| `npm run doctor:python` | Checks the Python in `course/.venv`, the pinned packages, and whether Ollama answers and has `llama3.2` (a warning only, because the tests do not need Ollama) |
| `npm run local-model` | Gets the free local model ready: starts Ollama and downloads `llama3.2`, or shows how to install Ollama. It never deletes a model. Clear `COURSE_CHAT_MODEL` first, or it prepares that model instead |
| `npm start` | Starts the workshop UI (5173) and its API (4317) |
| `npm run validate` | Checks the course structure, manifests and check questions |
| `npm test` | Engine acceptance: every starter fails, every solution passes, and the learner journey works |
| `npm run test:tools` | Unit tests for the runner scripts in `icode/` |
| `npm run certificate -- --name "Your name"` | Issues your certificate of completion once every hands-on step passes |

From the repository root, `python -m pytest` runs the repository's own tests (of the fake chat model, which lives in `src/course_support/fakes.py`) with the course's environment active.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`. It uses fake models only, with no API key and no Ollama, and a run takes a few minutes:

- **verify:** the repository scripts' unit tests and a JSON check of `course.json` and every `lab.json`;
- **course:** setup, doctor, the repository's `pytest` tests, the runner scripts' unit tests, validate and engine acceptance, with the evidence uploaded as the `course-acceptance` artefact.

`.github/workflows/links.yml` checks external links: on pull requests, the links in changed Markdown files (blocking); weekly, every link, with a PR for moved pages and an issue for dead ones. Nothing merges automatically.

## Live run with a real model

CI (continuous integration: the checks GitHub runs on every change) never calls a real model, so `scripts/live-run.sh` runs every lesson's solution once against Ollama on your own computer. It downloads `llama3.2` (the chat model) and `nomic-embed-text` (the embedding model, which turns text into lists of numbers for search) the first time, sets up the course and runs each lesson's demo, lesson 15's served agent (one `POST /chat`), a capstone refund that needs a person's approval, and the capstone's own evaluation (`main.py eval`). Lessons that ask a person a question get a fixed answer, so nobody needs to be at the keyboard. It writes a report to `docs/live-runs/`, with each lesson's title and the model each run used, and exits with code 1 (the number a program hands back to say it failed) when any run fails. It is free and takes a while on a laptop. The report reads each lesson's models from its own `main.py` (`MODEL_NAME` for the chat model, and `EMBEDDING_MODEL_NAME` where the lesson searches documents), so its header and its Model column show which lessons ran with the model named in `COURSE_CHAT_MODEL` (see below) and which kept their own.

```bash
bash scripts/live-run.sh
```

An exit code of 0 in the report means the program ran to the end, not that the answer was good, so read the answers. A small local model may answer differently from one run to the next. The reports are kept in [`docs/live-runs/`](docs/live-runs/), for example the [first run of 22 December 2026](docs/live-runs/live-run-2026-12-22-1338.md) and the [second run that day](docs/live-runs/live-run-2026-12-22-1914.md), both with `llama3.2`. Lessons 13 and 16 print a line for each failed evaluation run, with the checks that failed, so a report shows why a case fails as well as how often.

`llama3.2` finishes nearly every run, but it is weak at using tools over several steps, so the evaluations of lessons 13 and 16 stay well below their bar of 80%. To try a stronger free local model in those two lessons, name it:

```bash
bash scripts/live-run.sh qwen3.5
```

The script downloads that model as well and sets the environment variable `COURSE_CHAT_MODEL` (a setting that a terminal passes to the programs it starts), which lessons 13 and 16 read in place of `llama3.2`; every other lesson, lessons 4 and 5 among them, keeps `llama3.2` (the `MODEL_NAME` in its `main.py`), whatever `COURSE_CHAT_MODEL` says. Any chat model from the [Ollama library that supports tools](https://ollama.com/search?c=tools) works, and a larger one needs more memory and time. A learner can set `COURSE_CHAT_MODEL` in the same way when running those lessons by hand.

The [third run of 22 December 2026](docs/live-runs/live-run-2026-12-22-2102.md) uses `qwen3.5` in lessons 13 and 16. The capstone's evaluation passed 18 of 18 runs (100%), and the £75 refund waits for a person's approval (in a live run, the script's fixed answer approves it). Lesson 13's evaluation does not finish within the limit of 10 minutes (600 seconds) that each run has. The cause is not known yet: the capstone's evaluation, with the same model and the same 18 runs, finishes in about 2 minutes, but lesson 13 also asks the model to judge some answers (its rubric scorer), and it prints its results only at the end, so a run that is stopped leaves no output. To give each run longer, set `LIVE_RUN_TIMEOUT_SECONDS`:

```bash
LIVE_RUN_TIMEOUT_SECONDS=1800 bash scripts/live-run.sh qwen3.5
```

The [run of 23 December 2026](docs/live-runs/live-run-2026-12-23-1057.md) uses `qwen3.5` in lessons 13 and 16 and the default limit of 600 seconds. Three findings from the runs so far (the run of 24 December 2026 is described in the last two):

- **Lessons 4 and 5 give a wrong price.** On `llama3.2`, in every run so far, both call the right tools and then say "Three MUG-01 cost £25.50 each", when £25.50 is the price of all three. The run still ends with exit code 0.
- **Lesson 11 routed its demo question correctly in the latest run.** In the runs up to 23 December, on `llama3.2`, the supervisor asked the orders specialist three times and never the returns specialist, so it reached its limit of three hand-offs and escalated. The lesson's supervisor now lists only the choices left and refuses any choice not among them ([PR #55, lesson 11 supervisor routing](https://github.com/IcodeNet/langchain-langgraph-course/pull/55), and [PR #57, refuse any choice not in the choices left](https://github.com/IcodeNet/langchain-langgraph-course/pull/57)). In the [run of 24 December 2026](docs/live-runs/live-run-2026-12-24-0725.md), the first run after that change, the supervisor asked the orders specialist once, then the returns specialist, then finished, with a correct answer: the mug was delivered 12 days ago and can be returned inside the 30-day window. One run is evidence, not proof, that a small model now routes well.
- **Lesson 13 timed out with `qwen3.5`** in the two runs that used the 600-second limit. In the run of 24 December 2026, with `LIVE_RUN_TIMEOUT_SECONDS=1800`, it finished in 700 seconds (about 12 minutes). So it is slow, not stuck, and the 10-minute limit was just too short. It passed 15 of 18 runs. All three failures were the same case, `return-outside-the-window`, failed by the rubric scorer (the step where the model judges an answer), although each answer reads as correct ("cannot be returned: it was delivered 45 days ago, outside the 30-day window"). So the judge, not the agent, looks wrong there; this is not yet looked into.

The report lists only the Ollama models that the course uses (`llama3.2`, `nomic-embed-text` and any model named in `COURSE_CHAT_MODEL`), and gives the number of the other models on the computer without their names, because a model's name can be private.

## Reporting a problem

In the workshop, the flag in each step header (**Report a problem with this step**) opens a new issue with the step, track and versions filled in. You can also open one from the repository's **Issues** tab (you need to be signed in to GitHub). Never include keys, tokens or connection strings.

## For authors

[`AGENTS.md`](AGENTS.md) holds the rules for anyone, human or AI, who writes lessons. [`docs/authoring.md`](docs/authoring.md) is the authoring guide, and [`docs/learner-review-rubric.md`](docs/learner-review-rubric.md) is the review a course passes before it is listed. Completed reviews are kept in [`docs/reviews/`](docs/reviews/), for example the [learner review of 22 December 2026](docs/reviews/learner-review-2026-12-22.md).

## Licence

The course is free and public on GitHub: anyone may use it to learn, free of charge, but not copy, republish or redistribute it or any part of it. Copyright iCode.net Limited, all rights reserved. See [`LICENSE`](LICENSE) for the exact terms.

## For your team

If this course helped you, the iCode team can run it as a two-day training workshop for your engineers, on your own machines. For an AI system you already run, our fixed-price AI Engineering Assurance Audit (from £4,500 + VAT, the UK sales tax) checks how it is built, tested and governed. You can read a [sample report](https://icode.net/ai-assurance/sample-report/) before you ask. Details are at [icode.net/training](https://icode.net/training/) and [icode.net/ai-assurance](https://icode.net/ai-assurance/), or write to [byron@icode.net](mailto:byron@icode.net).
