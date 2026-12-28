# Recap: what we learned

Module 1 goes from a first model call to one support agent that answers from documents, looks up orders, remembers customers, waits for a person before a large refund, stops itself when it loops, is scored against a golden set and writes a redacted trace. This recap goes back over the 16 steps: for each one, the problem it solved, the approach the lesson took, and what changes when the same idea runs in production (a service that real customers use).

There is no hands-on in this step. `notes.md` is yours to fill in.

## What each step solved

### 1.1 · Set-up and the first model call

- **The problem.** A program has to talk to a large language model (LLM), a program trained on a lot of text that writes text back, without being tied to one company's interface or paying for every try.
- **Our approach.** LangChain's `init_chat_model` gives every model the same interface, and Ollama runs a free model (`llama3.2`) on your own computer. A test swaps the model for a scripted fake model, so it needs no server.
- **In production?** The interface stays the same and the model changes. Teams choose a model by measuring it on their own questions (step 1.13), keep keys in environment variables or a secret store, and set a spending limit before the first paid call.

### 1.2 · Messages, prompts and streaming

- **The problem.** A conversation is more than one string: the model needs to know which text is an instruction and which is the customer's, and a long answer should appear as it is written.
- **Our approach.** System and human messages, a `ChatPromptTemplate` filled with values, and `.stream()` to show the answer chunk by chunk.
- **In production?** Prompts are kept in version control and tested like code, a customer's text is never pasted into the system message, and a streamed answer is sent to a browser with server-sent events, a way for a server to keep sending text to a browser over one open connection (step 1.15).

### 1.3 · Structured output

- **The problem.** Free text is hard for a program to use. Code needs fields it can trust, such as a ticket's category and priority.
- **Our approach.** A Pydantic model describes the shape, `with_structured_output` asks the model for it, and the code handles an answer that fails validation instead of trusting it.
- **In production?** The schema is the contract between the model and the code. Teams keep it small, log the answers that fail validation, and choose what happens on a failure (retry once, ask the customer, or pass to a person) on purpose.

### 1.4 · Tools and tool calling

- **The problem.** A model cannot look anything up by itself. It has to ask your program to run a function and read the result.
- **Our approach.** Functions described with `@tool` or a Pydantic schema, bound with `bind_tools`, a loop that runs each tool call and answers it with a `ToolMessage` that carries the same `tool_call_id`, a step limit, and tool errors turned into messages the model can read.
- **In production?** Every tool is treated as a door into your systems: its arguments are checked in code, it does only what its name says, and the identity of the caller comes from the program and never from the model (step 1.16).

### 1.5 · The first agent

- **The problem.** The loop of step 1.4 is the same in every agent, and writing it again each time is where mistakes hide.
- **Our approach.** `create_agent` runs the loop: a model, tools and a system prompt give a LangGraph graph with a `model` node and a `tools` node, with a recursion limit (LangGraph's cap on the steps of one run) and a stream of the steps.
- **In production?** The agent stays, and the work moves to its tools, its instructions and its limits. Teams log which tool errors the agent turns into messages and which end the run, because the second kind reaches the customer.

### 1.6 · Middleware

- **The problem.** Guardrails such as masking personal data, limiting calls and asking a person before a risky tool belong around every call, not copied into every tool.
- **Our approach.** Middleware, the hooks that run before and after each model call and around each tool call: the built-in `PIIMiddleware`, call limits, summarisation and `HumanInTheLoopMiddleware`, plus an audit log and an order cap of our own.
- **In production?** The same hooks carry the company's rules. A masking pattern is a net with holes, so it is backed by not collecting the data in the first place, and an approval needs a saved checkpoint that survives a restart (step 1.9).

### 1.7 · Retrieval and RAG

- **The problem.** A model does not know the shop's own policies, and when it does not know, it can make an answer up.
- **Our approach.** Retrieval-augmented generation (RAG): documents split into chunks, embedded (turned into lists of numbers that stand for their meaning), searched by similarity, filtered by a minimum score, given to the model as data with their sources, and a refusal when nothing matches.
- **In production?** The in-memory vector store becomes a database that keeps the embeddings, the documents are re-indexed when they change, the minimum score is chosen by measuring the real embedding model, and retrieved text is still treated as untrusted.

### 1.8 · LangGraph basics

- **The problem.** An agent's loop is one shape among many. Some work needs fixed steps, branches and loops that you control.
- **Our approach.** A `StateGraph` with a typed state, nodes that return partial updates, normal and conditional edges, a reducer that adds to a list, a loop with a stop condition, and `stream(..., stream_mode="updates")`.
- **In production?** Each risky or slow step becomes its own node with its own test, and the graph is drawn and reviewed like any other design.

### 1.9 · Persistence and memory

- **The problem.** A graph forgets everything when a run ends, so a conversation cannot continue and a customer has to repeat themselves.
- **Our approach.** A checkpointer (`InMemorySaver`) saves the state after every step under a thread id, and a store (`InMemoryStore`) keeps facts across conversations under a namespace for each customer.
- **In production?** Both move to a database, for example Postgres with the `langgraph-checkpoint-postgres` package, so that conversations and pauses survive a restart. Teams decide how long to keep them, and who may read and delete them.

### 1.10 · Human in the loop

- **The problem.** Some steps, such as a large refund, must not happen until a person agrees, and the person may take hours.
- **Our approach.** `interrupt` pauses the graph and the checkpointer saves it; `Command(resume=...)` gives the person's decision, checked against a schema. The node that paused runs again from its first line, so the payment comes after the interrupt.
- **In production?** The question goes to a review queue or a dashboard, the saved pause lives in a database, and every decision is recorded with who made it and when.

### 1.11 · Multi-agent graphs

- **The problem.** One prompt with every tool grows hard to test and easy to confuse.
- **Our approach.** A supervisor that routes with `Command(goto=...)`, two specialists that are subgraphs, state passed in and out, a counter that stops hand-offs, and `subgraphs=True` to stream the steps inside them.
- **In production?** Splitting is worth it only when each part can be tested and measured alone. Every hand-off is a seam, so each one gets a test and a limit.

### 1.12 · MCP tools in agents

- **The problem.** Tools often live in another program, and each one has its own way of being called.
- **Our approach.** The Model Context Protocol (MCP), a standard way to plug tools into an agent: a small server started as a child process over stdio (standard input and output), loaded with `MultiServerMCPClient`, an allow-list of tools, time limits, and async code with `ainvoke`.
- **In production?** Servers may run remotely over HTTP, which adds sign-in and network errors. Their descriptions are outside text that the model reads, so teams pin each server's version, allow-list its tools and leave out the ones that change data unless a person approves.

### 1.13 · Testing and evaluation

- **The problem.** A real model can word the same answer differently each time and nothing crashes when it gets worse, so ordinary tests are not enough.
- **Our approach.** Tests in layers with fake models, a golden set kept as data, scorers for exact match, phrases, tool-call trajectories and a judged rubric, several runs per question, a pass rate with a bar, and a line for each failed run that says which check failed. The cases check facts and the tools that matter rather than one wording, and the tools accept an order id as a small model writes it, so a small local model is measured on what it got right without lowering the bar.
- **In production?** The golden set grows from real questions (with personal data removed), the evaluation runs before every change to a prompt, a tool or a model, and the bar is set from measured results rather than chosen by hand.

### 1.14 · Observability

- **The problem.** A bot that runs when nobody is watching has to leave records, and those records must not leak secrets.
- **Our approach.** A callback handler that writes one JSON line per step, one redaction door before a file that only its owner can read, and a reader that rebuilds the tree of the run and sums it up.
- **In production?** Traces go to a hosted or self-hosted tracing service such as LangSmith, OpenTelemetry or Langfuse, which receives whatever the redaction leaves in, so it is tried with made-up conversations first. Teams read their traces now and then, and alert on errors and token totals.

### 1.15 · Running it as a service

- **The problem.** Other programs have to send the bot questions, and a service has dangers that a script does not: who can connect, how big and how slow a request can be, two questions on one conversation, and what an error tells the client.
- **Our approach.** A small web service on localhost with checks on every request (size, shape, a JSON body and an `Origin` from this computer), a time limit, one shared checkpointer, a lock for each thread, streaming with server-sent events, errors that show no traceback, and a redacted trace of every question.
- **In production?** The service adds sign-in so that each person reaches only their own threads, runs behind a proxy (a program in front of it that adds the encryption of `https` and a cap on how many requests one client may send), keeps conversations in a database, and is watched with alerts.

### 1.16 · Capstone

- **The problem.** The parts are safe on their own, but most real faults hide in the seams where one part hands work to another.
- **Our approach.** One graph with five nodes: memory filed under the customer's id, tools whose customer id is injected by the program, a refund node that checks the amount and the return window (no amount means the whole order, so the model never needs the price), pauses above £50 or for any part refund and pays last, a stop rule backed by a recursion limit, a golden set with four checks and a floor for each case, and a redacted trace.
- **In production?** The memories move to a database, customers sign in, payments carry a key that makes a repeated request do nothing, traces go to a tracing service, and the bot is measured with a real model before every change. Lesson 16's "What to do next" lists each of these.

## Check questions

```question
id: recap-seams
prompt: The refund tool checks its arguments and the refund node asks a person above £50. Where do the faults that the capstone tests for mostly hide?
options:
  - Inside each tool, in its own code
  - In the seams, where one part hands work to another
  - In the model, which no test can reach
answer: In the seams, where one part hands work to another
explanation: >-
  A refund tool that is safe on its own is not safe if the graph can reach it without the approval step, and a memory that is
  correct for one customer is not correct if two customers can share a conversation. Each join gets its own test.
```

```question
id: recap-identity
prompt: Which part of the program decides whose orders a tool may see?
options:
  - The model, from the customer's words
  - The program, which injects the customer id from the graph's state
  - The tool's description, which tells the model the rule
answer: The program, which injects the customer id from the graph's state
explanation: >-
  Anything that the model writes can be wrong or steered by a customer's text. The customer id comes from the program (and in
  production from a sign-in), and the model never sees it in the tool's schema.
```

```question
id: recap-pay-last
prompt: Why does a node that pauses with interrupt do its payment after the interrupt?
options:
  - Because LangGraph runs the paused node again from its first line when it resumes
  - Because interrupt deletes the state that was saved before it
  - Because the model is called again before the node resumes
answer: Because LangGraph runs the paused node again from its first line when it resumes
explanation: >-
  Everything before the interrupt runs twice. Checks are harmless to repeat; a payment is not, and it would also be made before the
  person had decided.
```

```question
id: recap-eval-vs-test
prompt: What is the difference between a test with a fake model and an evaluation with a golden set?
options:
  - There is none; both measure the model
  - A test checks your code with answers written in advance; an evaluation measures a real model on fixed questions, several runs each
  - A test needs a network and an evaluation does not
answer: A test checks your code with answers written in advance; an evaluation measures a real model on fixed questions, several runs each
explanation: >-
  A fake model is always the same, so a test is fast, free and repeatable, and it proves the wiring. Only a real model shows how
  good the answers are, and because it varies, an evaluation asks each question more than once and reports a pass rate.
```

## Further reading

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)
- [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain middleware](https://docs.langchain.com/oss/python/langchain/middleware/overview)
- [Retrieval in LangChain](https://docs.langchain.com/oss/python/deepagents/retrieval)
- [The LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [MCP in LangChain](https://docs.langchain.com/oss/python/langchain/mcp)
- [The Model Context Protocol](https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro)
- [Pydantic models](https://pydantic.dev/docs/validation/latest/concepts/models/)
- [Tool calling in Ollama](https://docs.ollama.com/capabilities/tool-calling)

**Next:** take the pattern of the capstone (a graph where each risky step has its own node, its own checks and its own test) to a problem of your own.
