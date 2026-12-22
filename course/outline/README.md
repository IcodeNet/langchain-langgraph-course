# Course outline

The 16 lessons of the course, with their learning goals. All 16 are written: each lesson lives in `course/exercises/<NN>/` and in `course/course.json`, with its check questions, starter, tests and solution, and its stub here points to it.

| # | Lesson | You build |
|---|---|---|
| 1 | [Set-up and the first model call](01-set-up-and-first-model-call/README.md) | Ollama running; a first chat with a local model. |
| 2 | [Messages, prompts and streaming](02-messages-prompts-streaming/README.md) | A chat that streams its answer. |
| 3 | [Structured output](03-structured-output/README.md) | An answer returned as a checked Python object. |
| 4 | [Tools and tool calling](04-tools-and-tool-calling/README.md) | A model that calls a Python function. |
| 5 | [The first agent](05-the-first-agent/README.md) | An agent with `create_agent` and two tools. |
| 6 | [Middleware](06-middleware/README.md) | Guardrails: masking personal data, limits, and a human approval before a risky tool. |
| 7 | [Retrieval and RAG](07-retrieval-and-rag/README.md) | A question-answering bot over a small document set. |
| 8 | [LangGraph basics](08-langgraph-basics/README.md) | A graph with state, nodes and edges. |
| 9 | [Persistence and memory](09-persistence-and-memory/README.md) | Checkpoints, resuming a conversation, long-term memory. |
| 10 | [Human in the loop](10-human-in-the-loop/README.md) | Interrupts: the graph pauses for a person and resumes. |
| 11 | [Multi-agent graphs](11-multi-agent-graphs/README.md) | A supervisor with two specialist subgraphs. |
| 12 | [MCP tools in agents](12-mcp-tools-in-agents/README.md) | An agent that uses an MCP server's tools. |
| 13 | [Testing and evaluation](13-testing-and-evaluation/README.md) | Fake models, a golden set of questions, scoring. |
| 14 | [Observability](14-observability/README.md) | Tracing on a local, free stack, with redaction. |
| 15 | [Running it as a service](15-running-it-as-a-service/README.md) | The support bot as a service on your laptop. |
| 16 | [Capstone](16-capstone/README.md) | A support agent combining RAG, tools, memory and human approval. |
