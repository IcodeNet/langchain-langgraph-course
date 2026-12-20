"""Lesson 12: MCP tools in agents.

Run it with a model server running: `python main.py "Where is order ord-1002?"`.
"""

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph.state import CompiledStateGraph
from mcp import ClientSession

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The server's program: a small shop server in the file next to this one. Your code starts it as a child process.
SERVER_PATH = Path(__file__).with_name("shop_server.py")

# The client names each server it connects to. The name only labels the connection; the server's own name is `shop` too.
SERVER_NAME = "shop"

# The allow-list: the only tools that the agent may use. The server offers a third tool, `cancel_order`, that changes
# data. A support bot that only answers questions has no need of it, so it is not on the list (least privilege: give a
# program only the access that its job needs).
ALLOWED_TOOLS = ("lookup_order", "delivery_status")

# The most seconds that one question may take, from starting the server to the last answer. An MCP server is another
# program, and a program can hang, so every run needs its own bound.
RUN_TIMEOUT_SECONDS = 60

# The recursion limit of the agent (lesson 5): the most steps one question may take. Each round of tool calls takes 2 steps (the
# model, then the tools) and the answer takes 1 more, and LangGraph checks the limit once more after the last step, so 12 leaves
# room for 5 rounds of tool calls and then an answer: more than any question of this shop needs.
RECURSION_LIMIT = 12

SYSTEM_PROMPT = (
    "You are a shop assistant. Use the tools to look up orders and where they are. "
    "Never guess. If a tool returns an error, read it and try again with corrected input, or explain the problem."
)


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class MissingToolError(LookupError):
    """Raised when the allow-list names a tool that the server does not offer."""


@dataclass
class ShopAnswer:
    """What `answer_question` returns: the answer, the tools that the model asked for, the errors that tools reported and every message."""

    answer: str
    tools_used: list[str]
    tool_errors: list[str]
    messages: list[BaseMessage]


def clean_question(question: str) -> str:
    """Strip the spaces around a question. A blank question raises `ValueError("The question must not be empty.")`."""
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    return question


def tools_used(messages: list[BaseMessage]) -> list[str]:
    """The name of every tool that the model asked for, in order."""
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


# The connection says how to start the server: a dictionary with `transport` set to "stdio", `command` set to the program to
# run and `args` set to its arguments. Use `sys.executable` as the command, which is the Python that is running this
# code, so the server starts with the same packages. The only argument is the path to the server's file, as text.
def shop_connection(server_path: Path = SERVER_PATH) -> StdioConnection:
    """The settings that tell an MCP client to start the shop server as a child process and talk to it over stdio."""
    return {"transport": "stdio", "command": sys.executable, "args": [str(server_path)]}


# A `MultiServerMCPClient` takes a dictionary from a server's name to its connection.
def make_client(server_path: Path = SERVER_PATH) -> MultiServerMCPClient:
    """A client with one server, named `SERVER_NAME`."""
    return MultiServerMCPClient({SERVER_NAME: shop_connection(server_path)})


# Return the tools whose names are in `allowed`, in the order of `allowed`, and drop every other tool. If a name in
# `allowed` is not among the tools, raise `MissingToolError` that names every missing tool, for example
# `The server does not offer: refund_order.`, so a renamed or removed tool stops the program at start-up and not in the middle of a chat.
def select_tools(tools: list[BaseTool], allowed: tuple[str, ...] = ALLOWED_TOOLS) -> list[BaseTool]:
    """Keep only the allowed tools."""
    by_name = {tool.name: tool for tool in tools}
    missing = [name for name in allowed if name not in by_name]
    if missing:
        raise MissingToolError(f"The server does not offer: {', '.join(missing)}.")
    return [by_name[name] for name in allowed]


# One line that shows what the model will be told about a tool: `name(arguments): description`. Each argument is
# `name: type`, and an argument that is not in the schema's `required` list is written `name?: type`. A tool from an MCP server keeps the
# server's own JSON Schema in `tool.args_schema`, a dictionary with `properties` and `required`. Example:
# `delivery_status(order_id: string): Say where an order is: delivered, and how long ago, or still on its way.`
def describe_tool(tool: BaseTool) -> str:
    """Describe a tool as the model sees it, in one line."""
    schema: dict[str, Any] = tool.args_schema  # type: ignore[assignment]
    required = set(schema.get("required", []))
    arguments = [
        f"{name}{'' if name in required else '?'}: {details.get('type', 'any')}"
        for name, details in schema.get("properties", {}).items()
    ]
    return f"{tool.name}({', '.join(arguments)}): {tool.description}"


# `load_mcp_tools(session, handle_tool_errors=handle_errors)` is a coroutine that asks the server for its tools and
# returns LangChain tools that use the same session. `handle_errors` says what happens when a tool reports an error (see the
# lesson). Then keep only the allowed ones.
async def load_shop_tools(
    session: ClientSession, allowed: tuple[str, ...] = ALLOWED_TOOLS, *, handle_errors: bool = True
) -> list[BaseTool]:
    """Load the server's tools over an open session and keep the allowed ones."""
    return select_tools(await load_mcp_tools(session, handle_tool_errors=handle_errors), allowed)


# `create_agent` with the model, the tools and `system_prompt` (lesson 5).
def make_agent(model: BaseChatModel, tools: list[BaseTool], system_prompt: str = SYSTEM_PROMPT) -> CompiledStateGraph:
    """Build the agent."""
    return create_agent(model, tools, system_prompt=system_prompt)


# Clean the question, then run the agent with `ainvoke`, the async twin of `invoke`. The input is one user message and the config is
# `{"recursion_limit": RECURSION_LIMIT}`. Return the list of messages. The tools that an MCP client loads can only be
# awaited, so the agent has to be called with `ainvoke`: `invoke` raises `NotImplementedError`.
async def ask(agent: CompiledStateGraph, question: str) -> list[BaseMessage]:
    """Ask the agent one question and return the whole conversation."""
    config: Any = {"recursion_limit": RECURSION_LIMIT}
    result = await agent.ainvoke({"messages": [{"role": "user", "content": clean_question(question)}]}, config)
    return result["messages"]


# For code that is not async. `asyncio.run(...)` runs a coroutine to its end and returns what it returns. It raises
# `RuntimeError` when it is called from code that is already inside a running event loop.
def ask_blocking(agent: CompiledStateGraph, question: str) -> list[BaseMessage]:
    """Run `ask` from ordinary, non-async code."""
    return asyncio.run(ask(agent, question))


# The text of every tool message whose `status` is "error", in order. A message's `text` joins its text blocks.
def tool_errors(messages: list[BaseMessage]) -> list[str]:
    """What the tools reported as errors during a run."""
    return [message.text for message in messages if isinstance(message, ToolMessage) and message.status == "error"]


# A group of errors, `ExceptionGroup`, holds other errors in its `exceptions` list, and a group can hold groups. Follow the
# first error of each group down until you reach an error that is not a group, and return that one. An error that is not a
# group is returned as it is.
def root_cause(error: BaseException) -> BaseException:
    """The first error inside nested error groups."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return error


# One question from start to finish:
# 1. make a client for `server_path` and open a session with `client.session(SERVER_NAME)` (`async with`). This starts the
#    server, and leaving the block stops it;
# 2. inside the session, load the allowed tools (passing `handle_errors` on), build the agent and ask the question;
# 3. wrap steps 1 and 2 in `async with asyncio.timeout(timeout)`, so a hung server or a hung model ends in `TimeoutError`;
# 4. the connection reports every error as an `ExceptionGroup`, including an error from your own code inside the block. Catch
#    `ExceptionGroup` and raise `root_cause(group)` from it, so that the caller sees the real error.
# Return a `ShopAnswer`: the text of the last message, the tools that the model asked for (`tools_used`), the tool errors
# and all messages.
async def answer_question(
    model: BaseChatModel,
    question: str,
    *,
    server_path: Path = SERVER_PATH,
    allowed: tuple[str, ...] = ALLOWED_TOOLS,
    timeout: float = RUN_TIMEOUT_SECONDS,
    handle_errors: bool = True,
) -> ShopAnswer:
    """Start the server, give the agent its allowed tools, ask one question and stop the server."""
    try:
        async with asyncio.timeout(timeout):
            async with make_client(server_path).session(SERVER_NAME) as session:
                tools = await load_shop_tools(session, allowed, handle_errors=handle_errors)
                messages = await ask(make_agent(model, tools), question)
    except ExceptionGroup as group:
        raise root_cause(group) from group
    return ShopAnswer(messages[-1].text, tools_used(messages), tool_errors(messages), messages)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Where is order ord-1002?"
    result = asyncio.run(answer_question(make_model(), question))
    print("tools used:", result.tools_used)
    print("tool errors:", result.tool_errors)
    print("answer:", result.answer)


if __name__ == "__main__":
    main()
