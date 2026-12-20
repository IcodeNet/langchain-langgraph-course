"""Lesson 5: the first agent.

Run it with a model server running: `python main.py "How many MUG-01 are in stock, and what do 3 of them cost?"`.
"""

import sys
from collections.abc import Iterator, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The shop's data: units in stock and the price of one unit in pence (hundredths of a pound), by product code
# (SKU, "stock keeping unit").
STOCK = {"MUG-01": 12, "TEA-02": 0, "PEN-03": 250}
PRICES_PENCE = {"MUG-01": 850, "TEA-02": 399, "PEN-03": 120}

SYSTEM_PROMPT = (
    "You are a shop assistant. Use the tools to look up stock and prices. "
    "Never guess a number. If a tool returns an error, read it and try again with corrected input, or explain the problem."
)


class PriceArgs(BaseModel):
    """The arguments of the `price_for` tool. The model reads the descriptions and the limits."""

    sku: str = Field(description="The product code, for example MUG-01.")
    quantity: int = Field(ge=1, le=100, description="How many units the customer wants, from 1 to 100.")


class AgentStepLimitError(Exception):
    """Raised when the agent is still calling tools after the last round that `ask` allows."""


def _lookup(table: dict[str, int], sku: str) -> int:
    try:
        return table[sku]
    except KeyError:
        # A ToolException is the error that a tool raises on purpose: a tool built with `handle_tool_error=True`
        # turns it into a message for the model.
        raise ToolException(f"Unknown SKU {sku!r}. Known SKUs: {', '.join(table)}.") from None


def check_stock(sku: str) -> int:
    """Return how many units of a product are in stock. The product code (SKU) looks like MUG-01."""
    return _lookup(STOCK, sku)


def price_for(sku: str, quantity: int) -> str:
    """Return the total price in pounds for a number of units of a product, for example £25.50."""
    return f"£{_lookup(PRICES_PENCE, sku) * quantity / 100:.2f}"


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


def clean_question(question: str) -> str:
    """Strip the spaces around a question. A blank question raises `ValueError("The question must not be empty.")`."""
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    return question


# Build each one with `StructuredTool.from_function(function, handle_tool_error=True)`. The name and the description
# come from the function. `price_for` also takes `args_schema=PriceArgs`. With `handle_tool_error=True`, a
# `ToolException` raised by the function becomes a `ToolMessage` with `status="error"` instead of ending the run.
def make_tools() -> list[BaseTool]:
    """Turn `check_stock` and `price_for` into tools, in that order, that report their own errors to the model."""
    return [
        StructuredTool.from_function(check_stock, handle_tool_error=True),
        StructuredTool.from_function(price_for, args_schema=PriceArgs, handle_tool_error=True),
    ]


# When `tools` is `None`, use `make_tools()`. An empty list is a real choice: an agent with no tools.
def make_agent(
    model: BaseChatModel, tools: Sequence[BaseTool] | None = None, system_prompt: str = SYSTEM_PROMPT
) -> CompiledStateGraph:
    """Build an agent with `create_agent`: the model, the tools and the system prompt, and nothing else."""
    return create_agent(model, make_tools() if tools is None else tools, system_prompt=system_prompt)


# A graph counts steps. The model node is one step and the tools node is one step, and a run that ends after
# `tool_rounds` rounds needs a limit of `2 * tool_rounds + 2` (LangGraph checks the limit once more after the last
# step). An agent that never stops therefore runs one round more than `tool_rounds` before the error. A negative
# number of rounds raises `ValueError("tool_rounds must be 0 or more.")`.
def recursion_limit_for(tool_rounds: int) -> int:
    """The recursion limit that lets an agent make `tool_rounds` rounds of tool calls and then write its answer."""
    if tool_rounds < 0:
        raise ValueError("tool_rounds must be 0 or more.")
    return 2 * tool_rounds + 2


# The question is cleaned with `clean_question`. The agent is called with
# `{"messages": [{"role": "user", "content": question}]}` and the config
# `{"recursion_limit": recursion_limit_for(max_tool_rounds)}`. If the agent is still calling tools when the limit
# is reached, LangGraph raises `GraphRecursionError`; raise `AgentStepLimitError` from it instead, with a message
# that names `max_tool_rounds`. Any other error is not caught.
def ask(agent: CompiledStateGraph, question: str, max_tool_rounds: int = 4) -> list[BaseMessage]:
    """Ask the agent one question and return the whole conversation that the agent's state holds."""
    question = clean_question(question)
    config: Any = {"recursion_limit": recursion_limit_for(max_tool_rounds)}
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    except GraphRecursionError as error:
        raise AgentStepLimitError(f"The agent was still calling tools after {max_tool_rounds} rounds.") from error
    return result["messages"]


# The name of every tool that the model asked for, in order. A message that asks for two tools adds two names.
def tools_used(messages: Sequence[BaseMessage]) -> list[str]:
    """The name of every tool that the model asked for, in order. A message that asks for two tools adds two names."""
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


# Use `agent.stream(..., config, stream_mode="updates")`, with the same input and config as `ask`. Each item it gives holds one update, which
# is one node's new messages. Yield one line for every message, in order:
# - `model asks: name(args)` for every tool call in an `AIMessage` (for example `model asks: check_stock({'sku': 'MUG-01'})`)
# - `tool says: text` for a `ToolMessage`
# - `agent answers: text` for an `AIMessage` that asks for no tool
# The step limit works as in `ask`: the lines that came before it are still yielded, then `AgentStepLimitError`.
def stream_steps(agent: CompiledStateGraph, question: str, max_tool_rounds: int = 4) -> Iterator[str]:
    """Run the agent and yield one line for every message that a step adds, as the step finishes."""
    question = clean_question(question)
    config: Any = {"recursion_limit": recursion_limit_for(max_tool_rounds)}
    try:
        for update in agent.stream({"messages": [{"role": "user", "content": question}]}, config, stream_mode="updates"):
            for node_update in update.values():
                for message in node_update["messages"]:
                    if isinstance(message, ToolMessage):
                        yield f"tool says: {message.text}"
                    elif isinstance(message, AIMessage) and message.tool_calls:
                        for call in message.tool_calls:
                            yield f"model asks: {call['name']}({call['args']})"
                    elif isinstance(message, AIMessage):
                        yield f"agent answers: {message.text}"
    except GraphRecursionError as error:
        raise AgentStepLimitError(f"The agent was still calling tools after {max_tool_rounds} rounds.") from error


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How many MUG-01 are in stock, and what do 3 of them cost?"
    for line in stream_steps(make_agent(make_model()), question):
        print(line)


if __name__ == "__main__":
    main()
