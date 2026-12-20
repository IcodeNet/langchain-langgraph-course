"""Lesson 4: tools and tool calling.

Run it with a model server running: `python main.py "How many MUG-01 are in stock?"`.
"""

import sys
from collections.abc import Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The shop's data: units in stock and the price of one unit in pence, by product code (SKU, "stock keeping unit").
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


class ToolLoopError(Exception):
    """Raised when the model is still asking for tools after the last allowed step."""


def _lookup(table: dict[str, int], sku: str) -> int:
    try:
        return table[sku]
    except KeyError:
        raise ValueError(f"Unknown SKU {sku!r}. Known SKUs: {', '.join(table)}.") from None


def check_stock(sku: str) -> int:
    """Return how many units of a product are in stock. The product code (SKU) looks like MUG-01."""
    return _lookup(STOCK, sku)


def price_for(sku: str, quantity: int) -> str:
    """Return the total price in pounds for a number of units of a product, for example £25.50."""
    return f"£{_lookup(PRICES_PENCE, sku) * quantity / 100:.2f}"


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


def make_tools() -> list[BaseTool]:
    """Turn `check_stock` and `price_for` into tools, in that order.

    `check_stock` uses the schema that LangChain infers from its type hints. `price_for` uses `PriceArgs` as its
    schema. `@tool` is a function you can call on an existing function: `tool(function)`, or
    `tool("name", args_schema=Schema)(function)`.
    """
    return [tool(check_stock), tool("price_for", args_schema=PriceArgs)(price_for)]


def describe_tools(tools: Sequence[BaseTool]) -> list[str]:
    """One line per tool, made from what the model is told about it: `name(argument, argument): description`.

    For example `check_stock(sku): Return how many units of a product are in stock. ...`.
    """
    return [f"{t.name}({', '.join(t.args)}): {t.description}" for t in tools]


def make_tool_model(model: BaseChatModel, tools: Sequence[BaseTool]) -> Runnable[list[BaseMessage], AIMessage]:
    """Return `model` with the tools bound to it, using `bind_tools`. The model that was passed in is not changed."""
    return model.bind_tools(tools)


def run_tool_call(tools_by_name: dict[str, BaseTool], call: ToolCall) -> ToolMessage:
    """Run one tool call that the model asked for and return the `ToolMessage` that answers it.

    The message carries the call's `id` as its `tool_call_id`. Nothing the model asks for may crash the program:
    an unknown tool name (the message says which tools exist) and any error raised while the tool checks its
    arguments or runs both become a `ToolMessage` with `status="error"`, whose content starts with `Error:`
    for a failed run and `Unknown tool` for a name that does not exist.
    """
    chosen = tools_by_name.get(call["name"])
    if chosen is None:
        return ToolMessage(
            f"Unknown tool {call['name']!r}. Available tools: {', '.join(tools_by_name)}.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
    try:
        return chosen.invoke(call)
    except Exception as error:
        return ToolMessage(f"Error: {error}", tool_call_id=call["id"], name=call["name"], status="error")


def run_tool_loop(
    model: BaseChatModel, tools: Sequence[BaseTool], question: str, max_steps: int = 4
) -> list[BaseMessage]:
    """Answer `question`, letting the model call `tools`, and return the whole conversation.

    The question is stripped of spaces around it; a blank question raises `ValueError("The question must not be empty.")`.
    The conversation starts with a `SystemMessage` made from `SYSTEM_PROMPT` and a `HumanMessage`. Bind the tools once,
    then repeat up to `max_steps` times: call the model and add its reply. When the reply has no tool calls, it is the
    final answer: return the conversation. Otherwise run every tool call with `run_tool_call` and add the
    `ToolMessage`s, in the order of the calls. If the model still asks for tools after `max_steps` steps,
    raise `ToolLoopError`.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    tools_by_name = {t.name: t for t in tools}
    bound = make_tool_model(model, tools)
    messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    for _ in range(max_steps):
        reply = bound.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return messages
        messages.extend(run_tool_call(tools_by_name, call) for call in reply.tool_calls)
    raise ToolLoopError(f"The model was still asking for tools after {max_steps} steps.")


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How many MUG-01 are in stock, and what do 3 of them cost?"
    messages = run_tool_loop(make_model(), make_tools(), question)
    for message in messages[2:-1]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"model asks: {call['name']}({call['args']})")
        else:
            print(f"tool says:  {message.text}")
    print(messages[-1].text)


if __name__ == "__main__":
    main()
