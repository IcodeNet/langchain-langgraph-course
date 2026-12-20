"""Lesson 6: middleware.

Run it with a model server running: `python main.py "Please order 3 of MUG-01."`.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolCallRequest,
    wrap_tool_call,
)
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The shop's data: units in stock and the price of one unit in pence (hundredths of a pound), by product code
# (SKU, "stock keeping unit").
STOCK = {"MUG-01": 12, "TEA-02": 0, "PEN-03": 250}
PRICES_PENCE = {"MUG-01": 850, "TEA-02": 399, "PEN-03": 120}

# The largest order that the agent may place without a person doing it by hand.
MAX_ORDER_QUANTITY = 10

# A UK mobile number such as 07700 900123 or +44 7700 900123. PIIMiddleware reads a custom pattern as a regular expression.
PHONE_PATTERN = r"(?:\+44\s?7|07)\d{3}\s?\d{6}"

SYSTEM_PROMPT = (
    "You are a shop assistant. Use the tools to look up stock and prices, and to place orders when the customer asks. "
    "Never guess a number. If a tool returns an error, read it and explain the problem or try again with corrected input."
)


class PriceArgs(BaseModel):
    """The arguments of the `price_for` tool."""

    sku: str = Field(description="The product code, for example MUG-01.")
    quantity: int = Field(ge=1, le=100, description="How many units the customer wants, from 1 to 100.")


class OrderArgs(BaseModel):
    """The arguments of the `place_order` tool."""

    sku: str = Field(description="The product code, for example MUG-01.")
    quantity: int = Field(ge=1, le=100, description="How many units to order, from 1 to 100.")


def _lookup(table: dict[str, int], sku: str) -> int:
    try:
        return table[sku]
    except KeyError:
        raise ToolException(f"Unknown SKU {sku!r}. Known SKUs: {', '.join(table)}.") from None


def check_stock(sku: str) -> int:
    """Return how many units of a product are in stock. The product code (SKU) looks like MUG-01."""
    return _lookup(STOCK, sku)


def price_for(sku: str, quantity: int) -> str:
    """Return the total price in pounds for a number of units of a product, for example £25.50."""
    return f"£{_lookup(PRICES_PENCE, sku) * quantity / 100:.2f}"


def make_tools(orders: list[dict[str, Any]]) -> list[BaseTool]:
    """The shop's three tools: `check_stock` and `price_for` only read, `place_order` adds an order to `orders`."""

    def place_order(sku: str, quantity: int) -> str:
        """Place an order for a number of units of a product. This is a real action: it cannot be undone."""
        if quantity > _lookup(STOCK, sku):
            raise ToolException(f"Only {STOCK[sku]} of {sku} in stock.")
        orders.append({"sku": sku, "quantity": quantity})
        return f"Order placed: {quantity} x {sku} for {price_for(sku, quantity)}."

    return [
        StructuredTool.from_function(check_stock, handle_tool_error=True),
        StructuredTool.from_function(price_for, args_schema=PriceArgs, handle_tool_error=True),
        StructuredTool.from_function(place_order, args_schema=OrderArgs, handle_tool_error=True),
    ]


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


def clean_question(question: str) -> str:
    """Strip the spaces around a question. A blank question raises `ValueError("The question must not be empty.")`."""
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    return question


@dataclass
class Reply:
    """What the agent gave back: its `answer`, or the actions that wait in `pending` for a person to decide."""

    answer: str | None = None
    pending: list[str] = field(default_factory=list)

    @property
    def needs_approval(self) -> bool:
        return bool(self.pending)


def describe_requests(interrupts: Sequence[Any]) -> list[str]:
    """One line for every action that waits for approval, for example `place_order({'sku': 'MUG-01', 'quantity': 3})`.

    Each interrupt's `value` is a dictionary whose `action_requests` list holds a `name` and `args` for every action.
    """
    return [f"{request['name']}({request['args']})" for item in interrupts for request in item.value["action_requests"]]


# Mask personal data before the model sees it. `PIIMiddleware(pii_type, strategy=...)` finds one kind of personal data.
# The built-in type "email" needs nothing else. A custom type takes a regular expression as `detector=`. Use the
# strategy "redact" for both, so that the model sees `[REDACTED_EMAIL]` and `[REDACTED_PHONE]`. Return the email
# middleware first, then the phone middleware.
def make_privacy_middleware() -> list[AgentMiddleware]:
    """Two middleware that replace email addresses and UK mobile numbers with placeholders."""
    return [
        PIIMiddleware("email", strategy="redact"),
        PIIMiddleware("phone", detector=PHONE_PATTERN, strategy="redact"),
    ]


# `ModelCallLimitMiddleware(run_limit=..., exit_behavior="end")` stops a run after that many model calls and ends it
# with an AI message. `ToolCallLimitMiddleware(run_limit=...)` blocks the tool calls after that many with an error
# message, and the run goes on. Return the model limit first, then the tool limit.
def make_limits(max_model_calls: int = 6, max_tool_calls: int = 4) -> list[AgentMiddleware]:
    """Two middleware that limit one run to `max_model_calls` model calls and `max_tool_calls` tool calls."""
    return [
        ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=max_tool_calls),
    ]


# `SummarizationMiddleware(model=..., trigger=("messages", n), keep=("messages", k))` asks `model` for a summary
# once the conversation has n messages or more, and keeps the newest k messages as they are.
def make_summariser(model: BaseChatModel, trigger_messages: int = 20, keep_messages: int = 6) -> AgentMiddleware:
    """A middleware that replaces the old part of a long conversation with a summary written by `model`."""
    return SummarizationMiddleware(
        model=model, trigger=("messages", trigger_messages), keep=("messages", keep_messages)
    )


# A middleware class overrides the hooks it needs; the others do nothing. Write three hooks, and each one adds one
# line to `self.lines` and changes nothing else:
# - `before_model(self, state, runtime)` runs before every model call. Add `model call, messages so far: N`, where N
#   is `len(state["messages"])`. Return `None`: no change to the state.
# - `wrap_tool_call(self, request, handler)` surrounds every tool call. `request.tool_call` holds the `name` and `args`.
#   Add `tool name(args)`, call `handler(request)` to run the tool, add `tool result: ` and the result's `content`,
#   and return the result that the handler gave.
# - `after_agent(self, state, runtime)` runs once, when the run is over. Add `done, messages in all: N`. Return `None`.
class AuditLog(AgentMiddleware):
    """Writes down what the agent does, in `lines`, without changing it."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self.lines.append(f"model call, messages so far: {len(state['messages'])}")
        return None

    def wrap_tool_call(self, request: ToolCallRequest, handler: Any) -> Any:
        call = request.tool_call
        self.lines.append(f"tool {call['name']}({call['args']})")
        result = handler(request)
        self.lines.append(f"tool result: {result.content}")
        return result

    def after_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self.lines.append(f"done, messages in all: {len(state['messages'])}")
        return None


# `@wrap_tool_call` turns a function of `(request, handler)` into a middleware. If the call is `place_order` with
# a `quantity` over MAX_ORDER_QUANTITY, do not call `handler`: return a `ToolMessage` with `status="error"`, the
# call's `id` as `tool_call_id` and its `name`, and the text
# `Orders over 10 units need a person. Ask the customer to contact the shop.` (with the number from the constant).
# Every other call goes to `handler(request)` and its result is returned.
@wrap_tool_call
def cap_order_size(request: ToolCallRequest, handler: Any) -> Any:
    call = request.tool_call
    if call["name"] == "place_order" and call["args"].get("quantity", 0) > MAX_ORDER_QUANTITY:
        return ToolMessage(
            content=f"Orders over {MAX_ORDER_QUANTITY} units need a person. Ask the customer to contact the shop.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
    return handler(request)


# `HumanInTheLoopMiddleware(interrupt_on={tool name: config})` pauses the run before a tool runs. The config
# `{"allowed_decisions": ["approve", "reject"]}` lets the person approve or reject, and nothing else. Only
# `place_order` needs approval; the tools that only read need none, so they have no entry.
def make_approval() -> AgentMiddleware:
    """A middleware that pauses the agent until a person approves or rejects each `place_order` call."""
    return HumanInTheLoopMiddleware(interrupt_on={"place_order": {"allowed_decisions": ["approve", "reject"]}})


# Build the agent with `create_agent(model, make_tools(orders), system_prompt=SYSTEM_PROMPT, middleware=..., checkpointer=...)`.
# The order of the list matters: the first middleware is the outermost layer. Use this order: the privacy middleware,
# the limits (with the two numbers), `extra_middleware`, the audit log (only if there is one), `cap_order_size`, and
# the approval. The approval needs a checkpointer, so pass `checkpointer=InMemorySaver()`.
def make_support_agent(
    model: BaseChatModel,
    orders: list[dict[str, Any]],
    *,
    audit: AuditLog | None = None,
    extra_middleware: Sequence[AgentMiddleware] = (),
    max_model_calls: int = 6,
    max_tool_calls: int = 4,
) -> CompiledStateGraph:
    """The shop assistant with its guardrails: privacy, limits, an order size cap and a human approval."""
    middleware: list[AgentMiddleware] = [
        *make_privacy_middleware(),
        *make_limits(max_model_calls, max_tool_calls),
        *extra_middleware,
        *([audit] if audit else []),
        cap_order_size,
        make_approval(),
    ]
    return create_agent(
        model,
        make_tools(orders),
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )


def _config(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


# `agent.invoke(...)` returns a dictionary. When a middleware paused the run, it has the key `"__interrupt__"`, a list of
# interrupts; give back `Reply(pending=describe_requests(...))`. Otherwise the run is over: give back
# `Reply(answer=...)` with the text of the last message in `result["messages"]`.
def reply_from(result: dict[str, Any]) -> Reply:
    """Turn the result of `agent.invoke` into a `Reply`: an answer, or the actions that wait for a decision."""
    if result.get("__interrupt__"):
        return Reply(pending=describe_requests(result["__interrupt__"]))
    return Reply(answer=result["messages"][-1].text)


# Clean the question with `clean_question`, call the agent with it as a user message and the config
# `{"configurable": {"thread_id": thread_id}}` (a checkpointer saves each thread's conversation under its id), and
# return `reply_from(result)`.
def ask_agent(agent: CompiledStateGraph, question: str, thread_id: str) -> Reply:
    """Ask the agent a question in one conversation (`thread_id`). The reply can be an answer or a request for approval."""
    question = clean_question(question)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, _config(thread_id))
    return reply_from(result)


# A paused run is saved in the checkpoint. `agent.get_state(config).interrupts` holds its interrupts: an empty tuple
# when nothing waits. Give back `describe_requests(...)` of them.
def pending_approvals(agent: CompiledStateGraph, thread_id: str) -> list[str]:
    """The actions in this conversation that wait for a person's decision. An empty list means nothing waits."""
    return describe_requests(agent.get_state(_config(thread_id)).interrupts)


# If nothing waits on this thread, raise `ValueError(f"Nothing is waiting for approval in thread {thread_id!r}.")`:
# resuming a thread with nothing paused does not fail by itself: it starts the agent with no question at all.
# Otherwise count the waiting actions with `pending_approvals`, make one decision for each, and resume with
# `agent.invoke(Command(resume={"decisions": [...]}), config)`. A decision is `{"type": "approve"}`, or for a
# rejection `{"type": "reject", "message": reason}`, with the `message` left out when `reason` is `None`.
# Give back `reply_from(result)`: the agent can pause again if the model asks for another order.
def decide(agent: CompiledStateGraph, thread_id: str, approve: bool, reason: str | None = None) -> Reply:
    """Approve or reject every action that waits in this conversation, and let the agent carry on."""
    waiting = pending_approvals(agent, thread_id)
    if not waiting:
        raise ValueError(f"Nothing is waiting for approval in thread {thread_id!r}.")
    decision: dict[str, Any] = {"type": "approve"} if approve else {"type": "reject"}
    if not approve and reason is not None:
        decision["message"] = reason
    result = agent.invoke(Command(resume={"decisions": [decision] * len(waiting)}), _config(thread_id))
    return reply_from(result)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Please order 3 of MUG-01."
    orders: list[dict[str, Any]] = []
    audit = AuditLog()
    agent = make_support_agent(make_model(), orders, audit=audit)
    reply = ask_agent(agent, question, "demo")
    while reply.needs_approval:
        print("Waiting for your decision:", *reply.pending, sep="\n  ")
        answer = input("Approve? [y/N] ").strip().lower() == "y"
        reply = decide(agent, "demo", answer, None if answer else "The person said no.")
    print(reply.answer)
    print("\nOrders placed:", orders)
    print("\nWhat the audit log saw:", *audit.lines, sep="\n  ")


if __name__ == "__main__":
    main()
