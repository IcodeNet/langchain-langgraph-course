"""Lesson 11: Multi-agent graphs.

Run it with a model server running: `python main.py ord-1001 "Can I send my mug back?"`.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The orders that the shop can look up: the item, and how many days ago it was delivered (`None` while it is still on its
# way). The ids and items are made up.
ORDERS: dict[str, dict[str, Any]] = {
    "ord-1001": {"item": "mug", "delivered_days_ago": 12},
    "ord-1002": {"item": "kettle", "delivered_days_ago": None},
    "ord-1003": {"item": "lamp", "delivered_days_ago": 45},
}

# An item can be returned up to this many days after it was delivered. Day 30 itself is still inside the window.
RETURN_WINDOW_DAYS = 30

# The two specialists, in the order that their reports appear in an answer.
SPECIALISTS = ("orders", "returns")

# The stop rule of the supervisor: in one question it hands work to a specialist at most this many times. Each of the two
# specialists can be asked once, and the third hand-off leaves room for one second look. After that, a person takes over.
MAX_HOPS = 3

# The recursion limit: the number of steps that LangGraph allows before it stops a run with GraphRecursionError. A step is one
# round of nodes, and a subgraph counts as one step of the graph that holds it. The longest run here is the supervisor, three
# rounds of a specialist and the supervisor, and the hand-over to a person: 8 steps. That run needs a limit of at least 9 (with
# 8 it fails, because LangGraph checks the limit once more after the last step). 25 is a safety net that it never reaches.
RECURSION_LIMIT = 25

# The supervisor's instructions. A small model chooses better from a short, fixed list: one line for each specialist with what
# it can tell, and a reminder that a specialist answers from the same order data every time. The message that goes with it lists
# the choices that are left (see `choices_left`), so the model is not offered a specialist that has already reported.
SUPERVISOR_PROMPT = (
    "You lead a shop's support team and choose who works next on a customer's question.\n"
    "Specialists:\n"
    "- orders: says where the order is and when it was delivered.\n"
    "- returns: says whether the item can be sent back.\n"
    "A specialist reads the same order every time, so asking one again tells you nothing new.\n"
    "Read the question, the reports so far and the choices left. Reply with one word only, taken from the choices left "
    "(orders, returns or finish). Reply finish when the reports answer every part of the question."
)

# Demo text for the lesson: the promise of "2 working days" is made up, and a real shop would use its own service level.
ESCALATION_ANSWER = "I have passed your question to a person in the support team, who replies by email within 2 working days."


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class SupportState(TypedDict):
    """The state of the support graph, the parent graph: the data that its nodes share.

    The caller sends `question` and `order_id`. `order_report` and `return_report` are what the two specialists write
    back, `hops` counts the hand-offs to specialists, `last_specialist` names the specialist of the last hand-off (empty
    before the first), and `status` (`answered` or `escalated`) and `answer` are the result. None of the keys has a
    reducer, so an update replaces what was there. A key that no node has set yet may be missing, so a node reads it with
    `state.get(...)`.
    """

    question: str
    order_id: str
    order_report: str
    return_report: str
    hops: int
    last_specialist: str
    status: str
    answer: str


class OrdersState(TypedDict):
    """The state of the orders subgraph. It shares `order_id` (in) and `order_report` (out) with `SupportState`.

    `order` is private to the subgraph: `SupportState` has no key of that name, so it never reaches the parent graph.
    """

    order_id: str
    order: dict[str, Any]
    order_report: str


class ReturnsState(TypedDict):
    """The state of the returns subgraph. It shares no key with `SupportState`, so a wrapper node translates both ways."""

    item: str
    delivered_days_ago: int | None
    verdict: str


@dataclass(frozen=True)
class SupportResult:
    """What a caller sees after a run: `status` is `answered` or `escalated`, `answer` is the text for the customer and
    `hand_offs` is how many times the supervisor handed work to a specialist."""

    status: str
    answer: str
    hand_offs: int


def thread_config(thread_id: str) -> dict[str, Any]:
    """The config that selects the conversation `thread_id`, as in lesson 9. A blank id raises `ValueError`."""
    if not thread_id.strip():
        raise ValueError("The thread id must not be empty.")
    return {"configurable": {"thread_id": thread_id}}


def lookup_order(order_id: str) -> dict[str, Any]:
    """The order with this id, or `ValueError("Unknown order: <the id>")`."""
    if order_id not in ORDERS:
        raise ValueError(f"Unknown order: {order_id}")
    return ORDERS[order_id]


def days(count: int) -> str:
    """A number of days for people: `1 day`, `12 days`."""
    return f"{count} day" if count == 1 else f"{count} days"


def reports_of(state: SupportState) -> dict[str, str]:
    """The reports that the specialists have written so far, by specialist, without the empty ones."""
    found = {"orders": state.get("order_report", ""), "returns": state.get("return_report", "")}
    return {name: text for name, text in found.items() if text}


def start_input(question: str, order_id: str) -> dict[str, Any]:
    """The input of a new question. A blank question or an unknown order raises `ValueError`, before anything runs.

    It sets every key that a run changes, not only `question` and `order_id`. With a checkpointer, the state of a
    thread is kept between questions, so `hops`, `last_specialist` and the two reports of the last question would still
    be there, and the supervisor would start the new question with the old counts and the old answers.
    """
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("The question must not be empty.")
    lookup_order(order_id)
    return {
        "question": cleaned,
        "order_id": order_id,
        "order_report": "",
        "return_report": "",
        "hops": 0,
        "last_specialist": "",
        "status": "",
        "answer": "",
    }


def choices_left(state: SupportState) -> list[str]:
    """The choices that the supervisor offers the model: the specialists that have not reported yet, in the order of
    `SPECIALISTS`, then `finish` once there is at least one report. With both reports in, only `finish` is left."""
    reports = reports_of(state)
    left = [name for name in SPECIALISTS if name not in reports]
    return left + ["finish"] if reports else left


def edges_of(graph: CompiledStateGraph) -> set[tuple[str, str, bool]]:
    """Every edge of a graph as `(from, to, conditional)`, where `conditional` is true for an edge that a router may choose."""
    return {(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges}


# --- The orders specialist: a subgraph that shares keys with the parent ------------------------------------------


# The first node of the orders subgraph. Look the order up with `lookup_order(state["order_id"])` and return it as the
# update `{"order": <the order>}`. `order` is a key of `OrdersState` only: it is private to this subgraph.
def find_order_node(state: OrdersState) -> dict[str, Any]:
    """Node `find_order`: put the order in the subgraph's own state."""
    return {"order": lookup_order(state["order_id"])}


# The second node: write the report for the supervisor as `{"order_report": <text>}`. For an order that has been delivered the
# text is `Order <id> (<item>) was delivered <days> ago.` with `days(...)`, for example `Order ord-1001 (mug) was delivered
# 12 days ago.` For one that has not (`delivered_days_ago` is `None`) it is `Order <id> (<item>) has shipped and is on its
# way.` Read the order from the state that the first node filled in.
def describe_order_node(state: OrdersState) -> dict[str, Any]:
    """Node `describe_order`: write what the orders specialist found."""
    order = state["order"]
    label = f"Order {state['order_id']} ({order['item']})"
    if order["delivered_days_ago"] is None:
        return {"order_report": f"{label} has shipped and is on its way."}
    return {"order_report": f"{label} was delivered {days(order['delivered_days_ago'])} ago."}


# Build and compile the orders subgraph with `StateGraph(OrdersState)`: the nodes `find_order` and `describe_order`, and the
# edges START to `find_order`, `find_order` to `describe_order` and `describe_order` to END. Compile it with `compile()` and no
# checkpointer: when the parent graph is compiled with one, the subgraph uses it too.
def build_orders_graph() -> CompiledStateGraph:
    """The orders specialist as a compiled graph, ready to be used as a node of the support graph."""
    graph = StateGraph(OrdersState)
    graph.add_node("find_order", find_order_node)
    graph.add_node("describe_order", describe_order_node)
    graph.add_edge(START, "find_order")
    graph.add_edge("find_order", "describe_order")
    graph.add_edge("describe_order", END)
    return graph.compile()


# --- The returns specialist: a subgraph with its own schema, and a wrapper node ---------------------------------


# The first node of the returns subgraph. It decides where to go, so it returns a `Command` and not a plain update. An item that
# has not been delivered (`delivered_days_ago` is `None`) cannot be sent back, and there is nothing more for this subgraph to
# do: hand the question back up to the parent graph at once, with
# `Command(graph=Command.PARENT, goto="supervisor", update={"return_report": <text>})`, where the text is `The <item> has not been
# delivered yet, so it cannot be returned.` `Command.PARENT` means the closest parent graph, so `goto` and `update` are about
# the support graph: `supervisor` is a node of the parent, and `return_report` is a key of `SupportState`. Otherwise carry on
# inside this subgraph with `Command(goto="check_window")`. The return annotation lists the nodes that `goto` may name in this subgraph, and
# LangGraph reads it to draw the edge.
def check_delivered_node(state: ReturnsState) -> Command[Literal["check_window"]]:
    """Node `check_delivered`: hand an undelivered item back to the supervisor, and let a delivered one carry on."""
    if state["delivered_days_ago"] is None:
        return Command(
            graph=Command.PARENT,
            goto="supervisor",
            update={"return_report": f"The {state['item']} has not been delivered yet, so it cannot be returned."},
        )
    return Command(goto="check_window")


# The second node: the verdict, as `{"verdict": <text>}`. Up to `RETURN_WINDOW_DAYS` days is inside the window, and day 30 itself is
# inside. Inside: `The <item> can be returned: it was delivered <days> ago, inside the 30-day window.` Outside: `The <item>
# cannot be returned: it was delivered <days> ago, outside the 30-day window.` Use `days(...)` and `RETURN_WINDOW_DAYS`.
def check_window_node(state: ReturnsState) -> dict[str, Any]:
    """Node `check_window`: is the item still inside the return window?"""
    age = state["delivered_days_ago"]
    assert age is not None  # check_delivered has already sent an undelivered item up to the parent
    inside = age <= RETURN_WINDOW_DAYS
    return {
        "verdict": (
            f"The {state['item']} {'can' if inside else 'cannot'} be returned: it was delivered {days(age)} ago, "
            f"{'inside' if inside else 'outside'} the {RETURN_WINDOW_DAYS}-day window."
        )
    }


# Build and compile the returns subgraph with `StateGraph(ReturnsState)`: the nodes `check_delivered` and `check_window`, the
# edge START to `check_delivered` and the edge `check_window` to END. There is no edge out of `check_delivered`, because the
# `Command` that it returns names the next node.
def build_returns_graph() -> CompiledStateGraph:
    """The returns specialist as a compiled graph."""
    graph = StateGraph(ReturnsState)
    graph.add_node("check_delivered", check_delivered_node)
    graph.add_node("check_window", check_window_node)
    graph.add_edge(START, "check_delivered")
    graph.add_edge("check_window", END)
    return graph.compile()


# The wrapper node: it makes the returns subgraph usable in the support graph, although the two have different state. `make_returns_node
# (returns_graph)` returns a function `returns_node(state)`. It looks the order up with `lookup_order(state["order_id"])`, runs
# `returns_graph.invoke({"item": <the item>, "delivered_days_ago": <the days>})` and returns `{"return_report": <the verdict>}`. Do not wrap
# the call in a `try` that catches every exception: the `Command` that `check_delivered` sends to the parent travels as an exception through
# this function, and swallowing it would stop the hand-off.
def make_returns_node(returns_graph: CompiledStateGraph) -> Callable[[SupportState], dict[str, Any]]:
    """Make the node `returns`: translate the parent's state into the subgraph's, run it, and translate the answer back."""

    def returns_node(state: SupportState) -> dict[str, Any]:
        order = lookup_order(state["order_id"])
        result = returns_graph.invoke({"item": order["item"], "delivered_days_ago": order["delivered_days_ago"]})
        return {"return_report": result["verdict"]}

    return returns_node


# --- The supervisor ----------------------------------------------------------------------------------------------


# Read the model's reply as a choice. Take the first word of the reply, in lower case, without the marks that models put around it
# (spaces, full stops, commas, exclamation and question marks, colons, semicolons, quotation marks, back-ticks and asterisks). If it is
# `orders`, `returns` or `finish`, return it. Anything else, including an empty reply, is `"escalate"`: a reply that the supervisor
# cannot understand goes to a person.
def parse_choice(text: str) -> str:
    """The supervisor's choice: `orders`, `returns`, `finish` or `escalate`."""
    words = text.strip().lower().split()
    word = words[0].strip(" .,!?:;\"'`*") if words else ""
    return word if word in (*SPECIALISTS, "finish") else "escalate"


# Make the supervisor node. `make_supervisor_node(model)` returns a function `supervisor_node(state)` that returns a `Command`.
# 1. The stop rule comes first: when `state.get("hops", 0)` is `MAX_HOPS` or more, return `Command(goto="escalate")` without asking
#    the model. A supervisor that counts its hand-offs cannot loop for ever.
# 2. Otherwise ask the model: `model.invoke([SystemMessage(SUPERVISOR_PROMPT), HumanMessage(<text>)])`, where the text is four lines:
#    `Question: <question>`, `Order: <order id>`, `Reports so far: <reports>` and `Choices left: <choices>`. The reports are `none yet`,
#    or each report as `<specialist>: <text>` joined with `; ` (use `reports_of(state)`). The choices are `choices_left(state)` joined
#    with `, `.
# 3. Read the reply with `parse_choice`. The specialist of the last hand-off (`state.get("last_specialist", "")`) is never sent again
#    straight away: nothing has changed since it reported, so it would write the same report. When the model names it, return
#    `Command(goto="escalate")`. For another specialist return
#    `Command(goto=<the choice>, update={"hops": <hops + 1>, "last_specialist": <the choice>})`: a hand-off, which goes to a specialist
#    and counts. For `finish`, when there is at least one report, return `Command(goto="finish")`. For everything else (including
#    `finish` with no report at all) return `Command(goto="escalate")`.
# The return annotation lists every node that `goto` may name, so that LangGraph can draw the edges and check them.
def make_supervisor_node(
    model: BaseChatModel,
) -> Callable[[SupportState], Command[Literal["orders", "returns", "finish", "escalate"]]]:
    """Make the node `supervisor`: the model chooses the next specialist, and a counter ends the loop."""

    def supervisor_node(state: SupportState) -> Command[Literal["orders", "returns", "finish", "escalate"]]:
        hops = state.get("hops", 0)
        if hops >= MAX_HOPS:
            return Command(goto="escalate")
        reports = reports_of(state)
        so_far = "; ".join(f"{name}: {text}" for name, text in reports.items()) or "none yet"
        text = (
            f"Question: {state['question']}\nOrder: {state['order_id']}\nReports so far: {so_far}\n"
            f"Choices left: {', '.join(choices_left(state))}"
        )
        reply = model.invoke([SystemMessage(SUPERVISOR_PROMPT), HumanMessage(text)])
        choice = parse_choice(reply.text)
        if choice in SPECIALISTS and choice != state.get("last_specialist", ""):
            return Command(goto=choice, update={"hops": hops + 1, "last_specialist": choice})
        if choice == "finish" and reports:
            return Command(goto="finish")
        return Command(goto="escalate")

    return supervisor_node


# The node that ends a good run. Join the reports that exist (`reports_of(state)`), in the order of `SPECIALISTS`, with a space, and
# return `{"status": "answered", "answer": <the text>}`.
def finish_node(state: SupportState) -> dict[str, Any]:
    """Node `finish`: the answer is what the specialists reported."""
    return {"status": "answered", "answer": " ".join(reports_of(state).values())}


# The node that hands the question to a person. Return `{"status": "escalated", "answer": ESCALATION_ANSWER}`.
def escalate_node(state: SupportState) -> dict[str, Any]:
    """Node `escalate`: a person takes over."""
    return {"status": "escalated", "answer": ESCALATION_ANSWER}


# Build the support graph with `StateGraph(SupportState)`.
# - Nodes: `supervisor` (make_supervisor_node(model)), `orders` (the compiled orders subgraph, added as it is), `returns` (the wrapper from
#   `make_returns_node` around the compiled returns subgraph), `finish` and `escalate`.
# - Edges: START to `supervisor`; `orders` to `supervisor`; `returns` to `supervisor`; `finish` to END; `escalate` to END. The supervisor has no
#   edges out: its `Command` names the next node.
# Compile it with `graph.compile(checkpointer=checkpointer)`. `checkpointer` may be `None`. A checkpointer on the parent is shared by the subgraphs.
def build_support_graph(model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """The support graph: a supervisor that hands each question to the orders and returns specialists, and then finishes."""
    graph = StateGraph(SupportState)
    graph.add_node("supervisor", make_supervisor_node(model))
    graph.add_node("orders", build_orders_graph())
    graph.add_node("returns", make_returns_node(build_returns_graph()))
    graph.add_node("finish", finish_node)
    graph.add_node("escalate", escalate_node)
    graph.add_edge(START, "supervisor")
    graph.add_edge("orders", "supervisor")
    graph.add_edge("returns", "supervisor")
    graph.add_edge("finish", END)
    graph.add_edge("escalate", END)
    return graph.compile(checkpointer=checkpointer)


# Run one question and return a `SupportResult`. Build the input with `start_input(question, order_id)` (it refuses a blank question and an
# unknown order before anything runs), then call `graph.invoke(input, config)` where the config is `thread_config(thread_id)` with
# `"recursion_limit": RECURSION_LIMIT` added. Return `SupportResult(output["status"], output["answer"], output["hops"])`.
def ask_support(graph: CompiledStateGraph, thread_id: str, question: str, order_id: str) -> SupportResult:
    """Ask the support graph one question about one order, on the conversation `thread_id`."""
    config = {**thread_config(thread_id), "recursion_limit": RECURSION_LIMIT}
    output = graph.invoke(start_input(question, order_id), config)
    return SupportResult(output["status"], output["answer"], output["hops"])


# Run one question with `graph.stream(input, config, stream_mode="updates", subgraphs=True)` and return the nodes that ran, in order, as a list
# of text. The input and the config are the same as in `ask_support`. With `subgraphs=True`, every chunk is a pair `(namespace, update)`.
# The namespace is a tuple that names the subgraphs that the chunk came from: `()` for the support graph itself, and `("orders:<task id>",)`
# for a node inside the orders subgraph. The text after the colon is an id that is new in every run, so keep only what is before it.
# `update` is a dictionary `{node name: that node's update}`. For each node name, add the names of the subgraphs, then the node's name, joined with
# `/`: `supervisor`, or `orders/find_order`.
def stream_support(graph: CompiledStateGraph, thread_id: str, question: str, order_id: str) -> list[str]:
    """The nodes that ran for one question, in order, including the ones inside the specialists."""
    config = {**thread_config(thread_id), "recursion_limit": RECURSION_LIMIT}
    ran: list[str] = []
    for namespace, update in graph.stream(
        start_input(question, order_id), config, stream_mode="updates", subgraphs=True
    ):
        path = [part.split(":")[0] for part in namespace]
        ran.extend("/".join([*path, node]) for node in update)
    return ran


def main() -> None:
    order_id = sys.argv[1] if len(sys.argv) > 1 else "ord-1001"
    question = sys.argv[2] if len(sys.argv) > 2 else "Where is my order, and can I send it back?"
    graph = build_support_graph(make_model(), InMemorySaver())
    for step in stream_support(graph, "demo", question, order_id):
        print("ran:", step)
    state = graph.get_state(thread_config("demo")).values
    print("Reports:", reports_of(state))  # type: ignore[arg-type]
    print("Answer:", state["answer"])


if __name__ == "__main__":
    main()
