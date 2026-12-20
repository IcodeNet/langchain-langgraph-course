"""Lesson 10: Human in the loop.

Run it with a model server running: `python main.py ord-1002`.
"""

import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field, model_validator

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The orders that the shop can refund: an order id, and what the customer paid in pence (100 pence make one pound, and
# whole pence avoid the rounding errors of decimals). The ids are made up. Order `ord-1002` cost £89.50.
ORDERS = {"ord-1001": 1999, "ord-1002": 8950, "ord-1003": 24900}

# A refund of this many pence or less is paid at once. A larger one waits for a person to decide. 5000 pence is £50.
AUTO_REFUND_LIMIT_PENCE = 5000

SUMMARY_PROMPT = (
    "You help a shop's support team. Write one short sentence that tells the person who must approve a refund "
    "what the customer asks for and why."
)


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class RefundState(TypedDict):
    """The state of the refund graph: the data that every node can read and that nodes update.

    The caller sends `order_id` and `reason`. The nodes fill in the rest as the run goes on, so a node reads a key that
    may not be there yet with `state.get(...)`. None of the keys has a reducer, so an update replaces what was there.
    `decision` is what the person chose (`approve`, `edit` or `reject`), `note` is the reason that they gave, and
    `status` is `refunded` or `declined` when the run is over.
    """

    order_id: str
    reason: str
    order_total_pence: int
    amount_pence: int
    summary: str
    decision: str
    note: str
    status: str
    message: str


class ReviewDecision(BaseModel):
    """What the person decides about a refund, and the shape that a resume value must have.

    `action` is `approve` (refund the amount as asked), `edit` (refund `amount_pence` instead) or `reject` (do not
    refund; `reason` says why, and is optional). Anything else is refused: an unknown action, an amount of zero or less,
    an amount that is not a whole number of pence (`True`, `"4500"` and `4500.0` are refused, not converted), a field
    that does not exist (a misspelt `amout_pence`), or an `edit` without an amount.
    """

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit", "reject"]
    amount_pence: int | None = Field(default=None, gt=0, strict=True)
    reason: str = ""

    @model_validator(mode="after")
    def _an_edit_needs_an_amount(self) -> "ReviewDecision":
        if self.action == "edit" and self.amount_pence is None:
            raise ValueError("An edit needs amount_pence.")
        return self


@dataclass(frozen=True)
class RefundResult:
    """What a caller sees after a run: `waiting`, `refunded` or `declined`.

    While `status` is `waiting`, `questions` holds what the graph asks the person. When the run is over, `message` is
    the text for the customer.
    """

    status: str
    message: str = ""
    questions: tuple[dict[str, Any], ...] = ()


def thread_config(thread_id: str) -> dict[str, Any]:
    """The config that selects the conversation `thread_id`, as in lesson 9. A blank id raises `ValueError`."""
    if not thread_id.strip():
        raise ValueError("The thread id must not be empty.")
    return {"configurable": {"thread_id": thread_id}}


# Turn a number of pence into text with the pound sign and two digits for the pence: `pounds(8950)` is `£89.50`,
# `pounds(1999)` is `£19.99` and `pounds(500)` is `£5.00`. Use integer division and remainder (`divmod`) and not a
# float, so that no rounding can creep in.
def pounds(pence: int) -> str:
    """Pence as pounds, for people: 8950 becomes `£89.50`."""
    whole, rest = divmod(pence, 100)
    return f"£{whole}.{rest:02d}"


# What the customer paid for an order, in pence: look `order_id` up in `ORDERS`. An id that is not there raises
# `ValueError("Unknown order: <the id>")`.
def order_total(order_id: str) -> int:
    """The total of an order in pence."""
    if order_id not in ORDERS:
        raise ValueError(f"Unknown order: {order_id}")
    return ORDERS[order_id]


# The first node. Read the order's total with `order_total(state["order_id"])` and return `{"order_total_pence": total,
# "amount_pence": total}`: the amount to refund starts as the whole total. A person may change `amount_pence` later.
def lookup_node(state: RefundState) -> dict[str, Any]:
    """Node `lookup`: find what the customer paid, and ask to refund all of it."""
    total = order_total(state["order_id"])
    return {"order_total_pence": total, "amount_pence": total}


# The router after `lookup`. A refund of `AUTO_REFUND_LIMIT_PENCE` or less goes straight to `"issue_refund"`; a larger one
# goes to `"summarise"`, which leads to a person. The limit itself is not "larger": exactly £50.00 is paid at once.
def route_by_amount(state: RefundState) -> str:
    """The label of the next node: `issue_refund` for a small refund, `summarise` for a large one."""
    return "issue_refund" if state["amount_pence"] <= AUTO_REFUND_LIMIT_PENCE else "summarise"


# Make the node that asks the model for a one-sentence summary for the person who will decide. `make_summarise_node(model)`
# returns a function `summarise_node(state)`. It calls `model.invoke([SystemMessage(SUMMARY_PROMPT), HumanMessage(<text>)])`
# where the text is `Order <id>, refund of <the amount as pounds>. The customer says: <the reason>`, and returns
# `{"summary": reply.text}`. This node runs BEFORE the one that pauses, on purpose: when the graph resumes, LangGraph runs
# the node that paused again from its first line, but it does not run the nodes that finished, so the model is asked once.
def make_summarise_node(model: BaseChatModel) -> Callable[[RefundState], dict[str, Any]]:
    """Make the node `summarise`: the model writes what the person needs to know."""

    def summarise_node(state: RefundState) -> dict[str, Any]:
        text = (
            f"Order {state['order_id']}, refund of {pounds(state['amount_pence'])}. "
            f"The customer says: {state['reason']}"
        )
        reply = model.invoke([SystemMessage(SUMMARY_PROMPT), HumanMessage(text)])
        return {"summary": reply.text}

    return summarise_node


# Check a decision against the order. Return `None` when it is fine. An `edit` to more than the order's total is not fine:
# return the sentence `The refund cannot be more than the order total of <total as pounds>.` The schema of
# `ReviewDecision` cannot check this, because it does not know the order. An `approve` or a `reject` is always fine.
def check_decision(decision: ReviewDecision, order_total_pence: int) -> str | None:
    """The problem with a decision, or `None` if there is none."""
    if decision.action == "edit" and decision.amount_pence is not None and decision.amount_pence > order_total_pence:
        return f"The refund cannot be more than the order total of {pounds(order_total_pence)}."
    return None


# The node that pauses. Build the question as a dictionary with the keys `question` (`Approve a refund of <amount as
# pounds> for order <id>?`), `order_id`, `amount_pence`, `reason`, `summary` and `options` (the list
# `["approve", "edit", "reject"]`). Then ask the person with `interrupt(request, response_schema=ReviewDecision)`. The graph
# stops there and returns; when a person resumes it, `interrupt` returns their answer, already checked against the schema,
# as a `ReviewDecision`. Look at it with `check_decision(decision, state["order_total_pence"])`. If there is a problem, ask
# again: add the key `problem` (the sentence) to the question and call `interrupt` again, and keep going until a decision
# is fine. Each call to `interrupt` in one node is a separate question, and the answers are matched to them in order.
# Return `{"decision": decision.action, "amount_pence": <the decision's amount for an edit, else the state's amount>,
# "note": decision.reason}`.
# Do not put anything with a side effect, or a model call, before an `interrupt` in this node: when the graph resumes, the
# node runs again from its first line.
def approval_node(state: RefundState) -> dict[str, Any]:
    """Node `approval`: pause for a person to approve, edit or reject the refund."""
    request: dict[str, Any] = {
        "question": f"Approve a refund of {pounds(state['amount_pence'])} for order {state['order_id']}?",
        "order_id": state["order_id"],
        "amount_pence": state["amount_pence"],
        "reason": state["reason"],
        "summary": state["summary"],
        "options": ["approve", "edit", "reject"],
    }
    while True:
        decision = interrupt(request, response_schema=ReviewDecision)
        problem = check_decision(decision, state["order_total_pence"])
        if problem is None:
            break
        request = {**request, "problem": problem}
    amount = decision.amount_pence if decision.action == "edit" and decision.amount_pence else state["amount_pence"]
    return {"decision": decision.action, "amount_pence": amount, "note": decision.reason}


# The router after `approval`: `"decline"` when the decision is `reject`, and `"issue_refund"` for `approve` and `edit`.
def route_after_approval(state: RefundState) -> str:
    """The label of the next node: `decline` or `issue_refund`."""
    return "decline" if state["decision"] == "reject" else "issue_refund"


# Make the node that pays. `make_issue_refund_node(ledger)` returns a function `issue_refund_node(state)`. The ledger is a
# list that stands for the shop's payment system: the node appends the pair `(order id, amount in pence)` to it, once,
# and returns `{"status": "refunded", "message": "Your refund of <amount as pounds> for order <id> has been issued."}`.
# Appending is a side effect that must happen once, which is why this node comes after the pause and never before it.
def make_issue_refund_node(ledger: list[tuple[str, int]]) -> Callable[[RefundState], dict[str, Any]]:
    """Make the node `issue_refund`: record the refund in the ledger and tell the customer."""

    def issue_refund_node(state: RefundState) -> dict[str, Any]:
        ledger.append((state["order_id"], state["amount_pence"]))
        return {
            "status": "refunded",
            "message": f"Your refund of {pounds(state['amount_pence'])} for order {state['order_id']} has been issued.",
        }

    return issue_refund_node


# The node for a rejected refund. Return `{"status": "declined", "message": ...}`, where the message is `We could not refund
# order <id>.` and, when the person gave a reason (`state["note"]` is not empty), a space and `Reason: <the reason>`.
# `note` is only in the state after a person has decided, so read it with `state.get("note", "")`.
def decline_node(state: RefundState) -> dict[str, Any]:
    """Node `decline`: tell the customer that the refund was not made."""
    message = f"We could not refund order {state['order_id']}."
    note = state.get("note", "")
    if note:
        message += f" Reason: {note}"
    return {"status": "declined", "message": message}


# Build the refund graph with `StateGraph(RefundState)`: the nodes `lookup`, `summarise` (make_summarise_node(model)),
# `approval`, `issue_refund` (make_issue_refund_node(ledger)) and `decline`.
# - Edges: START to `lookup`, `summarise` to `approval`, `issue_refund` to END and `decline` to END.
# - Conditional edges: from `lookup` with `route_by_amount` (it returns the name of a node, so a list of the two places it may
#   return is enough), and from `approval` with `route_after_approval`.
# Compile it with `graph.compile(checkpointer=checkpointer)`. A graph that pauses must be compiled with a checkpointer: the
# pause saves the state, and the resume loads it. `checkpointer` may be `None`, which is the mistake to see for yourself.
def build_refund_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None,
    ledger: list[tuple[str, int]],
) -> CompiledStateGraph:
    """The refund graph: look the order up, pay a small refund at once, and ask a person about a large one."""
    graph = StateGraph(RefundState)
    graph.add_node("lookup", lookup_node)
    graph.add_node("summarise", make_summarise_node(model))
    graph.add_node("approval", approval_node)
    graph.add_node("issue_refund", make_issue_refund_node(ledger))
    graph.add_node("decline", decline_node)
    graph.add_edge(START, "lookup")
    graph.add_conditional_edges("lookup", route_by_amount, ["issue_refund", "summarise"])
    graph.add_edge("summarise", "approval")
    graph.add_conditional_edges("approval", route_after_approval, ["issue_refund", "decline"])
    graph.add_edge("issue_refund", END)
    graph.add_edge("decline", END)
    return graph.compile(checkpointer=checkpointer)


# Turn what `graph.invoke` returned into a `RefundResult`. A run that stopped at an interrupt returns the state so far with
# one more key, `"__interrupt__"`, a list of `Interrupt` objects; each one's `.value` is the dictionary that the node passed
# to `interrupt`. Give back `RefundResult("waiting", questions=<those values, as a tuple>)`. Otherwise the run is over: give
# back `RefundResult(output["status"], output["message"])`.
def to_result(output: Mapping[str, Any]) -> RefundResult:
    """Read the output of a run: waiting for a person, or finished."""
    interrupts = output.get("__interrupt__")
    if interrupts:
        return RefundResult("waiting", questions=tuple(item.value for item in interrupts))
    return RefundResult(output["status"], output["message"])


# What a thread is waiting for, as a list of the dictionaries that the nodes passed to `interrupt`. A paused run is saved
# in its checkpoint: `graph.get_state(thread_config(thread_id)).interrupts` is a tuple of `Interrupt` objects, empty when
# nothing waits (and for a thread that does not exist). Return each one's `.value`.
def waiting_requests(graph: CompiledStateGraph, thread_id: str) -> list[dict[str, Any]]:
    """The questions that the thread is waiting for a person to answer, or `[]`."""
    return [item.value for item in graph.get_state(thread_config(thread_id)).interrupts]


# Start a refund and return the result. Strip `reason`; a blank one raises `ValueError("The reason must not be empty.")`.
# Call `order_total(order_id)` so that an unknown order fails now, before the run saves anything. If the thread is already
# waiting for a decision, raise `ValueError("Thread <id> is already waiting for a decision.")`: a new input on a paused
# thread would start a new run and drop the question that waits. Then run
# `graph.invoke({"order_id": order_id, "reason": reason}, thread_config(thread_id))` and give it to `to_result`.
def start_refund(graph: CompiledStateGraph, thread_id: str, order_id: str, reason: str) -> RefundResult:
    """Start a refund on `thread_id`. The result says `waiting` if a person must decide."""
    cleaned = reason.strip()
    if not cleaned:
        raise ValueError("The reason must not be empty.")
    order_total(order_id)
    if waiting_requests(graph, thread_id):
        raise ValueError(f"Thread {thread_id} is already waiting for a decision.")
    return to_result(graph.invoke({"order_id": order_id, "reason": cleaned}, thread_config(thread_id)))


# Give the person's decision to a paused run and return the new result. First check that something waits: when
# `waiting_requests` is empty raise `ValueError("Nothing is waiting for a decision on thread <id>.")`, because resuming a
# thread that is not paused does not fail by itself; it runs the graph from the start with no input. Then resume with
# `graph.invoke(Command(resume=decision), thread_config(thread_id))` and give the output to `to_result`. `decision` is a
# `ReviewDecision` or a dictionary with the same fields, and LangGraph checks it against the schema; a wrong one raises a
# pydantic `ValidationError` and the run stays paused, so the person can answer again.
def decide(graph: CompiledStateGraph, thread_id: str, decision: ReviewDecision | dict[str, Any]) -> RefundResult:
    """Resume the paused run on `thread_id` with the person's decision."""
    if not waiting_requests(graph, thread_id):
        raise ValueError(f"Nothing is waiting for a decision on thread {thread_id}.")
    return to_result(graph.invoke(Command(resume=decision), thread_config(thread_id)))


# Written for you: read what a person typed at the terminal and make a decision. `approve`; `edit 45.50` (a new amount in
# pounds); `reject` or `reject Item not eligible`. Anything else raises `ValueError`.
def parse_answer(text: str) -> ReviewDecision:
    """Turn a typed answer into a `ReviewDecision`."""
    word, _, rest = text.strip().partition(" ")
    word = word.lower()
    if word == "approve" and not rest:
        return ReviewDecision(action="approve")
    if word == "edit":
        # Whole pounds, or pounds and one or two digits of pence. A decimal (not a float) turns it into pence exactly, so
        # `edit 1.005` is refused and not rounded to 100 pence, and `inf`, `nan` and `1e5` are not amounts at all.
        # `re.ASCII` makes `\d` mean 0 to 9 only; without it, digits of other scripts, such as `edit ٤٥`, would match.
        if not re.fullmatch(r"\d+(\.\d{1,2})?", rest.strip(), re.ASCII):
            raise ValueError("Type edit and an amount in pounds with at most two decimal places, for example: edit 45.50")
        return ReviewDecision(action="edit", amount_pence=int(Decimal(rest.strip()) * 100))
    if word == "reject":
        return ReviewDecision(action="reject", reason=rest.strip())
    raise ValueError("Type approve, edit AMOUNT or reject REASON.")


def main() -> None:
    order_id = sys.argv[1] if len(sys.argv) > 1 else "ord-1002"
    ledger: list[tuple[str, int]] = []
    graph = build_refund_graph(make_model(), InMemorySaver(), ledger)
    result = start_refund(graph, "demo", order_id, "The mug arrived broken.")
    while result.status == "waiting":
        for question in result.questions:
            print(question["question"])
            print("  The customer says:", question["reason"])
            print("  Summary:", question["summary"])
            if "problem" in question:
                print("  Problem:", question["problem"])
        try:
            result = decide(graph, "demo", parse_answer(input("approve, edit AMOUNT or reject REASON: ")))
        except ValueError as error:
            print(error)
    print(result.message)
    print("Payments made:", ledger)


if __name__ == "__main__":
    main()
