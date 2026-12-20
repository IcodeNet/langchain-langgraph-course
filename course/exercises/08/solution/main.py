"""Lesson 8: LangGraph basics.

Run it with a model server running: `python main.py "Where is my parcel?"`.
"""

import operator
import sys
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# The words that tell the router what a question is about. A question belongs to the first topic (in this order) that
# has one of its words somewhere in the question, in capitals or not. A question with none of them is "other".
TOPIC_KEYWORDS = {
    "delivery": ("deliver", "parcel", "shipping", "tracking", "courier"),
    "returns": ("return", "refund", "exchange", "send it back"),
}

# The fixed answers of the three branches. They are short on purpose: the point of the lesson is the graph, not the text.
DELIVERY_ANSWER = "Standard delivery takes 3 to 5 working days and costs £3.95. Orders over £40 ship free."
RETURNS_ANSWER = (
    "You can return most items within 30 days of delivery for a full refund. "
    "Email returns@example-shop.test with your order number."
)
ESCALATION_ANSWER = "I have passed your question to a person in the support team, who replies by email within 2 working days."

# The loop of the second graph. A draft longer than MAX_REPLY_CHARS characters is too long for a chat bubble. The model
# gets MAX_ATTEMPTS tries (the first draft and the rewrites together); then the question goes to a person.
MAX_REPLY_CHARS = 120
MAX_ATTEMPTS = 3

# The recursion limit: the number of steps after which LangGraph stops a run with GraphRecursionError. A step is one round
# of nodes running, and a run of n steps needs a limit of at least n + 1. This graph takes at most 7 steps (three drafts,
# three checks and the hand-over to a person), so 25 is a safety net that it never reaches.
RECURSION_LIMIT = 25

DRAFT_SYSTEM_PROMPT = (
    "You are a shop assistant. Answer the customer's question in one or two short sentences. "
    f"Keep the whole answer under {MAX_REPLY_CHARS} characters."
)


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class SupportState(TypedDict):
    """The state of the support graph: the data that every node can read and that nodes update.

    `visited` has a reducer, `operator.add`: an update to it is added to the end of the list that is already there. The
    other keys have no reducer, so an update replaces what was there. A key without a reducer is absent from the state
    until a node sets it, so a node reads it with `state.get("topic")`.
    """

    question: str
    topic: str
    answer: str
    visited: Annotated[list[str], operator.add]


class DraftState(TypedDict):
    """The state of the drafting loop: the question, every draft so far, and how the loop is going."""

    question: str
    drafts: Annotated[list[str], operator.add]
    attempts: int
    approved: bool
    answer: str
    visited: Annotated[list[str], operator.add]


def node_names(graph: CompiledStateGraph) -> list[str]:
    """The names of the nodes that were added to a graph, without the built-in START and END."""
    return [name for name in graph.get_graph().nodes if name not in (START, END)]


def edges_of(graph: CompiledStateGraph) -> set[tuple[str, str, bool]]:
    """Every edge of a graph as `(from, to, conditional)`, where `conditional` is true for an edge that a router may choose."""
    return {(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges}


def draw(graph: CompiledStateGraph) -> str:
    """The graph as Mermaid text, a plain-text way to describe a diagram that many viewers can draw."""
    return graph.get_graph().draw_mermaid()


# A node that cleans the question. Read `state["question"]`, strip the spaces around it and return the update
# `{"question": <the cleaned question>, "visited": ["clean"]}`. A blank question raises
# `ValueError("The question must not be empty.")`. A node returns only the keys that it changes.
def clean_node(state: SupportState) -> dict[str, Any]:
    """Node `clean`: strip the spaces around the question."""
    question = state["question"].strip()
    if not question:
        raise ValueError("The question must not be empty.")
    return {"question": question, "visited": ["clean"]}


# Decide what a question is about. Lower-case the question, then go through `TOPIC_KEYWORDS` in order: the first topic
# that has any of its keywords inside the question is the answer (`"delivery"` or `"returns"`). If no topic matches,
# return `"other"`. A question about both a parcel and a refund is a delivery question, because delivery comes first.
def topic_of(question: str) -> str:
    """The topic of a question: `delivery`, `returns` or `other`."""
    lowered = question.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "other"


# A node that classifies the question. Return `{"topic": topic_of(state["question"]), "visited": ["classify"]}`.
def classify_node(state: SupportState) -> dict[str, Any]:
    """Node `classify`: put the topic of the question in the state."""
    return {"topic": topic_of(state["question"]), "visited": ["classify"]}


# The router for the conditional edge. It reads the state and returns a label: the state's `topic` if that is
# `"delivery"` or `"returns"`, and `"other"` for everything else, including a state that has no topic at all. Do not
# raise: a router that returns a label that the graph does not know crashes the run with a `KeyError`.
def route_by_topic(state: SupportState) -> str:
    """The label of the branch to take: `delivery`, `returns` or `other`."""
    topic = state.get("topic")
    return topic if topic in ("delivery", "returns") else "other"


# Make a node that answers with a fixed text. `make_answer_node("delivery", DELIVERY_ANSWER)` returns a function that
# takes the state and returns `{"answer": text, "visited": [name]}`. The factory lets one function body serve several
# nodes: each node it makes remembers its own name and text.
def make_answer_node(name: str, text: str) -> Callable[[Any], dict[str, Any]]:
    """Make a node that puts `text` in `answer` and records `name` in `visited`."""

    def answer_node(state: Any) -> dict[str, Any]:
        return {"answer": text, "visited": [name]}

    return answer_node


# Build the support graph with `StateGraph(SupportState)` and return `graph.compile()`.
# - Nodes (name, function): `clean` (clean_node), `classify` (classify_node), and the three answer nodes made with
#   `make_answer_node`: `delivery` (DELIVERY_ANSWER), `returns` (RETURNS_ANSWER) and `escalate` (ESCALATION_ANSWER).
# - Normal edges: START to `clean`, `clean` to `classify`, and each answer node to END.
# - One conditional edge, `add_conditional_edges("classify", route_by_topic, path_map)`, where the path map turns the
#   router's label into a node name: `"delivery"` to `delivery`, `"returns"` to `returns`, `"other"` to `escalate`.
def build_support_graph() -> CompiledStateGraph:
    """The support graph: clean the question, classify it, then answer or hand over to a person."""
    graph = StateGraph(SupportState)
    graph.add_node("clean", clean_node)
    graph.add_node("classify", classify_node)
    graph.add_node("delivery", make_answer_node("delivery", DELIVERY_ANSWER))
    graph.add_node("returns", make_answer_node("returns", RETURNS_ANSWER))
    graph.add_node("escalate", make_answer_node("escalate", ESCALATION_ANSWER))
    graph.add_edge(START, "clean")
    graph.add_edge("clean", "classify")
    graph.add_conditional_edges(
        "classify", route_by_topic, {"delivery": "delivery", "returns": "returns", "other": "escalate"}
    )
    for name in ("delivery", "returns", "escalate"):
        graph.add_edge(name, END)
    return graph.compile()


# Run the graph on one question and return the final state. `graph.invoke({"question": question})` runs the graph from
# START to END and returns the state as a dictionary.
def ask_support(graph: CompiledStateGraph, question: str) -> dict[str, Any]:
    """Run the support graph on a question and return the final state."""
    return graph.invoke({"question": question})


# Run the graph and collect what each node did, as it happens. `graph.stream(input, stream_mode="updates")` yields one
# dictionary for each node that ran, shaped `{node_name: update}`, where the update is exactly what the node returned.
# Return a list of `(node_name, update)` pairs in the order that the nodes ran.
def stream_support(graph: CompiledStateGraph, question: str) -> list[tuple[str, dict[str, Any]]]:
    """The steps of one run: a `(node name, update)` pair for every node that ran, in order."""
    steps: list[tuple[str, dict[str, Any]]] = []
    for chunk in graph.stream({"question": question}, stream_mode="updates"):
        steps.extend(chunk.items())
    return steps


# A node that asks the model for a draft answer. `make_draft_node(model)` returns a function that takes the state.
# - The first time, send two messages: `SystemMessage(DRAFT_SYSTEM_PROMPT)` and `HumanMessage(question)`.
# - If the state already holds drafts, the last one was too long. Send those two messages, then
#   `AIMessage(<the last draft>)`, then a `HumanMessage` that says how long that draft was and asks for a rewrite in at
#   most `MAX_REPLY_CHARS` characters. For example: `That is 150 characters. Rewrite it in at most 120 characters.`
# - Call `model.invoke(messages)` and return `{"drafts": [reply.text], "attempts": <attempts so far plus 1>,
#   "visited": ["draft"]}`. `attempts` has no reducer and is absent at the start, so read it with `state.get("attempts", 0)`.
def make_draft_node(model: BaseChatModel) -> Callable[[DraftState], dict[str, Any]]:
    """Make the node `draft`: ask the model for an answer, or for a shorter one if the last draft was too long."""

    def draft_node(state: DraftState) -> dict[str, Any]:
        messages: list[BaseMessage] = [SystemMessage(DRAFT_SYSTEM_PROMPT), HumanMessage(state["question"])]
        drafts = state.get("drafts", [])
        if drafts:
            last = drafts[-1]
            messages.append(AIMessage(last))
            messages.append(
                HumanMessage(f"That is {len(last)} characters. Rewrite it in at most {MAX_REPLY_CHARS} characters.")
            )
        reply = model.invoke(messages)
        return {"drafts": [reply.text], "attempts": state.get("attempts", 0) + 1, "visited": ["draft"]}

    return draft_node


# A node that checks the latest draft (the last item of `state["drafts"]`). Strip the spaces around it. The draft is
# approved when what is left is not empty and is at most `MAX_REPLY_CHARS` characters. Return
# `{"approved": <true or false>, "visited": ["check"]}`, and when the draft is approved add `"answer": <the stripped draft>`.
def check_node(state: DraftState) -> dict[str, Any]:
    """Node `check`: approve the latest draft if it fits in a chat bubble."""
    text = state["drafts"][-1].strip()
    approved = bool(text) and len(text) <= MAX_REPLY_CHARS
    update: dict[str, Any] = {"approved": approved, "visited": ["check"]}
    if approved:
        update["answer"] = text
    return update


# The router that holds the loop's stop condition. It reads the state after every check and returns where to go next:
# - `END` (the constant from langgraph.graph) when the draft is approved;
# - `"give_up"` when it is not approved and `attempts` has reached `MAX_ATTEMPTS`: no more tries;
# - `"draft"` otherwise: go round the loop again.
# Without the second rule a model that never writes a short answer would loop until the recursion limit stopped it.
def route_after_check(state: DraftState) -> str:
    """Where the loop goes after a check: `END`, `give_up` or back to `draft`."""
    if state["approved"]:
        return END
    if state["attempts"] >= MAX_ATTEMPTS:
        return "give_up"
    return "draft"


# Build the drafting loop with `StateGraph(DraftState)` and return `graph.compile()`.
# - Nodes: `draft` (make_draft_node(model)), `check` (check_node) and `give_up` (make_answer_node("give_up", ESCALATION_ANSWER)).
# - Normal edges: START to `draft`, `draft` to `check`, and `give_up` to END.
# - One conditional edge from `check` with the router `route_after_check`. Its path map can be a list of the places it
#   may return: `["draft", "give_up", END]`. The edge back to `draft` is what makes the loop.
def build_draft_graph(model: BaseChatModel) -> CompiledStateGraph:
    """The drafting loop: draft, check, and go round again until a draft fits or the tries run out."""
    graph = StateGraph(DraftState)
    graph.add_node("draft", make_draft_node(model))
    graph.add_node("check", check_node)
    graph.add_node("give_up", make_answer_node("give_up", ESCALATION_ANSWER))
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "check")
    graph.add_conditional_edges("check", route_after_check, ["draft", "give_up", END])
    graph.add_edge("give_up", END)
    return graph.compile()


# Run the drafting loop on one question and return the final state. Pass the recursion limit in the config, the second
# argument of `invoke`: `graph.invoke({"question": question}, {"recursion_limit": RECURSION_LIMIT})`.
def ask_with_drafts(graph: CompiledStateGraph, question: str) -> dict[str, Any]:
    """Run the drafting loop on a question and return the final state."""
    return graph.invoke({"question": question}, {"recursion_limit": RECURSION_LIMIT})


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Where is my parcel?"
    graph = build_support_graph()
    print("The graph, as Mermaid text (paste it into a Mermaid viewer to see the picture):")
    print(draw(graph))
    print("The steps of one run:")
    for node, update in stream_support(graph, question):
        print(f"  {node}: {update}")
    print("\nThe final state:", ask_support(graph, question))
    print("\nThe drafting loop, with the real model:")
    result = ask_with_drafts(build_draft_graph(make_model()), question)
    for number, text in enumerate(result["drafts"], start=1):
        print(f"  draft {number} ({len(text)} characters): {text}")
    print("Answer:", result["answer"], "\nPath:", " -> ".join(result["visited"]))


if __name__ == "__main__":
    main()
