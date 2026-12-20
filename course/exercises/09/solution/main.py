"""Lesson 9: Persistence and memory.

Run it with a model server running: `python main.py`.
"""

import re
import sys
from collections.abc import Callable, Mapping
from typing import Annotated, Any, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

SYSTEM_PROMPT = "You are a friendly assistant for an online shop. Answer in one or two short sentences."

# Long-term memory lives in a store, filed under a namespace: a tuple of labels, like the folders of a path. The facts about
# one customer are filed under `("customers", <the customer's id>)`, and `FACTS_ROOT` is the first label.
FACTS_ROOT = "customers"

# `store.search` returns 10 items unless you ask for more, and it does not say when it has left some out. Asking for up to
# MAX_FACTS makes the limit a number that you chose, and 50 is far more facts than one customer has in this lesson.
MAX_FACTS = 50

# What the bot learns from what a customer says. Each pattern finds one kind of fact in a message and captures its value.
# The match ignores capital letters: "My name is Sam" and "my name is sam" are both a name.
FACT_PATTERNS = {
    "name": re.compile(r"\bmy name is ([a-z][a-z'-]*)", re.IGNORECASE),
    "delivery": re.compile(r"\bi prefer (morning|afternoon|evening) deliver(?:y|ies)\b", re.IGNORECASE),
    "shoe_size": re.compile(r"\bmy shoe size is (\d{1,2})\b", re.IGNORECASE),
}


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


class ChatState(TypedDict):
    """The state of the chat graph.

    `messages` is the conversation. It has a reducer, `add_messages`, which adds the new messages to the end of the list
    that is already there (and replaces a message that has the same id). `customer_id` says whose conversation it is,
    and it has no reducer, so a new value replaces the old one.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str


# The config that picks a conversation. A checkpointer saves the state under a thread id, so the same id later finds the
# same conversation. Return `{"configurable": {"thread_id": thread_id}}`. A blank id (empty, or only spaces) raises
# `ValueError("The thread id must not be empty.")`: LangGraph itself accepts an empty id, and then every blank-id caller
# would share one conversation.
def thread_config(thread_id: str) -> dict[str, Any]:
    """The config that selects the conversation `thread_id`."""
    if not thread_id.strip():
        raise ValueError("The thread id must not be empty.")
    return {"configurable": {"thread_id": thread_id}}


# The namespace under which one customer's facts are filed: the tuple `(FACTS_ROOT, customer_id)`. A blank customer id
# raises `ValueError("The customer id must not be empty.")`. An id with a full stop in it (an email address, for example)
# raises `ValueError("The customer id must not contain a full stop.")`, because a store refuses a namespace label with a
# full stop in it, and it does so in the middle of a run (see `chat`).
def facts_namespace(customer_id: str) -> tuple[str, str]:
    """The namespace of one customer's facts in the store."""
    if not customer_id.strip():
        raise ValueError("The customer id must not be empty.")
    if "." in customer_id:
        raise ValueError("The customer id must not contain a full stop.")
    return (FACTS_ROOT, customer_id)


# Find the facts in one message. Go through `FACT_PATTERNS` in order; for every pattern that matches, put its captured
# text in the result under the pattern's name. `extract_facts("Hi, my name is Sam and my shoe size is 42")` is
# `{"name": "Sam", "shoe_size": "42"}`. A message with no facts gives an empty dictionary.
def extract_facts(text: str) -> dict[str, str]:
    """The facts that a message states: its name, delivery time or shoe size, when it mentions them."""
    facts: dict[str, str] = {}
    for key, pattern in FACT_PATTERNS.items():
        match = pattern.search(text)
        if match:
            facts[key] = match.group(1)
    return facts


# Read everything the store holds about one customer, as `{key: text}` sorted by key. A store keeps a dictionary under
# each key, and this lesson keeps the fact's text under `"value"`: `{"value": "Sam"}`. Use `store.search(namespace,
# limit=MAX_FACTS)`, which returns the items under the namespace, and read `item.key` and `item.value["value"]`. A customer
# with no facts gives an empty dictionary.
def saved_facts(store: BaseStore, customer_id: str) -> dict[str, str]:
    """All the facts that the store holds about a customer, sorted by name."""
    items = store.search(facts_namespace(customer_id), limit=MAX_FACTS)
    return {item.key: item.value["value"] for item in sorted(items, key=lambda item: item.key)}


# Read one fact. `store.get(namespace, key)` returns the item, or `None` when there is none. Return the item's text
# (`item.value["value"]`), or `None` for a fact that is not there.
def saved_fact(store: BaseStore, customer_id: str, key: str) -> str | None:
    """One fact about a customer, or `None` if the store does not hold it."""
    item = store.get(facts_namespace(customer_id), key)
    return None if item is None else item.value["value"]


# Delete everything the store holds about one customer, and return how many facts that was. `store.search(namespace,
# limit=MAX_FACTS)` gives up to MAX_FACTS items, and `store.delete(namespace, key)` removes one. A customer can have more
# than MAX_FACTS facts, so repeat the search and the deletes until a search finds nothing. Another customer's facts stay.
def forget_customer(store: BaseStore, customer_id: str) -> int:
    """Delete all the facts about a customer. Return how many were deleted."""
    namespace = facts_namespace(customer_id)
    deleted = 0
    while items := store.search(namespace, limit=MAX_FACTS):
        for item in items:
            store.delete(item.namespace, item.key)
            deleted += 1
    return deleted


# The system prompt for one customer. With no facts it is `SYSTEM_PROMPT` as it is. With facts it is `SYSTEM_PROMPT`, a
# space, then `What you know about this customer: ` and the facts as `key: value` pairs sorted by key and joined with
# `; `, ending with a full stop. For example: `... What you know about this customer: delivery: evening; name: Sam.`
def system_prompt_for(facts: Mapping[str, str]) -> str:
    """The system prompt, with what the shop already knows about the customer."""
    if not facts:
        return SYSTEM_PROMPT
    known = "; ".join(f"{key}: {value}" for key, value in sorted(facts.items()))
    return f"{SYSTEM_PROMPT} What you know about this customer: {known}."


# A node that remembers. It runs first in every turn. Look at the last message of `state["messages"]`: if it is a
# `HumanMessage`, find its facts with `extract_facts(message.text)` and put each one in the store with
# `store.put(facts_namespace(state["customer_id"]), key, {"value": value})`; a new value for the same key replaces the old
# one. Any other kind of last message changes nothing. A node returns `None` when it changes no state. LangGraph passes the
# store to a node that has a keyword-only parameter named `store`: `def remember_node(state, *, store)`.
def remember_node(state: ChatState, *, store: BaseStore) -> None:
    """Node `remember`: save the facts that the customer's latest message states."""
    last = state["messages"][-1]
    if isinstance(last, HumanMessage):
        namespace = facts_namespace(state["customer_id"])
        for key, value in extract_facts(last.text).items():
            store.put(namespace, key, {"value": value})


# Make the node that answers. `make_reply_node(model)` returns a function `reply_node(state, *, store)`. It reads the
# customer's facts with `saved_facts(store, state["customer_id"])`, builds the messages `[SystemMessage(<the system prompt
# for those facts>), *state["messages"]]` (the system message first, then the whole conversation of this thread), calls
# `model.invoke(messages)` and returns `{"messages": [reply]}`. The `add_messages` reducer adds the reply to the thread.
def make_reply_node(model: BaseChatModel) -> Callable[..., dict[str, Any]]:
    """Make the node `reply`: ask the model, telling it what the shop knows about the customer."""

    def reply_node(state: ChatState, *, store: BaseStore) -> dict[str, Any]:
        facts = saved_facts(store, state["customer_id"])
        messages: list[BaseMessage] = [SystemMessage(system_prompt_for(facts)), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    return reply_node


# Build the chat graph with `StateGraph(ChatState)`: the nodes `remember` (remember_node) and `reply`
# (make_reply_node(model)), the edges START to `remember`, `remember` to `reply` and `reply` to END. Compile it with both
# memories: `graph.compile(checkpointer=checkpointer, store=store)`. The checkpointer saves the state of every thread after
# every step (short-term memory). The store holds facts that every thread can read (long-term memory). Either may be
# `None`, and then that memory is off.
def build_chat_graph(
    model: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    """The chat graph: remember the facts in the message, then answer with the whole conversation and the facts."""
    graph = StateGraph(ChatState)
    graph.add_node("remember", remember_node)
    graph.add_node("reply", make_reply_node(model))
    graph.add_edge(START, "remember")
    graph.add_edge("remember", "reply")
    graph.add_edge("reply", END)
    return graph.compile(checkpointer=checkpointer, store=store)


# Say one thing in one conversation and return the answer's text. Strip the text; a blank message raises
# `ValueError("The message must not be empty.")`. Call `facts_namespace(customer_id)` before the run, so that a bad customer
# id fails now: a run that fails half way keeps the checkpoints that it had saved, and the next message on that thread would
# find the half-finished turn in the conversation. Then run the graph with ONLY the new message and the customer id:
# `graph.invoke({"messages": [HumanMessage(text)], "customer_id": customer_id}, thread_config(thread_id))`. The checkpointer
# adds the earlier messages of the thread, so you never send the history yourself. Return `result["messages"][-1].text`.
def chat(graph: CompiledStateGraph, thread_id: str, customer_id: str, text: str) -> str:
    """Send one message in the conversation `thread_id` and return the assistant's answer."""
    message = text.strip()
    if not message:
        raise ValueError("The message must not be empty.")
    facts_namespace(customer_id)
    result = graph.invoke({"messages": [HumanMessage(message)], "customer_id": customer_id}, thread_config(thread_id))
    return result["messages"][-1].text


# Read a conversation back from the checkpointer, as `(role, text)` pairs: `message.type` is `"human"` or `"ai"`.
# `graph.get_state(thread_config(thread_id))` returns a snapshot of the thread's latest checkpoint, and `.values` is the
# state as a dictionary. A thread that does not exist gives a snapshot with empty values, not an error, so return `[]`.
def conversation(graph: CompiledStateGraph, thread_id: str) -> list[tuple[str, str]]:
    """The conversation of a thread so far, as `(role, text)` pairs."""
    snapshot = graph.get_state(thread_config(thread_id))
    return [(message.type, message.text) for message in snapshot.values.get("messages", [])]


# List the checkpoints of a thread, oldest first, as `(step, next, number_of_messages)`. `graph.get_state_history(config)`
# yields a snapshot for every checkpoint, newest first. For each snapshot read `snapshot.metadata["step"]` (the step
# that made it: -1 for the input of the first run, then 0, 1, 2 and on, and a later run carries on counting),
# `snapshot.next` (the tuple of nodes that run next, empty when the run is over) and the number of messages in
# `snapshot.values`. A thread that does not exist gives `[]`.
def checkpoint_log(graph: CompiledStateGraph, thread_id: str) -> list[tuple[int, tuple[str, ...], int]]:
    """The checkpoints of a thread, oldest first: `(step, nodes that run next, number of messages)`."""
    snapshots = list(graph.get_state_history(thread_config(thread_id)))
    return [
        (snapshot.metadata["step"], snapshot.next, len(snapshot.values.get("messages", [])))
        for snapshot in reversed(snapshots)
    ]


def main() -> None:
    customer = "cust-1001"
    model = make_model()
    memory, store = InMemorySaver(), InMemoryStore()
    graph = build_chat_graph(model, memory, store)
    script = [
        ("thread-a", sys.argv[1] if len(sys.argv) > 1 else "Hi, my name is Sam and I prefer evening delivery."),
        ("thread-a", "What did I just tell you about delivery?"),
        ("thread-b", "Hello again. Do you remember my name?"),
    ]
    for thread, text in script:
        print(f"[{thread}] customer: {text}")
        print(f"[{thread}] assistant: {chat(graph, thread, customer, text)}\n")
    print("Thread a, from the checkpointer:", conversation(graph, "thread-a"))
    print("Thread b, from the checkpointer:", conversation(graph, "thread-b"))
    print("Checkpoints of thread a (step, next, messages):")
    for entry in checkpoint_log(graph, "thread-a"):
        print("  ", entry)
    print("Facts in the store about", customer, ":", saved_facts(store, customer))
    print("The name in the store:", saved_fact(store, customer, "name"))


if __name__ == "__main__":
    main()
