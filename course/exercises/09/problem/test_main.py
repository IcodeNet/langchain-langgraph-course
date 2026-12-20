"""Tests for lesson 9. They use plain Python nodes, the scripted fake model and the in-memory saver and store, so they need no Ollama and no API key."""

import re
from typing import get_args, get_type_hints

import pytest
from course_support.fakes import scripted
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.memory import InMemoryStore

from main import (
    FACT_PATTERNS,
    FACTS_ROOT,
    MAX_FACTS,
    MODEL_NAME,
    SYSTEM_PROMPT,
    ChatState,
    build_chat_graph,
    chat,
    checkpoint_log,
    conversation,
    extract_facts,
    facts_namespace,
    forget_customer,
    make_model,
    make_reply_node,
    remember_node,
    saved_fact,
    saved_facts,
    system_prompt_for,
    thread_config,
)

SAM = "cust-1001"
KIM = "cust-1002"


class BoundedStore(InMemoryStore):
    """A store that stops a loop that never ends: after `max_searches` calls to `search`, the next one fails the test.

    `forget_customer` repeats a search until it finds nothing. If it deleted the wrong key, the facts would stay, and it
    would search for ever. With this store the test fails with a clear message instead of hanging.

    The limit of 20 is a round number between two figures. The longest honest run in these tests has 60 facts, and a
    solution that asks for ten at a time (the store's own default) needs 7 searches: six pages and a last one that finds
    nothing. A loop that never ends would pass 20 at once. So 20 lets every correct way of paging pass, and stops a
    broken loop after a moment.
    """

    def __init__(self, max_searches=20):
        super().__init__()
        self.max_searches = max_searches
        self.searches = 0

    def search(self, *args, **kwargs):
        self.searches += 1
        assert self.searches <= self.max_searches, f"search was called more than {self.max_searches} times: does the loop end?"
        return super().search(*args, **kwargs)


def put_fact(store, customer_id, key, value):
    """Put a fact in the store the way the lesson's code does, without using the lesson's code."""
    store.put((FACTS_ROOT, customer_id), key, {"value": value})


def make_graph(*replies, memory=True, long_term=True):
    """A chat graph with a scripted model, and the model, saver and store that it uses."""
    model = scripted(*replies)
    saver = InMemorySaver() if memory else None
    store = BoundedStore() if long_term else None
    return build_chat_graph(model, saver, store), model, saver, store


def texts(messages):
    return [message.text for message in messages]


# --- The settings and the state -------------------------------------------------------------------------------


def test_make_model_is_an_ollama_chat_model_at_temperature_zero():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME == "llama3.2"
    assert model.temperature == 0


def test_the_store_settings():
    assert FACTS_ROOT == "customers"
    assert MAX_FACTS == 50
    assert MAX_FACTS > 10  # the store's own default is 10


def test_the_fact_patterns_name_three_kinds_of_fact_in_order():
    assert list(FACT_PATTERNS) == ["name", "delivery", "shoe_size"]


def test_the_messages_key_has_the_add_messages_reducer_and_the_customer_id_has_none():
    hints = get_type_hints(ChatState, include_extras=True)
    assert get_args(hints["messages"])[1] is add_messages
    assert not hasattr(hints["customer_id"], "__metadata__")


# --- thread_config --------------------------------------------------------------------------------------------


def test_thread_config_puts_the_id_under_configurable():
    assert thread_config("thread-a") == {"configurable": {"thread_id": "thread-a"}}


def test_thread_config_rejects_a_blank_id():
    for blank in ["", "   ", "\t\n"]:
        with pytest.raises(ValueError, match="The thread id must not be empty."):
            thread_config(blank)


# --- facts_namespace ------------------------------------------------------------------------------------------


def test_facts_namespace_is_a_tuple_of_the_root_and_the_customer():
    assert facts_namespace(SAM) == ("customers", "cust-1001")
    assert isinstance(facts_namespace(SAM), tuple)


def test_facts_namespace_rejects_a_blank_customer_id():
    for blank in ["", "  "]:
        with pytest.raises(ValueError, match="The customer id must not be empty."):
            facts_namespace(blank)


def test_facts_namespace_rejects_an_id_with_a_full_stop():
    with pytest.raises(ValueError, match="The customer id must not contain a full stop."):
        facts_namespace("sam@example.test")


def test_the_store_itself_refuses_a_full_stop_in_a_namespace_label():
    # This is why facts_namespace checks first: the store raises it in the middle of a run, in the node that saves a fact.
    with pytest.raises(Exception, match="Namespace labels cannot contain periods"):
        InMemoryStore().put(("customers", "sam@example.test"), "name", {"value": "Sam"})


# --- extract_facts --------------------------------------------------------------------------------------------


ONE_FACT = [
    ("Hi, my name is Sam.", {"name": "Sam"}),
    ("MY NAME IS kim", {"name": "kim"}),
    ("Hello! My name is Anne-Marie and I need help", {"name": "Anne-Marie"}),
    ("My name is O'Neil", {"name": "O'Neil"}),
    ("I prefer evening delivery", {"delivery": "evening"}),
    ("I prefer Morning deliveries please", {"delivery": "Morning"}),
    ("i prefer afternoon delivery", {"delivery": "afternoon"}),
    ("My shoe size is 42.", {"shoe_size": "42"}),
    ("my shoe size is 7", {"shoe_size": "7"}),
]


def test_extract_facts_finds_one_fact_in_a_message():
    for text, expected in ONE_FACT:
        assert extract_facts(text) == expected, text


def test_extract_facts_finds_several_facts_in_one_message_in_pattern_order():
    facts = extract_facts("My shoe size is 42, I prefer evening delivery and my name is Sam")
    assert facts == {"name": "Sam", "delivery": "evening", "shoe_size": "42"}
    assert list(facts) == ["name", "delivery", "shoe_size"]


NO_FACT = [
    "",
    "Where is my parcel?",
    "I prefer night delivery",
    "My shoe size is large",
    "My shoe size is 123",
    "Their name is Sam",
    "mymy name is Sam",
    "My name is 42",
]


def test_extract_facts_ignores_messages_without_a_fact():
    for text in NO_FACT:
        assert extract_facts(text) == {}, text


# --- saved_facts and saved_fact -------------------------------------------------------------------------------


def test_saved_facts_reads_the_facts_of_one_customer_sorted_by_key():
    store = InMemoryStore()
    put_fact(store, SAM, "name", "Sam")
    put_fact(store, SAM, "delivery", "evening")
    facts = saved_facts(store, SAM)
    assert facts == {"delivery": "evening", "name": "Sam"}
    assert list(facts) == ["delivery", "name"]


def test_saved_facts_never_shows_another_customers_facts():
    store = InMemoryStore()
    put_fact(store, SAM, "name", "Sam")
    put_fact(store, KIM, "name", "Kim")
    put_fact(store, "cust-10010", "name", "Other")
    assert saved_facts(store, SAM) == {"name": "Sam"}
    assert saved_facts(store, "cust-100") == {}


def test_saved_facts_returns_more_facts_than_the_stores_default_of_ten():
    store = InMemoryStore()
    for number in range(MAX_FACTS):
        put_fact(store, SAM, f"fact-{number:02d}", str(number))
    assert len(saved_facts(store, SAM)) == MAX_FACTS


def test_saved_facts_of_an_unknown_customer_is_empty_and_a_blank_id_is_refused():
    assert saved_facts(InMemoryStore(), "nobody") == {}
    with pytest.raises(ValueError, match="The customer id must not be empty."):
        saved_facts(InMemoryStore(), "")


def test_saved_fact_reads_one_fact_or_none():
    store = InMemoryStore()
    put_fact(store, SAM, "name", "Sam")
    assert saved_fact(store, SAM, "name") == "Sam"
    assert saved_fact(store, SAM, "delivery") is None
    assert saved_fact(store, KIM, "name") is None


# --- forget_customer ------------------------------------------------------------------------------------------


def test_forget_customer_deletes_the_facts_and_counts_them():
    store = BoundedStore()
    put_fact(store, SAM, "name", "Sam")
    put_fact(store, SAM, "delivery", "evening")
    assert forget_customer(store, SAM) == 2
    assert saved_facts(store, SAM) == {}
    assert saved_fact(store, SAM, "name") is None


def test_forget_customer_leaves_other_customers_alone():
    store = BoundedStore()
    put_fact(store, SAM, "name", "Sam")
    put_fact(store, KIM, "name", "Kim")
    forget_customer(store, SAM)
    assert saved_facts(store, KIM) == {"name": "Kim"}
    assert forget_customer(BoundedStore(), SAM) == 0


def test_forget_customer_deletes_more_facts_than_one_search_returns():
    store = BoundedStore()
    for number in range(MAX_FACTS + 10):
        put_fact(store, SAM, f"fact-{number:03d}", str(number))
    assert forget_customer(store, SAM) == MAX_FACTS + 10
    assert store.search((FACTS_ROOT, SAM), limit=100) == []
    # Asking for 50 takes 3 searches (50 facts, then 10, then none left) and asking for 10 takes 7. Both are fine. The search
    # on the line above is counted too. A page size of 8 takes 9 searches and 10 with that one, which is allowed; a page size of 7
    # takes 11 and fails. One search for each fact would take 62. So a limit of 10 allows any page size of 8 or more and still
    # catches a search inside a loop over the facts.
    assert store.searches <= 10


# --- system_prompt_for ----------------------------------------------------------------------------------------


def test_the_prompt_without_facts_is_the_plain_system_prompt():
    assert system_prompt_for({}) == SYSTEM_PROMPT
    assert system_prompt_for({"name": "Sam"}).endswith("What you know about this customer: name: Sam.")


def test_the_prompt_lists_the_facts_sorted_by_key():
    prompt = system_prompt_for({"name": "Sam", "delivery": "evening"})
    assert prompt == f"{SYSTEM_PROMPT} What you know about this customer: delivery: evening; name: Sam."


# --- remember_node --------------------------------------------------------------------------------------------


def test_remember_node_stores_the_facts_of_the_latest_message():
    store = InMemoryStore()
    state = {"messages": [HumanMessage("My name is Sam and I prefer evening delivery")], "customer_id": SAM}
    assert remember_node(state, store=store) is None
    assert saved_facts(store, SAM) == {"delivery": "evening", "name": "Sam"}


def test_remember_node_files_each_fact_under_the_customers_namespace():
    store = InMemoryStore()
    remember_node({"messages": [HumanMessage("My name is Sam")], "customer_id": SAM}, store=store)
    item = store.get(("customers", SAM), "name")
    assert item is not None
    assert item.value == {"value": "Sam"}


def test_remember_node_replaces_an_older_value_of_the_same_fact():
    store = InMemoryStore()
    remember_node({"messages": [HumanMessage("I prefer morning delivery")], "customer_id": SAM}, store=store)
    remember_node({"messages": [HumanMessage("I prefer evening delivery")], "customer_id": SAM}, store=store)
    assert saved_facts(store, SAM) == {"delivery": "evening"}
    remember_node({"messages": [HumanMessage("My name is Sam")], "customer_id": SAM}, store=store)
    remember_node({"messages": [HumanMessage("Where is my parcel?")], "customer_id": SAM}, store=store)
    assert saved_facts(store, SAM) == {"delivery": "evening", "name": "Sam"}


def test_remember_node_reads_only_the_last_message():
    store = InMemoryStore()
    messages = [HumanMessage("My name is Sam"), AIMessage("Hello!"), HumanMessage("Where is my parcel?")]
    remember_node({"messages": messages, "customer_id": SAM}, store=store)
    remember_node({"messages": [AIMessage("My name is Robot")], "customer_id": SAM}, store=store)
    assert saved_facts(store, SAM) == {}


def test_remember_node_files_facts_under_the_state_customer():
    store = InMemoryStore()
    remember_node({"messages": [HumanMessage("My name is Kim")], "customer_id": KIM}, store=store)
    assert saved_facts(store, KIM) == {"name": "Kim"}
    assert saved_facts(store, SAM) == {}


# --- make_reply_node ------------------------------------------------------------------------------------------


def test_the_reply_node_asks_the_model_with_the_system_prompt_and_the_conversation():
    model = scripted("Hello!")
    store = InMemoryStore()
    state = {"messages": [HumanMessage("Hi"), AIMessage("Hello"), HumanMessage("Where is my parcel?")], "customer_id": SAM}
    update = make_reply_node(model)(state, store=store)
    assert list(update) == ["messages"]
    assert [m.text for m in update["messages"]] == ["Hello!"]
    sent = model.calls[0]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert sent[0].text == SYSTEM_PROMPT
    assert texts(sent[1:]) == ["Hi", "Hello", "Where is my parcel?"]


def test_the_reply_node_puts_the_stored_facts_of_its_own_customer_in_the_system_prompt():
    model = scripted("Hello Sam!", "Hello!")
    store = InMemoryStore()
    put_fact(store, SAM, "name", "Sam")
    make_reply_node(model)({"messages": [HumanMessage("Hi")], "customer_id": SAM}, store=store)
    assert model.calls[0][0].text == system_prompt_for({"name": "Sam"})
    make_reply_node(model)({"messages": [HumanMessage("Hi")], "customer_id": KIM}, store=store)
    assert model.calls[1][0].text == SYSTEM_PROMPT  # Kim has no facts, and Sam's are not shown


def test_the_reply_is_returned_as_the_model_made_it():
    reply = AIMessage("Done.")
    update = make_reply_node(scripted(reply))({"messages": [HumanMessage("Hi")], "customer_id": SAM}, store=InMemoryStore())
    assert update["messages"] == [reply]


# --- build_chat_graph -----------------------------------------------------------------------------------------


def test_build_chat_graph_returns_a_compiled_graph_with_two_nodes():
    graph = build_chat_graph(scripted())
    assert isinstance(graph, CompiledStateGraph)
    assert [name for name in graph.get_graph().nodes if name not in (START, END)] == ["remember", "reply"]


def test_the_chat_graph_has_a_straight_line_of_edges():
    graph = build_chat_graph(scripted())
    edges = {(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges}
    assert edges == {(START, "remember", False), ("remember", "reply", False), ("reply", END, False)}


def test_the_graph_keeps_the_checkpointer_and_store_that_it_was_given():
    saver, store = InMemorySaver(), InMemoryStore()
    graph = build_chat_graph(scripted(), saver, store)
    assert graph.checkpointer is saver
    assert graph.store is store
    assert build_chat_graph(scripted()).checkpointer is None
    assert build_chat_graph(scripted()).store is None
    assert build_chat_graph(scripted(), checkpointer=saver).store is None
    assert build_chat_graph(scripted(), store=store).checkpointer is None


# --- chat: short-term memory with a checkpointer --------------------------------------------------------------


def test_chat_returns_the_text_of_the_answer():
    graph, *_ = make_graph("Hello!")
    assert chat(graph, "thread-a", SAM, "  Hi  \n") == "Hello!"
    assert graph.get_state(thread_config("thread-a")).values["messages"][0].text == "Hi"


def test_chat_rejects_a_blank_message_before_calling_the_model():
    graph, model, *_ = make_graph("Hello!")
    for blank in ["", "   ", "\n"]:
        with pytest.raises(ValueError, match="The message must not be empty."):
            chat(graph, "thread-a", SAM, blank)
    assert model.calls == []


def test_chat_rejects_a_bad_customer_id_before_anything_is_saved():
    graph, model, *_ = make_graph("one")
    for bad in ["", "sam@example.test"]:
        with pytest.raises(ValueError, match="customer id"):
            chat(graph, "thread-a", bad, "Hi")
    assert conversation(graph, "thread-a") == []
    assert model.calls == []


def test_a_turn_that_fails_half_way_leaves_its_message_in_the_thread():
    graph, model, *_ = make_graph()  # no replies: the model fails in the `reply` node
    with pytest.raises(AssertionError):
        chat(graph, "thread-a", SAM, "Hi")
    assert conversation(graph, "thread-a") == [("human", "Hi")]
    assert graph.get_state(thread_config("thread-a")).next == ("reply",)
    # The next message is added after the unanswered one, and the model sees both.
    model.replies.append("Sorry about that.")
    assert chat(graph, "thread-a", SAM, "Hello?") == "Sorry about that."
    assert conversation(graph, "thread-a") == [("human", "Hi"), ("human", "Hello?"), ("ai", "Sorry about that.")]


def test_chat_rejects_a_blank_thread_id():
    graph, *_ = make_graph("Hello!")
    with pytest.raises(ValueError, match="The thread id must not be empty."):
        chat(graph, " ", SAM, "Hi")


def test_a_second_message_on_the_same_thread_sees_the_first_exchange():
    graph, model, *_ = make_graph("Hello Sam!", "Evening it is.")
    chat(graph, "thread-a", SAM, "My name is Sam and I prefer evening delivery")
    chat(graph, "thread-a", SAM, "What do I prefer?")
    second = model.calls[1]
    assert [type(m) for m in second] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert texts(second[1:]) == ["My name is Sam and I prefer evening delivery", "Hello Sam!", "What do I prefer?"]


def test_the_conversation_grows_by_two_messages_on_every_turn():
    graph, model, *_ = make_graph("one", "two", "three")
    for number, text in enumerate(["a", "b", "c"], start=1):
        chat(graph, "thread-a", SAM, text)
        assert len(model.calls[-1]) == 1 + (2 * number - 1)  # the system message and every message so far
        assert len(conversation(graph, "thread-a")) == 2 * number


def test_another_thread_starts_with_an_empty_conversation():
    graph, model, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "My name is Sam")
    chat(graph, "thread-b", SAM, "Hello")
    assert texts(model.calls[1][1:]) == ["Hello"]
    assert conversation(graph, "thread-b") == [("human", "Hello"), ("ai", "two")]
    assert conversation(graph, "thread-a") == [("human", "My name is Sam"), ("ai", "one")]


def test_the_customer_id_is_saved_with_the_thread_and_need_not_be_sent_again():
    graph, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "Hi")
    assert graph.get_state(thread_config("thread-a")).values["customer_id"] == SAM
    # A later turn that sends only a message still has the customer id from the saved state.
    graph.invoke({"messages": [HumanMessage("Hi again")]}, thread_config("thread-a"))
    assert [m.text for m in graph.get_state(thread_config("thread-a")).values["messages"]][-1] == "two"


def test_a_graph_that_shares_the_checkpointer_resumes_the_same_thread():
    saver, store = InMemorySaver(), InMemoryStore()
    first = build_chat_graph(scripted("one"), saver, store)
    chat(first, "thread-a", SAM, "Hello")
    model = scripted("two")
    second = build_chat_graph(model, saver, store)
    chat(second, "thread-a", SAM, "Still there?")
    assert texts(model.calls[0][1:]) == ["Hello", "one", "Still there?"]


def test_a_new_checkpointer_knows_no_threads():
    model = scripted("one", "two")
    store = InMemoryStore()
    chat(build_chat_graph(model, InMemorySaver(), store), "thread-a", SAM, "Hello")
    chat(build_chat_graph(model, InMemorySaver(), store), "thread-a", SAM, "Still there?")
    assert texts(model.calls[1][1:]) == ["Still there?"]


def test_a_graph_without_a_checkpointer_forgets_each_turn_whatever_the_thread_id():
    graph, model, *_ = make_graph("one", "two", memory=False)
    chat(graph, "thread-a", SAM, "Hello")
    chat(graph, "thread-a", SAM, "Still there?")
    assert len(model.calls[0]) == 2
    assert len(model.calls[1]) == 2


def test_reading_a_thread_needs_a_checkpointer():
    graph, *_ = make_graph(memory=False)
    with pytest.raises(ValueError, match="No checkpointer set"):
        conversation(graph, "thread-a")


def test_a_graph_with_a_checkpointer_refuses_a_run_without_a_thread_id():
    graph, *_ = make_graph("one")
    with pytest.raises(ValueError, match="thread_id"):
        graph.invoke({"messages": [HumanMessage("Hi")], "customer_id": SAM})


def test_sending_the_history_again_adds_the_messages_a_second_time():
    graph, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "Hello")
    # The new messages are new objects with new ids, so the reducer adds them. The checkpointer already holds the history.
    graph.invoke({"messages": [HumanMessage("Hello"), AIMessage("one"), HumanMessage("More")]}, thread_config("thread-a"))
    assert [text for _, text in conversation(graph, "thread-a")] == ["Hello", "one", "Hello", "one", "More", "two"]


def test_a_first_message_without_a_customer_id_fails_in_the_node():
    graph, *_ = make_graph("one")
    with pytest.raises(KeyError, match="customer_id"):
        graph.invoke({"messages": [HumanMessage("Hi")]}, thread_config("thread-a"))


# --- conversation ---------------------------------------------------------------------------------------------


def test_conversation_lists_roles_and_texts():
    graph, *_ = make_graph("Hello Sam!")
    chat(graph, "thread-a", SAM, "Hi")
    assert conversation(graph, "thread-a") == [("human", "Hi"), ("ai", "Hello Sam!")]
    assert conversation(graph, "no-such-thread") == []


# --- checkpoint_log -------------------------------------------------------------------------------------------


def test_one_turn_makes_four_checkpoints_one_per_step_with_the_input_first():
    graph, *_ = make_graph("Hello!")
    chat(graph, "thread-a", SAM, "Hi")
    assert checkpoint_log(graph, "thread-a") == [
        (-1, (START,), 0),
        (0, ("remember",), 1),
        (1, ("reply",), 1),
        (2, (), 2),
    ]


def test_a_second_turn_carries_on_counting_from_the_first():
    graph, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "a")
    chat(graph, "thread-a", SAM, "b")
    assert checkpoint_log(graph, "thread-a") == [
        (-1, (START,), 0),
        (0, ("remember",), 1),
        (1, ("reply",), 1),
        (2, (), 2),
        (3, (START,), 2),
        (4, ("remember",), 3),
        (5, ("reply",), 3),
        (6, (), 4),
    ]


def test_the_last_checkpoint_is_the_state_that_get_state_returns():
    graph, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "a")
    chat(graph, "thread-a", SAM, "b")
    last = checkpoint_log(graph, "thread-a")[-1]
    assert last == (6, (), len(conversation(graph, "thread-a")))
    assert graph.get_state(thread_config("thread-a")).next == ()


def test_each_thread_has_its_own_checkpoints():
    graph, *_ = make_graph("one", "two", "three")
    chat(graph, "thread-a", SAM, "a")
    chat(graph, "thread-a", SAM, "b")
    chat(graph, "thread-b", SAM, "c")
    assert len(checkpoint_log(graph, "thread-a")) == 8
    assert checkpoint_log(graph, "no-such-thread") == []
    assert checkpoint_log(graph, "thread-b") == [(-1, (START,), 0), (0, ("remember",), 1), (1, ("reply",), 1), (2, (), 2)]


def test_the_history_is_newest_first_and_the_log_reverses_it():
    graph, *_ = make_graph("one")
    chat(graph, "thread-a", SAM, "a")
    newest_first = [s.metadata["step"] for s in graph.get_state_history(thread_config("thread-a"))]
    assert newest_first == [2, 1, 0, -1]
    assert [step for step, _, _ in checkpoint_log(graph, "thread-a")] == [-1, 0, 1, 2]


def test_an_earlier_checkpoint_holds_the_state_as_it_was():
    graph, *_ = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "a")
    chat(graph, "thread-a", SAM, "b")
    snapshots = {s.metadata["step"]: s for s in graph.get_state_history(thread_config("thread-a"))}
    assert texts(snapshots[2].values["messages"]) == ["a", "one"]
    assert texts(snapshots[6].values["messages"]) == ["a", "one", "b", "two"]


# --- chat: long-term memory with a store ----------------------------------------------------------------------


def test_chat_saves_the_facts_in_the_store():
    graph, _, _, store = make_graph("Hello Sam!")
    chat(graph, "thread-a", SAM, "My name is Sam and my shoe size is 42")
    assert saved_facts(store, SAM) == {"name": "Sam", "shoe_size": "42"}
    assert saved_fact(store, SAM, "name") == "Sam"


def test_the_model_is_told_the_facts_in_the_same_turn_that_states_them():
    graph, model, *_ = make_graph("Hello Sam!")
    chat(graph, "thread-a", SAM, "My name is Sam")
    assert model.calls[0][0].text == system_prompt_for({"name": "Sam"})


def test_a_fact_told_on_one_thread_is_known_on_another_thread():
    graph, model, *_ = make_graph("Hello Sam!", "Hello again, Sam!")
    chat(graph, "thread-a", SAM, "My name is Sam")
    chat(graph, "thread-b", SAM, "Do you know me?")
    assert model.calls[1][0].text == system_prompt_for({"name": "Sam"})
    assert texts(model.calls[1][1:]) == ["Do you know me?"]


def test_a_fact_is_not_known_to_another_customer():
    graph, model, *_ = make_graph("Hello Sam!", "Hello!")
    chat(graph, "thread-a", SAM, "My name is Sam")
    chat(graph, "thread-b", KIM, "Do you know me?")
    assert model.calls[1][0].text == SYSTEM_PROMPT


def test_the_facts_come_from_the_store_and_not_from_the_conversation():
    graph, model, saver, store = make_graph("one", "two")
    chat(graph, "thread-a", SAM, "My name is Sam")
    forget_customer(store, SAM)
    chat(graph, "thread-a", SAM, "What is my name?")
    assert model.calls[1][0].text == SYSTEM_PROMPT
    # The earlier message is still in the thread: only the long-term memory was cleared.
    assert texts(model.calls[1][1:3]) == ["My name is Sam", "one"]


def test_a_graph_with_a_checkpointer_but_no_store_fails_in_the_node():
    graph, *_ = make_graph("one", long_term=False)
    with pytest.raises(AttributeError, match="NoneType"):
        chat(graph, "thread-a", SAM, "Hi")


def test_long_term_memory_works_without_a_checkpointer():
    graph, model, _, store = make_graph("one", "two", memory=False)
    chat(graph, "thread-a", SAM, "My name is Sam")
    chat(graph, "thread-a", SAM, "Hi")
    assert saved_facts(store, SAM) == {"name": "Sam"}
    assert model.calls[1][0].text == system_prompt_for({"name": "Sam"})
    assert len(model.calls[1]) == 2


def test_a_new_value_of_a_fact_replaces_the_old_one_across_threads():
    graph, model, _, store = make_graph("one", "two", "three")
    chat(graph, "thread-a", SAM, "I prefer morning delivery")
    chat(graph, "thread-b", SAM, "I prefer evening delivery")
    chat(graph, "thread-c", SAM, "Hi")
    assert saved_facts(store, SAM) == {"delivery": "evening"}
    assert model.calls[2][0].text == system_prompt_for({"delivery": "evening"})


def test_the_stream_of_a_turn_shows_the_two_nodes_in_order():
    graph, *_ = make_graph("Hello!")
    steps = [
        name
        for chunk in graph.stream(
            {"messages": [HumanMessage("Hi")], "customer_id": SAM}, thread_config("thread-a"), stream_mode="updates"
        )
        for name in chunk
    ]
    assert steps == ["remember", "reply"]


def test_the_fact_patterns_are_compiled_regular_expressions():
    assert all(isinstance(pattern, re.Pattern) for pattern in FACT_PATTERNS.values())
