"""Tests for lesson 11. They use plain Python nodes, the scripted fake model and the in-memory saver, so they need no Ollama and no API key."""

import operator
from typing import Annotated, Literal, TypedDict

import pytest
from course_support.fakes import scripted
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError, ParentCommand
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from main import (
    ESCALATION_ANSWER,
    MAX_HOPS,
    MODEL_NAME,
    ORDERS,
    RECURSION_LIMIT,
    RETURN_WINDOW_DAYS,
    SPECIALISTS,
    SUPERVISOR_PROMPT,
    SupportResult,
    SupportState,
    ask_support,
    build_orders_graph,
    build_returns_graph,
    build_support_graph,
    check_delivered_node,
    check_window_node,
    choices_left,
    days,
    describe_order_node,
    edges_of,
    escalate_node,
    find_order_node,
    finish_node,
    lookup_order,
    make_model,
    make_returns_node,
    make_supervisor_node,
    parse_choice,
    reports_of,
    start_input,
    stream_support,
    thread_config,
)

MUG = "ord-1001"  # delivered 12 days ago
KETTLE = "ord-1002"  # still on its way
LAMP = "ord-1003"  # delivered 45 days ago
MUG_ORDER = "Order ord-1001 (mug) was delivered 12 days ago."
MUG_RETURN = "The mug can be returned: it was delivered 12 days ago, inside the 30-day window."
KETTLE_ORDER = "Order ord-1002 (kettle) has shipped and is on its way."
KETTLE_RETURN = "The kettle has not been delivered yet, so it cannot be returned."


def make_graph(*replies, checkpointer=True):
    """The support graph with a scripted supervisor, and the model and saver that it uses."""
    model = scripted(*replies)
    saver = InMemorySaver() if checkpointer else None
    return build_support_graph(model, saver), model, saver


# --- The settings and the helpers that are written for you ------------------------------------------------------


def test_make_model_is_an_ollama_chat_model_at_temperature_zero():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME == "llama3.2"
    assert model.temperature == 0


def test_the_settings():
    assert ORDERS == {
        "ord-1001": {"item": "mug", "delivered_days_ago": 12},
        "ord-1002": {"item": "kettle", "delivered_days_ago": None},
        "ord-1003": {"item": "lamp", "delivered_days_ago": 45},
    }
    assert (RETURN_WINDOW_DAYS, MAX_HOPS, RECURSION_LIMIT) == (30, 3, 25)
    assert SPECIALISTS == ("orders", "returns")
    assert "orders, returns or finish" in SUPERVISOR_PROMPT
    # Each specialist has a line of its own that says what it can tell, so a small model can tell them apart.
    assert "- orders: says where the order is and when it was delivered." in SUPERVISOR_PROMPT
    assert "- returns: says whether the item can be sent back." in SUPERVISOR_PROMPT


def test_thread_config_names_the_thread_and_refuses_a_blank_id():
    assert thread_config("t1") == {"configurable": {"thread_id": "t1"}}
    with pytest.raises(ValueError, match="must not be empty"):
        thread_config("  ")


def test_lookup_order_finds_an_order_or_refuses():
    assert lookup_order(LAMP) == {"item": "lamp", "delivered_days_ago": 45}
    with pytest.raises(ValueError, match="Unknown order: ord-9999"):
        lookup_order("ord-9999")


@pytest.mark.parametrize(("count", "text"), [(1, "1 day"), (0, "0 days"), (2, "2 days"), (12, "12 days")])
def test_days_writes_a_number_of_days_for_people(count, text):
    assert days(count) == text


def test_reports_of_keeps_the_reports_that_exist():
    assert reports_of({"order_report": "A", "return_report": "B"}) == {"orders": "A", "returns": "B"}
    assert reports_of({"order_report": "", "return_report": "B"}) == {"returns": "B"}
    assert reports_of({"order_report": "A"}) == {"orders": "A"}
    assert reports_of({}) == {}
    assert list(reports_of({"return_report": "B", "order_report": "A"})) == ["orders", "returns"]


def test_start_input_sets_every_key_that_a_run_changes():
    assert start_input("  Can I return it?  ", MUG) == {
        "question": "Can I return it?",
        "order_id": MUG,
        "order_report": "",
        "return_report": "",
        "hops": 0,
        "status": "",
        "answer": "",
    }
    with pytest.raises(ValueError, match="The question must not be empty"):
        start_input("   ", MUG)
    with pytest.raises(ValueError, match="Unknown order: ord-9999"):
        start_input("Hello", "ord-9999")


def test_choices_left_offers_the_specialists_that_have_not_reported_and_finish_once_there_is_a_report():
    assert choices_left({}) == ["orders", "returns"]
    assert choices_left({"order_report": "", "return_report": ""}) == ["orders", "returns"]
    assert choices_left({"order_report": "A"}) == ["returns", "finish"]
    assert choices_left({"return_report": "B"}) == ["orders", "finish"]
    assert choices_left({"order_report": "A", "return_report": "B"}) == ["finish"]


def test_edges_of_lists_edges_with_their_kind():
    assert edges_of(build_orders_graph()) == {
        (START, "find_order", False),
        ("find_order", "describe_order", False),
        ("describe_order", END, False),
    }


# --- The orders specialist: a subgraph that shares keys with its parent -----------------------------------------


def test_find_order_node_puts_the_order_in_the_subgraph_state():
    assert find_order_node({"order_id": MUG}) == {"order": {"item": "mug", "delivered_days_ago": 12}}
    with pytest.raises(ValueError, match="Unknown order: nope"):
        find_order_node({"order_id": "nope"})


def test_describe_order_node_writes_the_report():
    expected = {MUG: MUG_ORDER, KETTLE: KETTLE_ORDER, LAMP: "Order ord-1003 (lamp) was delivered 45 days ago."}
    for order_id, text in expected.items():
        assert describe_order_node({"order_id": order_id, "order": ORDERS[order_id]}) == {"order_report": text}


def test_describe_order_node_says_one_day_in_the_singular():
    state = {"order_id": "x", "order": {"item": "pan", "delivered_days_ago": 1}}
    assert describe_order_node(state) == {"order_report": "Order x (pan) was delivered 1 day ago."}


def test_the_orders_graph_has_two_nodes_in_a_line():
    graph = build_orders_graph()
    assert isinstance(graph, CompiledStateGraph)
    assert sorted(name for name in graph.get_graph().nodes if name not in (START, END)) == ["describe_order", "find_order"]


def test_the_orders_graph_run_alone_keeps_its_private_key_in_its_own_output():
    output = build_orders_graph().invoke({"order_id": MUG})
    assert output == {"order_id": MUG, "order": ORDERS[MUG], "order_report": MUG_ORDER}


def test_a_subgraph_as_a_node_gets_only_the_keys_it_shares_and_returns_only_those():
    seen = []

    class Sub(TypedDict):
        order_id: str
        order_report: str
        secret: str

    def spy(state):
        seen.append(dict(state))
        return {"order_report": "report", "secret": "private"}

    sub = StateGraph(Sub)
    sub.add_node("spy", spy)
    sub.add_edge(START, "spy")
    sub.add_edge("spy", END)
    parent = StateGraph(SupportState)
    parent.add_node("orders", sub.compile())
    parent.add_edge(START, "orders")
    parent.add_edge("orders", END)
    output = parent.compile().invoke({"question": "q", "order_id": MUG})
    assert seen == [{"order_id": MUG}]  # `question` is not in Sub, so it does not go in
    assert output == {"question": "q", "order_id": MUG, "order_report": "report"}  # `secret` is not in the parent, so it stays out


# --- The returns specialist: its own schema, Command.PARENT and a wrapper ---------------------------------------


def test_command_parent_is_the_name_of_the_closest_parent_graph():
    assert Command.PARENT == "__parent__"


def test_check_delivered_node_hands_an_undelivered_item_up_to_the_parent_supervisor():
    command = check_delivered_node({"item": "kettle", "delivered_days_ago": None})
    assert command == Command(graph=Command.PARENT, goto="supervisor", update={"return_report": KETTLE_RETURN})


def test_check_delivered_node_lets_a_delivered_item_carry_on_in_the_subgraph():
    command = check_delivered_node({"item": "mug", "delivered_days_ago": 0})
    assert command == Command(goto="check_window")
    assert command.graph is None


def test_check_window_node_gives_a_verdict_and_day_thirty_is_inside():
    expected = {
        1: "The mug can be returned: it was delivered 1 day ago, inside the 30-day window.",
        12: MUG_RETURN,
        30: "The mug can be returned: it was delivered 30 days ago, inside the 30-day window.",
        31: "The mug cannot be returned: it was delivered 31 days ago, outside the 30-day window.",
        45: "The mug cannot be returned: it was delivered 45 days ago, outside the 30-day window.",
    }
    for age, text in expected.items():
        assert check_window_node({"item": "mug", "delivered_days_ago": age}) == {"verdict": text}


def test_the_returns_graph_has_its_edges_and_the_one_that_the_command_names():
    graph = build_returns_graph()
    assert edges_of(graph) == {
        (START, "check_delivered", False),
        ("check_delivered", "check_window", True),  # drawn from the return annotation of the node
        ("check_window", END, False),
    }


def test_the_returns_graph_run_alone_gives_a_verdict_for_a_delivered_item():
    output = build_returns_graph().invoke({"item": "lamp", "delivered_days_ago": 45})
    assert output["verdict"] == "The lamp cannot be returned: it was delivered 45 days ago, outside the 30-day window."


def test_a_subgraph_that_sends_a_command_to_its_parent_cannot_run_alone():
    with pytest.raises(ParentCommand):
        build_returns_graph().invoke({"item": "kettle", "delivered_days_ago": None})


def test_the_wrapper_translates_the_parent_state_into_the_subgraph_state_and_back():
    node = make_returns_node(build_returns_graph())
    assert node({"order_id": MUG, "question": "q"}) == {"return_report": MUG_RETURN}
    assert node({"order_id": LAMP, "question": "q"}) == {
        "return_report": "The lamp cannot be returned: it was delivered 45 days ago, outside the 30-day window."
    }
    with pytest.raises(ValueError, match="Unknown order"):
        node({"order_id": "nope", "question": "q"})


def test_the_wrapper_passes_exactly_the_subgraph_keys_in():
    seen = []

    class Spy:
        def invoke(self, value):
            seen.append(value)
            return {"verdict": "v"}

    assert make_returns_node(Spy())({"order_id": MUG, "question": "q"}) == {"return_report": "v"}  # type: ignore[arg-type]
    assert seen == [{"item": "mug", "delivered_days_ago": 12}]


def test_a_command_to_the_parent_travels_through_the_wrapper_and_skips_the_rest_of_the_subgraph():
    ran = []

    def supervisor(state):
        ran.append("supervisor")
        return {"status": "back"}

    graph = StateGraph(SupportState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("returns", make_returns_node(build_returns_graph()))
    graph.add_edge(START, "returns")
    graph.add_edge("returns", END)  # the Command, not this edge, decides where the run goes
    output = graph.compile().invoke({"question": "q", "order_id": KETTLE})
    assert output["return_report"] == KETTLE_RETURN
    assert output["status"] == "back"  # the parent's supervisor node ran
    assert ran == ["supervisor"]
    assert "verdict" not in output


def test_an_agent_from_lesson_5_is_a_graph_too_so_it_can_be_a_specialist_behind_a_wrapper():
    agent = create_agent(scripted("Your parcel is on its way."), tools=[])
    assert isinstance(agent, CompiledStateGraph)

    def agent_node(state):  # the agent's state is `messages`, so a wrapper translates, as for the returns specialist
        result = agent.invoke({"messages": [HumanMessage(state["question"])]})
        return {"order_report": result["messages"][-1].text}

    graph = StateGraph(SupportState)
    graph.add_node("orders", agent_node)
    graph.add_edge(START, "orders")
    graph.add_edge("orders", END)
    assert graph.compile().invoke({"question": "Where is it?", "order_id": MUG})["order_report"] == "Your parcel is on its way."


# --- The supervisor ---------------------------------------------------------------------------------------------


def test_parse_choice_reads_the_first_word_and_sends_anything_else_to_a_person():
    expected = [
        ("orders", "orders"),
        ("Returns", "returns"),
        ("  FINISH  ", "finish"),
        ("orders.", "orders"),
        ("**returns**", "returns"),
        ('"finish"!', "finish"),
        ("`orders`", "orders"),
        ("returns, then orders", "returns"),
        ("orders\nbecause the customer asks where it is", "orders"),
        ("", "escalate"),
        ("   ", "escalate"),
        ("billing", "escalate"),
        ("I think orders", "escalate"),
        ("ordersx", "escalate"),
    ]
    for text, choice in expected:
        assert parse_choice(text) == choice, text


def state_with(**changes):
    state = {
        "question": "Where is it?",
        "order_id": MUG,
        "hops": 0,
        "order_report": "",
        "return_report": "",
    }
    return {**state, **changes}


def test_the_supervisor_asks_the_model_with_the_question_the_order_the_reports_and_the_choices_left():
    model = scripted("orders", "returns", "finish")
    node = make_supervisor_node(model)
    node(state_with())
    node(state_with(order_report="O", hops=1))
    node(state_with(order_report="O", return_report="R", hops=2))
    first, second, third = model.calls
    assert isinstance(first[0], SystemMessage)
    assert first[0].text == SUPERVISOR_PROMPT
    assert isinstance(first[1], HumanMessage)
    assert first[1].text == f"Question: Where is it?\nOrder: {MUG}\nReports so far: none yet\nChoices left: orders, returns"
    assert second[1].text == f"Question: Where is it?\nOrder: {MUG}\nReports so far: orders: O\nChoices left: returns, finish"
    assert third[1].text == (
        f"Question: Where is it?\nOrder: {MUG}\nReports so far: orders: O; returns: R\nChoices left: finish"
    )
    assert len(first) == 2


def test_a_hand_off_goes_to_the_specialist_and_counts():
    for choice in ("orders", "returns"):
        node = make_supervisor_node(scripted(choice, choice))
        assert node(state_with(hops=0)) == Command(goto=choice, update={"hops": 1})
        assert node(state_with(hops=2)) == Command(goto=choice, update={"hops": 3})


def test_the_supervisor_treats_a_missing_hops_as_zero():
    node = make_supervisor_node(scripted("orders"))
    state = state_with()
    del state["hops"]
    assert node(state) == Command(goto="orders", update={"hops": 1})


def test_the_supervisor_refuses_any_choice_that_is_not_in_the_choices_left():
    # A specialist that has reported would write the same report again, because nothing has changed since. That holds for
    # every specialist that has reported, not only the one of the last hand-off.
    model = scripted("orders", "orders", "returns", "returns")
    node = make_supervisor_node(model)
    assert node(state_with(order_report="O", hops=1)) == Command(goto="escalate")  # orders reported on the last hand-off
    both = state_with(order_report="O", return_report="R", hops=2)
    assert node(both) == Command(goto="escalate")  # orders reported, though returns had the last hand-off
    assert node(both) == Command(goto="escalate")  # returns reported too
    # A specialist that is still in the choices left is a hand-off as usual.
    assert node(state_with(order_report="O", hops=1)) == Command(goto="returns", update={"hops": 2})
    assert len(model.calls) == 4  # the model was asked each time: the refusal reads its reply


def test_finish_goes_to_finish_only_when_there_is_a_report():
    node = make_supervisor_node(scripted("finish", "finish", "finish"))
    assert node(state_with(order_report="O")) == Command(goto="finish")
    assert node(state_with(return_report="R")) == Command(goto="finish")
    assert node(state_with()) == Command(goto="escalate")  # nothing to say


def test_a_reply_that_cannot_be_read_goes_to_a_person():
    for reply in ("billing", "", "I do not know"):
        assert make_supervisor_node(scripted(reply))(state_with(order_report="O")) == Command(goto="escalate")


def test_the_stop_rule_hands_over_to_a_person_before_asking_the_model():
    model = scripted("orders")
    node = make_supervisor_node(model)
    assert node(state_with(hops=MAX_HOPS)) == Command(goto="escalate")
    assert node(state_with(hops=MAX_HOPS + 4)) == Command(goto="escalate")
    assert model.calls == []
    assert node(state_with(hops=MAX_HOPS - 1)) == Command(goto="orders", update={"hops": MAX_HOPS})
    assert len(model.calls) == 1


def test_finish_node_joins_the_reports_in_the_order_of_the_specialists():
    assert finish_node({"order_report": "A.", "return_report": "B."}) == {"status": "answered", "answer": "A. B."}
    assert finish_node({"order_report": "", "return_report": "B."}) == {"status": "answered", "answer": "B."}
    assert finish_node({"order_report": "A."}) == {"status": "answered", "answer": "A."}


def test_escalate_node_tells_the_customer_that_a_person_will_reply():
    assert escalate_node({}) == {"status": "escalated", "answer": ESCALATION_ANSWER}
    assert "person" in ESCALATION_ANSWER


# --- The support graph ------------------------------------------------------------------------------------------


def test_the_graph_has_these_nodes_and_edges_and_the_saver_that_it_was_given():
    graph, _, saver = make_graph()
    drawing = graph.get_graph()
    assert sorted(name for name in drawing.nodes if name not in (START, END)) == [
        "escalate",
        "finish",
        "orders",
        "returns",
        "supervisor",
    ]
    assert edges_of(graph) == {
        (START, "supervisor", False),
        ("supervisor", "orders", True),
        ("supervisor", "returns", True),
        ("supervisor", "finish", True),
        ("supervisor", "escalate", True),
        ("orders", "supervisor", False),
        ("returns", "supervisor", False),
        ("finish", END, False),
        ("escalate", END, False),
    }
    assert graph.checkpointer is saver
    assert build_support_graph(scripted("finish")).checkpointer is None


def test_the_graph_with_the_subgraphs_opened_shows_the_nodes_inside_them():
    graph, *_ = make_graph()
    inside = sorted(name for name in graph.get_graph(xray=True).nodes if ":" in name)
    assert inside == [
        "orders:describe_order",
        "orders:find_order",
        "returns:check_delivered",
        "returns:check_window",
    ]


def test_a_question_that_needs_both_specialists_gets_both_reports():
    graph, model, _ = make_graph("orders", "returns", "finish")
    result = ask_support(graph, "t1", "Where is my mug, and can I send it back?", MUG)
    assert result == SupportResult("answered", f"{MUG_ORDER} {MUG_RETURN}", 2)
    assert len(model.calls) == 3


def test_a_question_for_one_specialist_uses_one():
    graph, model, _ = make_graph("returns", "finish")
    result = ask_support(graph, "t1", "Can I return my lamp?", LAMP)
    assert result == SupportResult(
        "answered", "The lamp cannot be returned: it was delivered 45 days ago, outside the 30-day window.", 1
    )
    assert len(model.calls) == 2


def test_the_supervisor_sees_the_report_that_a_specialist_wrote():
    graph, model, _ = make_graph("orders", "finish")
    ask_support(graph, "t1", "Where is it?", KETTLE)
    assert model.calls[1][1].text.endswith(f"Reports so far: orders: {KETTLE_ORDER}\nChoices left: returns, finish")


def test_a_specialist_that_leaves_early_goes_back_to_the_supervisor_which_asks_again():
    graph, model, _ = make_graph("returns", "orders", "finish")
    result = ask_support(graph, "t1", "Can I return my kettle?", KETTLE)
    assert result.status == "answered"
    assert result.answer == f"{KETTLE_ORDER} {KETTLE_RETURN}"
    assert result.hand_offs == 2
    assert model.calls[1][1].text.endswith(f"Reports so far: returns: {KETTLE_RETURN}\nChoices left: orders, finish")


def test_a_model_that_keeps_naming_the_same_specialist_does_not_get_it_again():
    # A small model may answer `orders` on every turn, even after the orders report is in. The specialist is sent once:
    # the second `orders` is refused, and the question goes to a person at once, after one hand-off and not three.
    graph, model, _ = make_graph(*["orders"] * 20)
    result = ask_support(graph, "t1", "Where is my order, and can I send it back?", MUG)
    assert result == SupportResult("escalated", ESCALATION_ANSWER, 1)
    assert len(model.calls) == 2
    assert model.calls[1][1].text.endswith("Choices left: returns, finish")  # the model was offered the returns specialist


def test_orders_returns_orders_goes_to_a_person_at_the_third_choice():
    # The orders specialist has reported, so the third `orders` is not in the choices left, and the question goes to a person
    # after two hand-offs: the hop count is never reached.
    graph, model, _ = make_graph("orders", "returns", "orders")
    result = ask_support(graph, "t1", "Where is it?", MUG)
    assert result == SupportResult("escalated", ESCALATION_ANSWER, 2)
    assert len(model.calls) == 3
    assert model.calls[2][1].text.endswith("Choices left: finish")  # the model was offered only finish


def test_a_supervisor_that_alternates_for_ever_goes_to_a_person_at_the_third_choice_too():
    graph, model, _ = make_graph(*["returns", "orders"] * 10)
    result = ask_support(graph, "t1", "Where is it?", MUG)
    assert result == SupportResult("escalated", ESCALATION_ANSWER, 2)
    assert len(model.calls) == 3


def test_the_hop_count_still_stops_a_specialist_that_is_offered_again_and_again():
    # The second line of defence. A specialist that writes an empty report (after a change to its code, for example) has not
    # reported as far as `choices_left` can tell, so it stays in the choices left. Only the hop count ends that run.
    calls = []

    def silent_orders(state):
        calls.append("orders")
        return {"order_report": ""}

    graph = StateGraph(SupportState)
    model = scripted(*["orders"] * 20)
    graph.add_node("supervisor", make_supervisor_node(model))
    graph.add_node("orders", silent_orders)
    graph.add_node("returns", make_returns_node(build_returns_graph()))
    graph.add_node("finish", finish_node)
    graph.add_node("escalate", escalate_node)
    graph.add_edge(START, "supervisor")
    graph.add_edge("orders", "supervisor")
    graph.add_edge("returns", "supervisor")
    graph.add_edge("finish", END)
    graph.add_edge("escalate", END)
    result = ask_support(graph.compile(), "t1", "Where is it?", MUG)
    assert result == SupportResult("escalated", ESCALATION_ANSWER, MAX_HOPS)
    assert calls == ["orders"] * MAX_HOPS
    assert len(model.calls) == MAX_HOPS  # it did not ask the model a fourth time


def test_the_longest_run_stays_far_inside_the_recursion_limit():
    graph, *_ = make_graph(*["orders", "returns"] * 10)
    steps = [step for step in graph.stream(start_input("q", MUG), thread_config("t1"), stream_mode="updates")]
    assert len(steps) == 6  # supervisor, two times (specialist, supervisor), escalate


def test_the_longest_run_of_6_steps_needs_a_recursion_limit_of_7():
    # LangGraph checks the limit once more after the last step, so a run of 6 steps fails with a limit of 6.
    for limit, passes in ((6, False), (7, True)):
        graph, *_ = make_graph(*["orders", "returns"] * 10)
        config = {**thread_config("t1"), "recursion_limit": limit}
        if passes:
            assert graph.invoke(start_input("q", MUG), config)["status"] == "escalated"
        else:
            with pytest.raises(GraphRecursionError):
                graph.invoke(start_input("q", MUG), config)


def test_an_answer_the_supervisor_cannot_read_goes_to_a_person():
    graph, _, _ = make_graph("I am not sure")
    assert ask_support(graph, "t1", "Hello?", MUG) == SupportResult("escalated", ESCALATION_ANSWER, 0)


def test_finish_before_any_report_goes_to_a_person():
    graph, _, _ = make_graph("finish")
    assert ask_support(graph, "t1", "Hello?", MUG).status == "escalated"


def test_a_graph_without_a_saver_works_and_forgets():
    graph, _, _ = make_graph("orders", "finish", checkpointer=False)
    assert ask_support(graph, "none", "Where is it?", MUG).answer == MUG_ORDER
    with pytest.raises(ValueError, match="No checkpointer set"):
        graph.get_state(thread_config("none"))


def test_the_orders_subgraph_inside_the_graph_does_not_leak_its_private_key():
    graph, *_ = make_graph("orders", "finish")
    ask_support(graph, "t1", "Where is it?", MUG)
    values = graph.get_state(thread_config("t1")).values
    assert "order" not in values
    assert values["order_report"] == MUG_ORDER


# --- ask_support and stream_support -----------------------------------------------------------------------------


def test_ask_support_checks_before_it_runs():
    graph, model, _ = make_graph("orders")
    with pytest.raises(ValueError, match="The question must not be empty"):
        ask_support(graph, "t1", "  ", MUG)
    with pytest.raises(ValueError, match="Unknown order: ord-9999"):
        ask_support(graph, "t1", "Hello", "ord-9999")
    with pytest.raises(ValueError, match="The thread id must not be empty"):
        ask_support(graph, " ", "Hello", MUG)
    assert graph.get_state(thread_config("t1")).values == {}  # nothing was saved
    assert model.calls == []


def test_ask_support_sets_the_recursion_limit_in_the_config():
    class Spy:
        def invoke(self, value, config):
            self.config = config
            return {"status": "answered", "answer": "a", "hops": 0}

    spy = Spy()
    ask_support(spy, "t1", "Hi", MUG)  # type: ignore[arg-type]
    assert spy.config == {"configurable": {"thread_id": "t1"}, "recursion_limit": RECURSION_LIMIT}


def test_stream_support_lists_every_node_that_ran_including_those_inside_the_specialists():
    graph, *_ = make_graph("orders", "returns", "finish")
    assert stream_support(graph, "t1", "Where is it, and can I return it?", MUG) == [
        "supervisor",
        "orders/find_order",
        "orders/describe_order",
        "orders",
        "supervisor",
        "returns/check_delivered",
        "returns/check_window",
        "returns",
        "supervisor",
        "finish",
    ]


def test_stream_support_shows_the_early_exit_of_a_specialist():
    graph, *_ = make_graph("returns", "orders", "finish")
    ran = stream_support(graph, "t1", "Can I return it?", KETTLE)
    assert ran[:3] == ["supervisor", "returns", "supervisor"]  # the Command leaves the subgraph before it reports
    assert "returns/check_window" not in ran  # the rest of the returns subgraph was skipped
    assert ran[-1] == "finish"


def test_stream_support_checks_before_it_runs():
    graph, model, _ = make_graph("orders")
    with pytest.raises(ValueError, match="Unknown order"):
        stream_support(graph, "t1", "Hello", "nope")
    assert model.calls == []


def test_streaming_without_subgraphs_shows_only_the_parent_nodes_and_the_chunk_is_not_a_pair():
    graph, *_ = make_graph("orders", "finish")
    chunks = list(graph.stream(start_input("q", MUG), thread_config("t1"), stream_mode="updates"))
    assert [name for chunk in chunks for name in chunk] == ["supervisor", "orders", "supervisor", "finish"]


def test_streaming_with_subgraphs_gives_pairs_whose_namespace_ends_in_an_id_that_changes():
    graph, *_ = make_graph("orders", "finish", "orders", "finish")
    namespaces = []
    for thread in ("a", "b"):
        for namespace, update in graph.stream(
            start_input("q", MUG), thread_config(thread), stream_mode="updates", subgraphs=True
        ):
            if "find_order" in update:
                namespaces.append(namespace)
    (first,), (second,) = namespaces
    assert first.startswith("orders:") and second.startswith("orders:")
    assert first != second  # never write one into code


# --- Checkpoints and subgraphs ----------------------------------------------------------------------------------


def test_the_parent_saves_one_checkpoint_per_step_and_the_subgraph_is_a_single_step():
    graph, *_ = make_graph("orders", "finish")
    ask_support(graph, "t1", "Where is it?", MUG)
    steps = [(s.metadata["step"], s.next) for s in graph.get_state_history(thread_config("t1"))]
    assert steps == [(4, ()), (3, ("finish",)), (2, ("supervisor",)), (1, ("orders",)), (0, ("supervisor",)), (-1, ("__start__",))]


def test_a_second_question_on_the_same_thread_starts_with_clean_counts_and_reports():
    graph, *_ = make_graph("orders", "finish", "returns", "finish")
    assert ask_support(graph, "t1", "Where is it?", MUG).answer == MUG_ORDER
    second = ask_support(graph, "t1", "Can I return my lamp?", LAMP)
    assert second.hand_offs == 1
    assert second.answer.startswith("The lamp cannot be returned")  # no old order report in it


def test_without_start_input_the_old_reports_and_count_carry_over_on_the_same_thread():
    graph, model, _ = make_graph("orders", "finish", "finish")
    ask_support(graph, "t1", "Where is it?", MUG)
    output = graph.invoke({"question": "Another?", "order_id": LAMP}, thread_config("t1"))
    assert output["hops"] == 1  # the count of the first question
    assert output["answer"] == MUG_ORDER  # the answer of the first question, for a question about the lamp
    assert len(model.calls) == 3


def test_two_threads_keep_their_own_state():
    graph, *_ = make_graph("orders", "finish", "returns", "finish")
    ask_support(graph, "a", "Where is it?", MUG)
    ask_support(graph, "b", "Can I return it?", LAMP)
    assert graph.get_state(thread_config("a")).values["order_id"] == MUG
    assert graph.get_state(thread_config("b")).values["order_id"] == LAMP
    assert graph.get_state(thread_config("b")).values["order_report"] == ""


class Outer(TypedDict):
    note: str


class Inner(TypedDict):
    note: str
    drafted: str


def pausing_app(saver):
    """A parent graph with one subgraph node. The subgraph has two nodes, and the second one pauses for a person."""
    runs: list[str] = []

    def draft(state):
        runs.append("draft")
        return {"drafted": "ready"}

    def approve(state):
        runs.append("approve")
        return {"note": interrupt("Send it?")}

    inner = StateGraph(Inner)
    inner.add_node("draft", draft)
    inner.add_node("approve", approve)
    inner.add_edge(START, "draft")
    inner.add_edge("draft", "approve")
    inner.add_edge("approve", END)
    outer = StateGraph(Outer)
    outer.add_node("specialist", inner.compile())
    outer.add_edge(START, "specialist")
    outer.add_edge("specialist", END)
    return outer.compile(checkpointer=saver), runs


def test_a_subgraph_can_pause_for_a_person_and_the_parents_saver_keeps_the_pause():
    app, runs = pausing_app(InMemorySaver())
    config = thread_config("p")
    output = app.invoke({"note": "?"}, config)
    assert output["__interrupt__"][0].value == "Send it?"
    snapshot = app.get_state(config, subgraphs=True)
    assert snapshot.next == ("specialist",)
    (task,) = snapshot.tasks
    assert task.state.next == ("approve",)  # the subgraph's own checkpoint: it waits at its second node
    assert task.state.values["drafted"] == "ready"
    assert app.invoke(Command(resume="yes"), config) == {"note": "yes"}
    assert runs == ["draft", "approve", "approve"]  # the finished node is not run again, the paused one is


def test_a_subgraph_that_pauses_cannot_be_resumed_without_a_saver_on_the_parent():
    app, _ = pausing_app(None)
    config = thread_config("p")
    assert "__interrupt__" in app.invoke({"note": "?"}, config)
    with pytest.raises(RuntimeError, match="without checkpointer"):
        app.invoke(Command(resume="yes"), config)


# --- The traps, each seen by running it -------------------------------------------------------------------------


def test_a_key_with_a_reducer_that_both_graphs_share_is_added_twice():
    class Both(TypedDict):
        notes: Annotated[list[str], operator.add]

    sub = StateGraph(Both)
    sub.add_node("write", lambda state: {"notes": ["from the subgraph"]})
    sub.add_edge(START, "write")
    sub.add_edge("write", END)
    parent = StateGraph(Both)
    parent.add_node("specialist", sub.compile())
    parent.add_edge(START, "specialist")
    parent.add_edge("specialist", END)
    output = parent.compile().invoke({"notes": ["earlier"]})
    # The subgraph starts from the parent's list, adds to it and returns the whole list, and the parent adds that list again.
    assert output["notes"] == ["earlier", "earlier", "from the subgraph"]


class Report(TypedDict):
    order_id: str
    order_report: str


def test_a_key_that_the_parent_does_not_declare_is_dropped_without_an_error():
    class Small(TypedDict):
        order_id: str

    sub = StateGraph(Report)
    sub.add_node("write", lambda state: {"order_report": "lost"})
    sub.add_edge(START, "write")
    sub.add_edge("write", END)
    parent = StateGraph(Small)
    parent.add_node("orders", sub.compile())
    parent.add_edge(START, "orders")
    parent.add_edge("orders", END)
    assert parent.compile().invoke({"order_id": MUG}) == {"order_id": MUG}


def test_catching_every_exception_around_a_subgraph_swallows_the_hand_off_to_the_parent():
    wrapper = make_returns_node(build_returns_graph())

    def careless(state):
        try:
            return wrapper(state)
        except Exception:
            return {"return_report": "swallowed"}

    graph = StateGraph(SupportState)
    graph.add_node("supervisor", lambda state: {"status": "back"})
    graph.add_node("returns", careless)
    graph.add_edge(START, "returns")
    graph.add_edge("returns", END)
    output = graph.compile().invoke({"question": "q", "order_id": KETTLE})
    assert output["return_report"] == "swallowed"
    assert "status" not in output  # the supervisor never ran


def test_a_node_that_names_the_next_node_without_the_annotation_is_missing_from_the_drawing():
    def supervisor(state: SupportState):  # no `Command[Literal[...]]` return annotation
        return Command(goto="finish")

    graph = StateGraph(SupportState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "supervisor")
    graph.add_edge("finish", END)
    compiled = graph.compile()
    assert ("supervisor", "finish", True) not in edges_of(compiled)  # the drawing is wrong...
    output = compiled.invoke({"question": "q", "order_id": MUG, "order_report": "r"})
    assert output["answer"] == "r"  # ...but the run still works


def test_two_nodes_that_hand_off_to_each_other_run_until_the_recursion_limit():
    class Count(TypedDict):
        n: int

    def ping(state) -> Command[Literal["pong"]]:
        return Command(goto="pong", update={"n": state["n"] + 1})

    def pong(state) -> Command[Literal["ping"]]:
        return Command(goto="ping", update={"n": state["n"] + 1})

    graph = StateGraph(Count)
    graph.add_node("ping", ping)
    graph.add_node("pong", pong)
    graph.add_edge(START, "ping")
    with pytest.raises(GraphRecursionError, match="Recursion limit of 10 reached"):
        graph.compile().invoke({"n": 0}, {"recursion_limit": 10})
