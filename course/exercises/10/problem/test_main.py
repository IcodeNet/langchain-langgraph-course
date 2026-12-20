"""Tests for lesson 10. They use plain Python nodes, the scripted fake model and the in-memory saver, so they need no Ollama and no API key."""

import operator
from typing import Annotated, Any, TypedDict

import pytest
from course_support.fakes import scripted
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt, interrupt
from pydantic import ValidationError

from main import (
    AUTO_REFUND_LIMIT_PENCE,
    MODEL_NAME,
    ORDERS,
    SUMMARY_PROMPT,
    RefundResult,
    RefundState,
    ReviewDecision,
    approval_node,
    build_refund_graph,
    check_decision,
    decide,
    decline_node,
    lookup_node,
    make_issue_refund_node,
    make_model,
    make_summarise_node,
    order_total,
    parse_answer,
    pounds,
    route_after_approval,
    route_by_amount,
    start_refund,
    thread_config,
    to_result,
    waiting_requests,
)

SUMMARY = "The customer says the mug arrived broken."
REASON = "The mug arrived broken."
BIG = "ord-1002"  # £89.50, over the limit: a person decides
SMALL = "ord-1001"  # £19.99, under the limit: paid at once


def make_graph(*replies, checkpointer=True):
    """The refund graph with a scripted model, and the model, saver and ledger that it uses."""
    model = scripted(*(replies or (SUMMARY,)))
    saver = InMemorySaver() if checkpointer else None
    ledger: list[tuple[str, int]] = []
    return build_refund_graph(model, saver, ledger), model, saver, ledger


def paused(thread="t1", order=BIG):
    """A graph that is waiting for a decision about `order` on `thread`."""
    graph, model, saver, ledger = make_graph()
    result = start_refund(graph, thread, order, REASON)
    assert result.status == "waiting"
    return graph, model, saver, ledger


class Tiny(TypedDict, total=False):
    """The state of the small graphs below, which show how `interrupt` behaves without the refund graph around it."""

    answer: Any
    log: Annotated[list[str], operator.add]


def tiny_graph(node, checkpointer=True, **compile_kwargs):
    """A graph of one node, `ask`, that is the function `node`."""
    graph = StateGraph(Tiny)
    graph.add_node("ask", node)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    return graph.compile(checkpointer=InMemorySaver() if checkpointer else None, **compile_kwargs)


CONFIG = thread_config("tiny")


# --- The settings, the helpers and the schema -------------------------------------------------------------------


def test_make_model_is_an_ollama_chat_model_at_temperature_zero():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME == "llama3.2"
    assert model.temperature == 0


def test_the_orders_and_the_limit():
    assert ORDERS == {"ord-1001": 1999, "ord-1002": 8950, "ord-1003": 24900}
    assert AUTO_REFUND_LIMIT_PENCE == 5000


@pytest.mark.parametrize(
    ("pence", "text"),
    [(8950, "£89.50"), (1999, "£19.99"), (500, "£5.00"), (5, "£0.05"), (0, "£0.00"), (123456, "£1234.56"), (5000, "£50.00")],
)
def test_pounds_writes_pence_for_people(pence, text):
    assert pounds(pence) == text


def test_order_total_looks_the_order_up():
    assert order_total("ord-1003") == 24900
    with pytest.raises(ValueError, match="Unknown order: ord-9999"):
        order_total("ord-9999")


def test_thread_config_names_the_thread_and_refuses_a_blank_id():
    assert thread_config("t1") == {"configurable": {"thread_id": "t1"}}
    with pytest.raises(ValueError, match="must not be empty"):
        thread_config("  ")


def test_a_review_decision_accepts_the_three_actions():
    assert ReviewDecision(action="approve").amount_pence is None
    assert ReviewDecision(action="approve").reason == ""
    assert ReviewDecision(action="edit", amount_pence=4500).amount_pence == 4500
    assert ReviewDecision(action="reject", reason="Not eligible").reason == "Not eligible"
    assert ReviewDecision.model_validate({"action": "approve"}) == ReviewDecision(action="approve")


@pytest.mark.parametrize(
    "bad",
    [
        {"action": "maybe"},
        {"action": "edit"},
        {"action": "edit", "amount_pence": 0},
        {"action": "edit", "amount_pence": -5},
        {"action": "edit", "amount_pence": "lots"},
        {"action": "edit", "amount_pence": True},  # True is 1 to Python, and would refund 1 penny
        {"action": "edit", "amount_pence": "4500"},  # text is not converted
        {"action": "edit", "amount_pence": 4500.0},  # neither is a float
        {"action": "approve", "amount_pence": True},
        {"action": "approve", "amout_pence": 100},
        {},
    ],
)
def test_a_review_decision_refuses_what_is_not_a_decision(bad):
    with pytest.raises(ValidationError):
        ReviewDecision.model_validate(bad)


# --- The nodes and routers --------------------------------------------------------------------------------------


def test_lookup_node_finds_the_total_and_asks_to_refund_all_of_it():
    assert lookup_node({"order_id": BIG, "reason": REASON}) == {"order_total_pence": 8950, "amount_pence": 8950}
    with pytest.raises(ValueError, match="Unknown order"):
        lookup_node({"order_id": "nope", "reason": REASON})


@pytest.mark.parametrize(
    ("pence", "label"),
    [(1999, "issue_refund"), (5000, "issue_refund"), (5001, "summarise"), (8950, "summarise"), (24900, "summarise")],
)
def test_route_by_amount_pays_up_to_the_limit_and_asks_above_it(pence, label):
    assert route_by_amount({"amount_pence": pence}) == label


def test_summarise_node_asks_the_model_once_with_the_request():
    model = scripted(SUMMARY)
    node = make_summarise_node(model)
    update = node({"order_id": BIG, "reason": REASON, "amount_pence": 8950})
    assert update == {"summary": SUMMARY}
    (messages,) = model.calls
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].text == SUMMARY_PROMPT
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].text == f"Order {BIG}, refund of £89.50. The customer says: {REASON}"


def test_check_decision_refuses_only_an_edit_above_the_total():
    total = 8950
    assert check_decision(ReviewDecision(action="approve"), total) is None
    assert check_decision(ReviewDecision(action="reject"), total) is None
    assert check_decision(ReviewDecision(action="edit", amount_pence=4500), total) is None
    assert check_decision(ReviewDecision(action="edit", amount_pence=8950), total) is None
    assert check_decision(ReviewDecision(action="edit", amount_pence=8951), total) == (
        "The refund cannot be more than the order total of £89.50."
    )


def test_route_after_approval_declines_a_rejection_and_pays_the_rest():
    assert route_after_approval({"decision": "reject"}) == "decline"
    assert route_after_approval({"decision": "approve"}) == "issue_refund"
    assert route_after_approval({"decision": "edit"}) == "issue_refund"


def test_issue_refund_node_records_one_payment_and_tells_the_customer():
    ledger: list[tuple[str, int]] = []
    node = make_issue_refund_node(ledger)
    update = node({"order_id": BIG, "amount_pence": 4500})
    assert ledger == [(BIG, 4500)]
    assert update == {"status": "refunded", "message": f"Your refund of £45.00 for order {BIG} has been issued."}


def test_decline_node_gives_the_reason_when_there_is_one():
    assert decline_node({"order_id": BIG, "note": "Not eligible"}) == {
        "status": "declined",
        "message": f"We could not refund order {BIG}. Reason: Not eligible",
    }
    plain = {"status": "declined", "message": f"We could not refund order {BIG}."}
    assert decline_node({"order_id": BIG, "note": ""}) == plain
    assert decline_node({"order_id": BIG}) == plain  # no person has decided, so there is no note in the state


# --- approval_node, alone in a graph (an interrupt works only inside a running graph) ----------------------------


def approval_only_graph():
    graph = StateGraph(RefundState)
    graph.add_node("approval", approval_node)
    graph.add_edge(START, "approval")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=InMemorySaver())


APPROVAL_INPUT = {
    "order_id": BIG,
    "reason": REASON,
    "summary": SUMMARY,
    "order_total_pence": 8950,
    "amount_pence": 8950,
}


def test_approval_node_pauses_with_a_question_for_the_person():
    graph = approval_only_graph()
    output = graph.invoke(APPROVAL_INPUT, CONFIG)
    (waiting,) = output["__interrupt__"]
    assert isinstance(waiting, Interrupt)
    assert waiting.value == {
        "question": f"Approve a refund of £89.50 for order {BIG}?",
        "order_id": BIG,
        "amount_pence": 8950,
        "reason": REASON,
        "summary": SUMMARY,
        "options": ["approve", "edit", "reject"],
    }
    assert "decision" not in output


def test_the_interrupt_carries_the_schema_of_the_answer_it_expects():
    graph = approval_only_graph()
    (waiting,) = graph.invoke(APPROVAL_INPUT, CONFIG)["__interrupt__"]
    schema = waiting.response_schema
    assert set(schema["properties"]) == {"action", "amount_pence", "reason"}
    assert schema["properties"]["action"]["enum"] == ["approve", "edit", "reject"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"action": "approve"}, {"decision": "approve", "amount_pence": 8950, "note": ""}),
        ({"action": "edit", "amount_pence": 4500}, {"decision": "edit", "amount_pence": 4500, "note": ""}),
        ({"action": "reject", "reason": "No"}, {"decision": "reject", "amount_pence": 8950, "note": "No"}),
        ({"action": "edit", "amount_pence": 8950}, {"decision": "edit", "amount_pence": 8950, "note": ""}),
    ],
)
def test_approval_node_turns_the_answer_into_a_state_update(answer, expected):
    graph = approval_only_graph()
    graph.invoke(APPROVAL_INPUT, CONFIG)
    output = graph.invoke(Command(resume=answer), CONFIG)
    assert {key: output[key] for key in expected} == expected
    assert "__interrupt__" not in output


def test_interrupt_returns_a_checked_review_decision_and_not_the_raw_dictionary():
    seen = []

    def spy(state):
        decision = interrupt("q", response_schema=ReviewDecision)
        seen.append(decision)
        return {"answer": decision.action}

    graph = tiny_graph(spy)
    graph.invoke({}, CONFIG)
    graph.invoke(Command(resume={"action": "reject", "reason": "x"}), CONFIG)
    assert seen == [ReviewDecision(action="reject", reason="x")]


def test_a_decision_above_the_total_asks_again_with_the_problem():
    graph = approval_only_graph()
    graph.invoke(APPROVAL_INPUT, CONFIG)
    output = graph.invoke(Command(resume={"action": "edit", "amount_pence": 9000}), CONFIG)
    (again,) = output["__interrupt__"]
    assert again.value["problem"] == "The refund cannot be more than the order total of £89.50."
    assert again.value["question"] == f"Approve a refund of £89.50 for order {BIG}?"
    assert "decision" not in output
    output = graph.invoke(Command(resume={"action": "edit", "amount_pence": 9500}), CONFIG)
    assert "problem" in output["__interrupt__"][0].value
    final = graph.invoke(Command(resume={"action": "approve"}), CONFIG)
    assert final["decision"] == "approve"
    assert "__interrupt__" not in final


# --- The refund graph -------------------------------------------------------------------------------------------


def test_the_graph_has_these_nodes_and_edges_and_the_saver_that_it_was_given():
    graph, _, saver, _ = make_graph()
    drawing = graph.get_graph()
    assert sorted(name for name in drawing.nodes if name not in (START, END)) == [
        "approval",
        "decline",
        "issue_refund",
        "lookup",
        "summarise",
    ]
    assert {(edge.source, edge.target, edge.conditional) for edge in drawing.edges} == {
        (START, "lookup", False),
        ("lookup", "issue_refund", True),
        ("lookup", "summarise", True),
        ("summarise", "approval", False),
        ("approval", "issue_refund", True),
        ("approval", "decline", True),
        ("issue_refund", END, False),
        ("decline", END, False),
    }
    assert graph.checkpointer is saver
    assert isinstance(graph, CompiledStateGraph)


def test_a_small_refund_is_paid_at_once_and_no_person_or_model_is_involved():
    graph, model, _, ledger = make_graph()
    result = start_refund(graph, "t1", SMALL, REASON)
    assert result == RefundResult("refunded", f"Your refund of £19.99 for order {SMALL} has been issued.")
    assert ledger == [(SMALL, 1999)]
    assert model.calls == []
    assert waiting_requests(graph, "t1") == []


def test_a_large_refund_pauses_and_nothing_is_paid():
    graph, model, _, ledger = paused()
    assert ledger == []
    assert len(model.calls) == 1
    (question,) = waiting_requests(graph, "t1")
    assert question["question"] == f"Approve a refund of £89.50 for order {BIG}?"
    assert question["summary"] == SUMMARY


def test_start_refund_returns_the_question_as_the_result():
    graph, *_ = make_graph()
    result = start_refund(graph, "t1", BIG, f"  {REASON}  ")
    assert result.status == "waiting"
    assert result.message == ""
    (question,) = result.questions
    assert question["reason"] == REASON  # stripped
    assert question["options"] == ["approve", "edit", "reject"]


def test_the_paused_run_is_a_checkpoint_that_waits_at_approval():
    graph, *_ = paused()
    snapshot = graph.get_state(thread_config("t1"))
    assert snapshot.next == ("approval",)
    assert snapshot.values["summary"] == SUMMARY
    assert snapshot.values["amount_pence"] == 8950
    assert "status" not in snapshot.values
    (waiting,) = snapshot.interrupts
    assert waiting.value["order_id"] == BIG
    (task,) = snapshot.tasks
    assert task.name == "approval"
    assert task.interrupts == snapshot.interrupts
    steps = [(s.metadata["step"], s.next) for s in graph.get_state_history(thread_config("t1"))]
    assert steps == [(2, ("approval",)), (1, ("summarise",)), (0, ("lookup",)), (-1, ("__start__",))]


def test_approve_pays_the_whole_amount_once():
    graph, model, _, ledger = paused()
    result = decide(graph, "t1", {"action": "approve"})
    assert result == RefundResult("refunded", f"Your refund of £89.50 for order {BIG} has been issued.")
    assert ledger == [(BIG, 8950)]
    assert len(model.calls) == 1  # the model node had finished, so the resume does not ask it again
    assert waiting_requests(graph, "t1") == []
    snapshot = graph.get_state(thread_config("t1"))
    assert snapshot.next == ()
    assert snapshot.values["decision"] == "approve"


def test_edit_pays_the_amount_that_the_person_chose():
    graph, _, _, ledger = paused()
    result = decide(graph, "t1", ReviewDecision(action="edit", amount_pence=4500))
    assert result.message == f"Your refund of £45.00 for order {BIG} has been issued."
    assert ledger == [(BIG, 4500)]
    assert graph.get_state(thread_config("t1")).values["decision"] == "edit"


def test_an_approve_or_a_reject_ignores_a_stray_amount_and_pays_the_whole_order_or_nothing():
    graph, _, _, ledger = paused("t1")
    assert decide(graph, "t1", {"action": "approve", "amount_pence": 100}).status == "refunded"
    assert ledger == [(BIG, 8950)]  # the amount in an approve is not used
    graph, _, _, ledger = paused("t2")
    assert decide(graph, "t2", {"action": "reject", "amount_pence": 100}).status == "declined"
    assert ledger == []


def test_reject_pays_nothing_and_gives_the_reason_to_the_customer():
    graph, _, _, ledger = paused()
    result = decide(graph, "t1", {"action": "reject", "reason": "The item is outside the return window."})
    assert result == RefundResult(
        "declined", f"We could not refund order {BIG}. Reason: The item is outside the return window."
    )
    assert ledger == []
    assert graph.get_state(thread_config("t1")).values["status"] == "declined"


def test_reject_without_a_reason_gives_a_plain_message():
    graph, _, _, ledger = paused()
    assert decide(graph, "t1", {"action": "reject"}).message == f"We could not refund order {BIG}."
    assert ledger == []


def test_an_edit_above_the_total_asks_again_and_pays_nothing_until_it_is_fixed():
    graph, model, _, ledger = paused()
    result = decide(graph, "t1", {"action": "edit", "amount_pence": 20000})
    assert result.status == "waiting"
    assert result.questions[0]["problem"] == "The refund cannot be more than the order total of £89.50."
    assert ledger == []
    result = decide(graph, "t1", {"action": "edit", "amount_pence": 5000})
    assert (result.status, ledger) == ("refunded", [(BIG, 5000)])
    assert len(model.calls) == 1


def test_the_answers_to_several_questions_in_one_node_are_matched_in_order():
    graph, _, _, ledger = paused()
    for amount in (20000, 30000, 40000):
        assert decide(graph, "t1", {"action": "edit", "amount_pence": amount}).status == "waiting"
    (question,) = waiting_requests(graph, "t1")
    assert "problem" in question
    result = decide(graph, "t1", {"action": "reject", "reason": "Enough"})
    assert result.status == "declined"
    assert ledger == []


def test_a_wrong_answer_is_refused_and_the_run_stays_paused_to_be_answered_again():
    graph, _, _, ledger = paused()
    wrong = ({"action": "maybe"}, {"action": "edit"}, {"action": "approve", "amout_pence": 1}, {"action": "edit", "amount_pence": -1})
    for bad in wrong:
        with pytest.raises(ValidationError):
            decide(graph, "t1", bad)
        assert len(waiting_requests(graph, "t1")) == 1
        assert graph.get_state(thread_config("t1")).next == ("approval",)
    assert ledger == []
    assert decide(graph, "t1", {"action": "approve"}).status == "refunded"
    assert ledger == [(BIG, 8950)]


def test_decide_refuses_when_nothing_waits():
    graph, _, _, ledger = make_graph()
    with pytest.raises(ValueError, match="Nothing is waiting for a decision on thread nobody"):
        decide(graph, "nobody", {"action": "approve"})
    assert graph.get_state(thread_config("nobody")).values == {}  # the refusal did not start a run
    start_refund(graph, "t1", SMALL, REASON)
    with pytest.raises(ValueError, match="Nothing is waiting"):
        decide(graph, "t1", {"action": "approve"})
    assert ledger == [(SMALL, 1999)]


def test_a_decision_is_used_once():
    graph, _, _, ledger = paused()
    decide(graph, "t1", {"action": "approve"})
    with pytest.raises(ValueError, match="Nothing is waiting"):
        decide(graph, "t1", {"action": "approve"})
    assert ledger == [(BIG, 8950)]


def test_start_refund_checks_before_it_runs():
    graph, model, _, ledger = make_graph()
    with pytest.raises(ValueError, match="The reason must not be empty"):
        start_refund(graph, "t1", BIG, "   ")
    with pytest.raises(ValueError, match="Unknown order: ord-9999"):
        start_refund(graph, "t1", "ord-9999", REASON)
    with pytest.raises(ValueError, match="The thread id must not be empty"):
        start_refund(graph, " ", BIG, REASON)
    assert graph.get_state(thread_config("t1")).values == {}  # nothing was saved
    assert model.calls == [] and ledger == []


def test_a_thread_that_waits_cannot_be_started_again():
    graph, model, _, _ = paused()
    before = waiting_requests(graph, "t1")
    with pytest.raises(ValueError, match="Thread t1 is already waiting for a decision"):
        start_refund(graph, "t1", SMALL, REASON)
    assert waiting_requests(graph, "t1") == before
    assert len(model.calls) == 1


def test_two_threads_wait_and_resume_independently():
    graph, _, _, ledger = make_graph(SUMMARY, "The customer wants £249.00 back.")
    start_refund(graph, "a", BIG, REASON)
    start_refund(graph, "b", "ord-1003", "Wrong size.")
    assert waiting_requests(graph, "a")[0]["order_id"] == BIG
    assert waiting_requests(graph, "b")[0]["order_id"] == "ord-1003"
    assert decide(graph, "b", {"action": "edit", "amount_pence": 10000}).status == "refunded"
    assert waiting_requests(graph, "b") == []
    assert waiting_requests(graph, "a")[0]["order_id"] == BIG  # a is still waiting
    assert decide(graph, "a", {"action": "reject"}).status == "declined"
    assert ledger == [("ord-1003", 10000)]


def test_a_new_saver_knows_no_paused_runs():
    _, _, _, ledger = paused()
    restarted, *_ = make_graph()
    assert waiting_requests(restarted, "t1") == []
    with pytest.raises(ValueError, match="Nothing is waiting"):
        decide(restarted, "t1", {"action": "approve"})
    assert ledger == []


def test_a_second_graph_that_shares_the_saver_can_read_and_resume_the_paused_run():
    graph, _, saver, ledger = paused()
    second = build_refund_graph(scripted("never asked"), saver, ledger)
    assert waiting_requests(second, "t1") == waiting_requests(graph, "t1")
    assert decide(second, "t1", {"action": "approve"}).status == "refunded"
    assert ledger == [(BIG, 8950)]


def test_to_result_reads_a_waiting_output_and_a_finished_one():
    waiting = Interrupt(value={"question": "Q?"}, id="x")
    assert to_result({"__interrupt__": [waiting], "order_id": BIG}) == RefundResult("waiting", "", ({"question": "Q?"},))
    assert to_result({"status": "declined", "message": "No."}) == RefundResult("declined", "No.", ())
    assert to_result({"status": "refunded", "message": "Yes.", "__interrupt__": []}) == RefundResult("refunded", "Yes.")


def test_the_waiting_questions_stream_as_an_interrupt_update():
    graph, *_ = make_graph()
    chunks = list(graph.stream({"order_id": BIG, "reason": REASON}, thread_config("s"), stream_mode="updates"))
    assert [list(chunk) for chunk in chunks] == [["lookup"], ["summarise"], ["__interrupt__"]]
    (waiting,) = chunks[-1]["__interrupt__"]
    assert waiting.value["order_id"] == BIG
    chunks = list(graph.stream(Command(resume={"action": "approve"}), thread_config("s"), stream_mode="updates"))
    assert [list(chunk) for chunk in chunks] == [["approval"], ["issue_refund"]]


# --- What interrupt does: each point seen by running it ---------------------------------------------------------


def test_interrupt_works_only_inside_a_running_graph():
    with pytest.raises(RuntimeError, match="outside of a runnable context"):
        approval_node(APPROVAL_INPUT)


def test_a_run_that_interrupts_returns_normally_with_the_question_under_interrupt():
    graph = tiny_graph(lambda state: {"answer": interrupt({"ask": "Sure?"})})
    output = graph.invoke({"log": ["before"]}, CONFIG)
    assert output["log"] == ["before"]
    assert "answer" not in output
    (waiting,) = output["__interrupt__"]
    assert waiting.value == {"ask": "Sure?"}
    assert graph.get_state(CONFIG).interrupts == (waiting,)
    assert graph.get_state(CONFIG).next == ("ask",)


def test_resuming_gives_the_answer_to_interrupt_and_finishes_the_run():
    graph = tiny_graph(lambda state: {"answer": interrupt("Sure?")})
    graph.invoke({}, CONFIG)
    output = graph.invoke(Command(resume="yes"), CONFIG)
    assert output["answer"] == "yes"
    assert graph.get_state(CONFIG).next == ()


@pytest.mark.parametrize("answer", [False, 0, "", [], "yes"])
def test_any_answer_that_is_not_none_resumes_the_run(answer):
    graph = tiny_graph(lambda state: {"answer": interrupt("Sure?")})
    graph.invoke({}, CONFIG)
    assert graph.invoke(Command(resume=answer), CONFIG)["answer"] == answer


def test_resuming_with_none_does_not_work():
    graph = tiny_graph(lambda state: {"answer": interrupt("Sure?")})
    graph.invoke({}, CONFIG)
    with pytest.raises(UnboundLocalError):
        graph.invoke(Command(resume=None), CONFIG)


def test_the_node_runs_again_from_the_top_on_resume_so_code_before_interrupt_runs_twice():
    runs = []

    def ask(state):
        runs.append("before")  # a side effect before the interrupt
        answer = interrupt("Sure?")
        runs.append("after")
        return {"answer": answer}

    graph = tiny_graph(ask)
    graph.invoke({}, CONFIG)
    assert runs == ["before"]
    graph.invoke(Command(resume="yes"), CONFIG)
    assert runs == ["before", "before", "after"]


def test_a_model_call_before_interrupt_in_the_same_node_is_paid_for_twice_and_in_an_earlier_node_once():
    model = scripted("one", "two", "three")

    def ask(state):
        model.invoke("Summarise")  # in the node that pauses
        return {"answer": interrupt("Sure?")}

    graph = tiny_graph(ask)
    graph.invoke({}, CONFIG)
    graph.invoke(Command(resume="yes"), CONFIG)
    assert len(model.calls) == 2

    # In the refund graph the model is asked in its own node, before the one that pauses.
    refund, refund_model, *_ = paused()
    decide(refund, "t1", {"action": "approve"})
    assert len(refund_model.calls) == 1


def test_a_node_with_two_interrupts_asks_them_in_order_and_runs_from_the_top_each_time():
    runs = []

    def ask(state):
        runs.append("start")
        first = interrupt("First?")
        second = interrupt("Second?")
        return {"answer": [first, second]}

    graph = tiny_graph(ask)
    assert graph.invoke({}, CONFIG)["__interrupt__"][0].value == "First?"
    assert graph.invoke(Command(resume="a"), CONFIG)["__interrupt__"][0].value == "Second?"
    assert graph.get_state(CONFIG).next == ("ask",)
    assert graph.invoke(Command(resume="b"), CONFIG)["answer"] == ["a", "b"]
    assert runs == ["start", "start", "start"]


def test_a_resume_can_name_the_interrupt_that_it_answers_by_its_id():
    graph = tiny_graph(lambda state: {"answer": [interrupt("First?"), interrupt("Second?")]})
    first = graph.invoke({}, CONFIG)["__interrupt__"][0]
    second = graph.invoke(Command(resume={first.id: "a"}), CONFIG)["__interrupt__"][0]
    assert second.id != first.id
    assert graph.invoke(Command(resume={second.id: "b"}), CONFIG)["answer"] == ["a", "b"]


def test_catching_every_exception_around_interrupt_swallows_the_pause():
    def careless(state):
        try:
            return {"answer": interrupt("Sure?")}
        except Exception:
            return {"answer": "swallowed"}

    graph = tiny_graph(careless)
    output = graph.invoke({}, CONFIG)
    assert output["answer"] == "swallowed"
    assert "__interrupt__" not in output


def test_an_error_after_interrupt_keeps_the_bad_answer_so_check_the_answer_before_resuming():
    def strict(state):
        answer = interrupt("A number?")
        return {"answer": int(answer)}  # raises ValueError for "ten"

    graph = tiny_graph(strict)
    graph.invoke({}, CONFIG)
    with pytest.raises(ValueError):
        graph.invoke(Command(resume="ten"), CONFIG)
    assert len(graph.get_state(CONFIG).interrupts) == 1  # still waiting...
    with pytest.raises(ValueError):
        graph.invoke(Command(resume="10"), CONFIG)  # ...but the first answer is replayed, not this one


def test_a_graph_without_a_checkpointer_pauses_but_cannot_be_resumed():
    graph = tiny_graph(lambda state: {"answer": interrupt("Sure?")}, checkpointer=False)
    assert "__interrupt__" in graph.invoke({}, CONFIG)
    with pytest.raises(RuntimeError, match="without checkpointer"):
        graph.invoke(Command(resume="yes"), CONFIG)
    refund, *_ = make_graph(checkpointer=False)
    with pytest.raises(ValueError, match="No checkpointer set"):
        decide(refund, "t1", {"action": "approve"})


def test_a_graph_with_a_checkpointer_needs_a_thread_id():
    graph = tiny_graph(lambda state: {"answer": interrupt("Sure?")})
    with pytest.raises(ValueError, match="thread_id"):
        graph.invoke({})


def test_resuming_a_thread_that_does_not_exist_runs_the_graph_from_the_start_with_no_input():
    graph, model, _, ledger = make_graph()
    with pytest.raises(KeyError, match="order_id"):  # the first node runs, and finds no order
        graph.invoke(Command(resume={"action": "approve"}), thread_config("empty"))
    assert ledger == [] and model.calls == []


def test_a_new_input_on_a_paused_thread_starts_a_new_run_and_drops_the_question():
    graph, *_ = make_graph(SUMMARY, "The customer wants £249.00 back.")
    graph.invoke({"order_id": BIG, "reason": REASON}, thread_config("t1"))
    output = graph.invoke({"order_id": "ord-1003", "reason": "Wrong size."}, thread_config("t1"))
    (waiting,) = output["__interrupt__"]
    assert waiting.value["order_id"] == "ord-1003"
    assert [value["order_id"] for value in waiting_requests(graph, "t1")] == ["ord-1003"]


def test_a_static_breakpoint_pauses_before_a_node_without_a_question_and_resumes_with_none():
    graph = tiny_graph(lambda state: {"answer": "ran"}, interrupt_before=["ask"])
    graph.invoke({}, CONFIG)
    snapshot = graph.get_state(CONFIG)
    assert "answer" not in snapshot.values
    assert snapshot.next == ("ask",)
    assert snapshot.interrupts == ()
    assert graph.invoke(None, CONFIG)["answer"] == "ran"


# --- parse_answer (written for you) -----------------------------------------------------------------------------


def test_parse_answer_reads_what_a_person_types():
    assert parse_answer("approve") == ReviewDecision(action="approve")
    assert parse_answer("  Approve ") == ReviewDecision(action="approve")
    assert parse_answer("edit 45.50") == ReviewDecision(action="edit", amount_pence=4550)
    assert parse_answer("edit 19.99") == ReviewDecision(action="edit", amount_pence=1999)
    assert parse_answer("edit 45") == ReviewDecision(action="edit", amount_pence=4500)
    assert parse_answer("edit 45.5") == ReviewDecision(action="edit", amount_pence=4550)
    assert parse_answer("edit 0.07") == ReviewDecision(action="edit", amount_pence=7)
    assert parse_answer("edit 8.20") == ReviewDecision(action="edit", amount_pence=820)
    assert parse_answer("reject") == ReviewDecision(action="reject")
    assert parse_answer("reject Not eligible") == ReviewDecision(action="reject", reason="Not eligible")


def test_parse_answer_accepts_leading_zeros_as_the_same_amount():
    assert parse_answer("edit 00012") == ReviewDecision(action="edit", amount_pence=1200)
    assert parse_answer("edit 007.50") == ReviewDecision(action="edit", amount_pence=750)


@pytest.mark.parametrize(
    "text",
    [
        "", "yes", "approve now", "edit", "edit lots", "edit -3", "edit 0", "edit 0.00",
        "edit 1.005",  # more than two decimal places is refused and not rounded (a float would give 100 pence)
        "edit 45.505", "edit inf", "edit -inf", "edit nan", "edit Infinity", "edit 1e5", "edit 1e50", "edit 1_0",
        "edit 4.", "edit .5", "edit 4,50", "edit £4.50", "edit 4 5",
        "edit ٤٥", "edit ٤٥.٥٠", "edit ４５",  # digits of other scripts (Arabic-Indic and full-width) are not amounts
    ],
)  # fmt: skip
def test_parse_answer_refuses_anything_else(text):
    with pytest.raises(ValueError):
        parse_answer(text)  # a ValueError, never an OverflowError
