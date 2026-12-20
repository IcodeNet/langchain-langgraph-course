"""Tests for lesson 8. They use plain Python nodes and a scripted fake model, so they need no Ollama and no API key."""

import operator
from typing import get_args, get_type_hints

import pytest
from course_support.fakes import scripted
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph

from main import (
    DELIVERY_ANSWER,
    DRAFT_SYSTEM_PROMPT,
    ESCALATION_ANSWER,
    MAX_ATTEMPTS,
    MAX_REPLY_CHARS,
    MODEL_NAME,
    RECURSION_LIMIT,
    RETURNS_ANSWER,
    TOPIC_KEYWORDS,
    DraftState,
    SupportState,
    ask_support,
    ask_with_drafts,
    build_draft_graph,
    build_support_graph,
    check_node,
    classify_node,
    clean_node,
    draw,
    edges_of,
    make_answer_node,
    make_draft_node,
    make_model,
    node_names,
    route_after_check,
    route_by_topic,
    stream_support,
    topic_of,
)

SHORT = "Your parcel is on its way."
LONG = "x" * (MAX_REPLY_CHARS + 1)
EXACT = "y" * MAX_REPLY_CHARS


# --- The settings and the state -------------------------------------------------------------------------------


def test_make_model_is_an_ollama_chat_model_at_temperature_zero():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME == "llama3.2"
    assert model.temperature == 0


def test_the_loop_settings_leave_room_for_every_step():
    # Three drafts, three checks and the hand-over take 7 steps, well inside the limit.
    assert MAX_ATTEMPTS == 3
    assert MAX_REPLY_CHARS == 120
    assert RECURSION_LIMIT >= 2 * MAX_ATTEMPTS + 1


def test_the_state_keys_that_collect_values_have_the_add_reducer():
    for state in (SupportState, DraftState):
        hint = get_type_hints(state, include_extras=True)["visited"]
        assert get_args(hint)[1] is operator.add


def test_the_other_state_keys_have_no_reducer():
    hints = get_type_hints(SupportState, include_extras=True)
    for key in ("question", "topic", "answer"):
        assert not hasattr(hints[key], "__metadata__")


def test_the_draft_state_collects_drafts_with_a_reducer():
    hint = get_type_hints(DraftState, include_extras=True)["drafts"]
    assert get_args(hint)[1] is operator.add
    assert get_type_hints(DraftState, include_extras=True)["attempts"] is int


# --- clean_node -----------------------------------------------------------------------------------------------


def test_clean_node_strips_the_question_and_records_the_step():
    assert clean_node({"question": "  Where is my parcel?  \n"}) == {
        "question": "Where is my parcel?",
        "visited": ["clean"],
    }


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_clean_node_rejects_a_blank_question(blank):
    with pytest.raises(ValueError, match="The question must not be empty."):
        clean_node({"question": blank})


def test_clean_node_returns_only_the_keys_that_it_changes():
    assert set(clean_node({"question": "Hi", "topic": "other", "answer": "x"})) == {"question", "visited"}


# --- topic_of and classify_node -------------------------------------------------------------------------------


def test_topic_keywords_start_with_delivery_then_returns():
    assert list(TOPIC_KEYWORDS) == ["delivery", "returns"]


@pytest.mark.parametrize(
    "question",
    [
        "Where is my parcel?",
        "How much is shipping to Leeds?",
        "Can I get a tracking link?",
        "WHEN WILL THE COURIER ARRIVE?",
        "Do you deliver on Saturdays?",
    ],
)
def test_topic_of_finds_delivery_questions(question):
    assert topic_of(question) == "delivery"


@pytest.mark.parametrize(
    "question",
    [
        "I want a refund.",
        "Can I return a mug?",
        "How do I exchange this?",
        "Can I send it back?",
        "RETURN POLICY please",
    ],
)
def test_topic_of_finds_returns_questions(question):
    assert topic_of(question) == "returns"


@pytest.mark.parametrize("question", ["What are your opening hours?", "Hello", "Is the mug dishwasher safe?"])
def test_topic_of_calls_everything_else_other(question):
    assert topic_of(question) == "other"


def test_topic_of_prefers_delivery_when_a_question_has_both():
    assert topic_of("Where is my parcel? I want a refund.") == "delivery"


def test_classify_node_puts_the_topic_in_the_state():
    assert classify_node({"question": "Can I return a mug?"}) == {"topic": "returns", "visited": ["classify"]}


# --- route_by_topic -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("topic", ["delivery", "returns", "other"])
def test_route_by_topic_returns_the_topic_label(topic):
    assert route_by_topic({"question": "q", "topic": topic}) == topic


def test_route_by_topic_sends_an_unknown_topic_to_other():
    assert route_by_topic({"question": "q", "topic": "billing"}) == "other"


def test_route_by_topic_copes_with_a_state_that_has_no_topic():
    assert route_by_topic({"question": "q"}) == "other"


# --- make_answer_node -----------------------------------------------------------------------------------------


def test_make_answer_node_writes_the_text_and_its_name():
    node = make_answer_node("delivery", "It takes 3 days.")
    assert node({"question": "q"}) == {"answer": "It takes 3 days.", "visited": ["delivery"]}


def test_each_answer_node_remembers_its_own_name_and_text():
    first = make_answer_node("first", "One.")
    second = make_answer_node("second", "Two.")
    assert first({})["answer"] == "One."
    assert second({})["visited"] == ["second"]


def test_the_fixed_answers_are_different():
    assert len({DELIVERY_ANSWER, RETURNS_ANSWER, ESCALATION_ANSWER}) == 3


# --- build_support_graph --------------------------------------------------------------------------------------


def test_build_support_graph_returns_a_compiled_graph():
    assert isinstance(build_support_graph(), CompiledStateGraph)


def test_the_support_graph_has_five_nodes_in_order():
    assert node_names(build_support_graph()) == ["clean", "classify", "delivery", "returns", "escalate"]


def test_the_support_graph_has_the_right_edges():
    assert edges_of(build_support_graph()) == {
        (START, "clean", False),
        ("clean", "classify", False),
        ("classify", "delivery", True),
        ("classify", "returns", True),
        ("classify", "escalate", True),
        ("delivery", END, False),
        ("returns", END, False),
        ("escalate", END, False),
    }


def test_the_mermaid_text_names_the_nodes_and_the_start_and_end():
    text = draw(build_support_graph())
    assert text.startswith("---") or "graph" in text
    for name in ("__start__", "clean", "classify", "delivery", "returns", "escalate", "__end__"):
        assert name in text


# --- ask_support ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "topic", "answer", "branch"),
    [
        ("Where is my parcel?", "delivery", DELIVERY_ANSWER, "delivery"),
        ("Can I return a mug?", "returns", RETURNS_ANSWER, "returns"),
        ("What are your opening hours?", "other", ESCALATION_ANSWER, "escalate"),
    ],
)
def test_ask_support_takes_the_branch_for_the_topic(question, topic, answer, branch):
    result = ask_support(build_support_graph(), question)
    assert result["topic"] == topic
    assert result["answer"] == answer
    assert result["visited"] == ["clean", "classify", branch]


def test_ask_support_returns_the_cleaned_question():
    assert ask_support(build_support_graph(), "   Where is my parcel?  ")["question"] == "Where is my parcel?"


def test_ask_support_lets_the_blank_question_error_through():
    with pytest.raises(ValueError, match="The question must not be empty."):
        ask_support(build_support_graph(), "   ")


def test_a_graph_can_be_run_again_and_each_run_starts_afresh():
    graph = build_support_graph()
    first = ask_support(graph, "Where is my parcel?")
    second = ask_support(graph, "Can I return a mug?")
    assert first["visited"] == ["clean", "classify", "delivery"]
    assert second["visited"] == ["clean", "classify", "returns"]


# --- stream_support -------------------------------------------------------------------------------------------


def test_stream_support_gives_one_pair_per_node_in_order():
    steps = stream_support(build_support_graph(), "Where is my parcel?")
    assert [name for name, _ in steps] == ["clean", "classify", "delivery"]


def test_stream_support_gives_exactly_what_each_node_returned():
    steps = stream_support(build_support_graph(), "  Can I return a mug? ")
    assert steps == [
        ("clean", {"question": "Can I return a mug?", "visited": ["clean"]}),
        ("classify", {"topic": "returns", "visited": ["classify"]}),
        ("returns", {"answer": RETURNS_ANSWER, "visited": ["returns"]}),
    ]


def test_stream_support_ends_with_the_escalation_for_an_unknown_topic():
    steps = stream_support(build_support_graph(), "Hello")
    assert steps[-1] == ("escalate", {"answer": ESCALATION_ANSWER, "visited": ["escalate"]})


# --- make_draft_node ------------------------------------------------------------------------------------------


def test_the_draft_node_asks_the_model_with_the_prompt_and_the_question():
    model = scripted(SHORT)
    update = make_draft_node(model)({"question": "Where is my parcel?"})
    assert update == {"drafts": [SHORT], "attempts": 1, "visited": ["draft"]}
    messages = model.calls[0]
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert messages[0].text == DRAFT_SYSTEM_PROMPT
    assert messages[1].text == "Where is my parcel?"


def test_the_draft_node_counts_the_attempts_so_far():
    update = make_draft_node(scripted(SHORT))({"question": "q", "drafts": [], "attempts": 2})
    assert update["attempts"] == 3


def test_the_draft_node_asks_for_a_rewrite_when_there_is_an_earlier_draft():
    model = scripted(SHORT)
    make_draft_node(model)({"question": "q", "drafts": [LONG], "attempts": 1})
    messages = model.calls[0]
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert messages[2].text == LONG
    assert messages[3].text == f"That is {len(LONG)} characters. Rewrite it in at most {MAX_REPLY_CHARS} characters."


def test_the_rewrite_request_names_the_last_draft_only():
    model = scripted(SHORT)
    make_draft_node(model)({"question": "q", "drafts": ["a" * 130, LONG], "attempts": 2})
    assert model.calls[0][2].text == LONG


def test_the_prompt_states_the_character_limit():
    assert str(MAX_REPLY_CHARS) in DRAFT_SYSTEM_PROMPT


# --- check_node -----------------------------------------------------------------------------------------------


def test_check_node_approves_a_short_draft_and_sets_the_answer():
    assert check_node({"drafts": [f"  {SHORT}  "]}) == {"approved": True, "answer": SHORT, "visited": ["check"]}


def test_check_node_approves_a_draft_of_exactly_the_limit():
    assert check_node({"drafts": [EXACT]})["approved"] is True


def test_check_node_rejects_a_draft_one_character_too_long():
    update = check_node({"drafts": [LONG]})
    assert update == {"approved": False, "visited": ["check"]}


@pytest.mark.parametrize("blank", ["", "   \n"])
def test_check_node_rejects_an_empty_draft(blank):
    assert check_node({"drafts": [blank]})["approved"] is False


def test_check_node_reads_the_latest_draft_only():
    assert check_node({"drafts": [LONG, SHORT]})["approved"] is True
    assert check_node({"drafts": [SHORT, LONG]})["approved"] is False


# --- route_after_check ----------------------------------------------------------------------------------------


def test_the_router_ends_when_the_draft_is_approved():
    assert route_after_check({"approved": True, "attempts": 1}) == END


def test_the_router_ends_when_approved_even_on_the_last_attempt():
    assert route_after_check({"approved": True, "attempts": MAX_ATTEMPTS}) == END


@pytest.mark.parametrize("attempts", [1, MAX_ATTEMPTS - 1])
def test_the_router_loops_back_while_tries_remain(attempts):
    assert route_after_check({"approved": False, "attempts": attempts}) == "draft"


@pytest.mark.parametrize("attempts", [MAX_ATTEMPTS, MAX_ATTEMPTS + 1])
def test_the_router_gives_up_when_the_tries_run_out(attempts):
    assert route_after_check({"approved": False, "attempts": attempts}) == "give_up"


# --- build_draft_graph and ask_with_drafts --------------------------------------------------------------------


def test_the_draft_graph_has_three_nodes_and_a_loop():
    graph = build_draft_graph(scripted())
    assert isinstance(graph, CompiledStateGraph)
    assert node_names(graph) == ["draft", "check", "give_up"]
    assert edges_of(graph) == {
        (START, "draft", False),
        ("draft", "check", False),
        ("check", "draft", True),
        ("check", "give_up", True),
        ("check", END, True),
        ("give_up", END, False),
    }


def test_a_short_first_draft_ends_the_loop_at_once():
    model = scripted(SHORT)
    result = ask_with_drafts(build_draft_graph(model), "Where is my parcel?")
    assert result["answer"] == SHORT
    assert result["approved"] is True
    assert result["attempts"] == 1
    assert result["drafts"] == [SHORT]
    assert result["visited"] == ["draft", "check"]
    assert len(model.calls) == 1


def test_a_long_draft_goes_round_the_loop_once():
    model = scripted(LONG, SHORT)
    result = ask_with_drafts(build_draft_graph(model), "q")
    assert result["drafts"] == [LONG, SHORT]
    assert result["attempts"] == 2
    assert result["answer"] == SHORT
    assert result["visited"] == ["draft", "check", "draft", "check"]


def test_the_drafts_list_grows_because_of_the_reducer():
    model = scripted(LONG, "z" * 125, EXACT)
    result = ask_with_drafts(build_draft_graph(model), "q")
    assert result["drafts"] == [LONG, "z" * 125, EXACT]
    assert result["attempts"] == MAX_ATTEMPTS
    assert result["answer"] == EXACT


def test_the_last_attempt_may_still_succeed():
    model = scripted(LONG, LONG, SHORT)
    result = ask_with_drafts(build_draft_graph(model), "q")
    assert result["answer"] == SHORT
    assert "give_up" not in result["visited"]


def test_the_loop_stops_after_the_last_attempt_and_hands_over_to_a_person():
    model = scripted(LONG, LONG, LONG)
    result = ask_with_drafts(build_draft_graph(model), "q")
    assert result["answer"] == ESCALATION_ANSWER
    assert result["approved"] is False
    assert result["attempts"] == MAX_ATTEMPTS
    assert result["visited"] == ["draft", "check", "draft", "check", "draft", "check", "give_up"]
    assert len(model.calls) == MAX_ATTEMPTS


def test_each_retry_shows_the_model_the_draft_before():
    model = scripted(LONG, SHORT)
    ask_with_drafts(build_draft_graph(model), "q")
    assert len(model.calls[0]) == 2
    assert len(model.calls[1]) == 4
    assert model.calls[1][2].text == LONG


def test_ask_with_drafts_passes_the_recursion_limit():
    class Recorder:
        def invoke(self, input, config=None):
            self.input, self.config = input, config
            return {"answer": "done"}

    recorder = Recorder()
    assert ask_with_drafts(recorder, "q") == {"answer": "done"}
    assert recorder.input == {"question": "q"}
    assert recorder.config == {"recursion_limit": RECURSION_LIMIT}


def test_a_loop_without_a_stop_condition_would_hit_the_recursion_limit():
    # The same graph shape, but a router that never stops: LangGraph ends the run with an error instead of looping for ever.
    from langgraph.graph import StateGraph

    graph = StateGraph(DraftState)
    graph.add_node("draft", make_draft_node(scripted(*[LONG] * 50)))
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "draft")
    with pytest.raises(GraphRecursionError):
        graph.compile().invoke({"question": "q"}, {"recursion_limit": 5})
