"""Tests for lesson 5. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import scripted, tool_call_message
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException, tool
from langchain_ollama import ChatOllama
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from main import (
    MODEL_NAME,
    SYSTEM_PROMPT,
    AgentStepLimitError,
    PriceArgs,
    ask,
    check_stock,
    clean_question,
    make_agent,
    make_model,
    make_tools,
    price_for,
    recursion_limit_for,
    stream_steps,
    tools_used,
)

BOTH_TOOLS = {"tool_names": ["check_stock", "price_for"], "tool_choice": None}


def call(name, args, call_id="call_1"):
    """A tool call as it appears in `AIMessage.tool_calls`."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def stock_calls(count):
    """A script of `count` replies that each ask for the stock of a mug."""
    return [tool_call_message("check_stock", {"sku": "MUG-01"}, call_id=f"c{i}") for i in range(count)]


def agent_for(*replies, tools=None):
    model = scripted(*replies)
    return model, make_agent(model, tools)


# --- the shop functions, the model and clean_question (written for you) ---


def test_make_model_returns_an_ollama_chat_model():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME
    assert model.temperature == 0


def test_the_shop_functions_work_without_a_model():
    assert check_stock("MUG-01") == 12
    assert check_stock("TEA-02") == 0
    assert price_for("MUG-01", 3) == "£25.50"


@pytest.mark.parametrize("function, arguments", [(check_stock, ("NOPE",)), (price_for, ("NOPE", 1))])
def test_the_shop_functions_raise_a_tool_exception_for_an_unknown_product(function, arguments):
    with pytest.raises(ToolException, match="Unknown SKU 'NOPE'"):
        function(*arguments)


def test_clean_question_strips_the_spaces_around_a_question():
    assert clean_question("  Hello there \n") == "Hello there"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_clean_question_rejects_a_blank_question(blank):
    with pytest.raises(ValueError, match="The question must not be empty."):
        clean_question(blank)


# --- make_tools ---


def test_make_tools_returns_two_tools_in_order():
    tools = make_tools()
    assert all(isinstance(t, BaseTool) for t in tools)
    assert [t.name for t in tools] == ["check_stock", "price_for"]


def test_a_tool_takes_its_description_from_the_docstring():
    stock, price = make_tools()
    assert stock.description == check_stock.__doc__
    assert price.description == price_for.__doc__


def test_the_tools_have_the_schemas_the_model_will_read():
    stock, price = make_tools()
    assert list(stock.args) == ["sku"]
    assert price.args_schema is PriceArgs
    assert price.args["quantity"]["maximum"] == 100


def test_the_tools_run_as_the_plain_functions_do():
    stock, price = make_tools()
    assert stock.invoke({"sku": "MUG-01"}) == 12
    assert price.invoke({"sku": "PEN-03", "quantity": 2}) == "£2.40"


def test_a_tool_turns_its_own_tool_exception_into_an_error_message():
    stock, _ = make_tools()
    message = stock.invoke(call("check_stock", {"sku": "NOPE"}, "call_8"))
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == "call_8"
    assert message.content == "Unknown SKU 'NOPE'. Known SKUs: MUG-01, TEA-02, PEN-03."


# --- make_agent ---


def test_make_agent_builds_a_langgraph_graph_with_a_model_node_and_a_tools_node():
    _, agent = agent_for("Hi.")
    assert isinstance(agent, CompiledStateGraph)
    assert {"model", "tools"} <= set(agent.get_graph().nodes)


def test_an_agent_without_tools_has_no_tools_node():
    model = scripted("Hello!")
    agent = make_agent(model, [])
    assert "tools" not in agent.get_graph().nodes
    assert agent.invoke({"messages": "Hi"})["messages"][-1].text == "Hello!"


def test_make_agent_uses_the_shop_tools_unless_it_is_given_others():
    model, agent = agent_for("Hi.")
    agent.invoke({"messages": "Hi"})
    assert model.bindings == [BOTH_TOOLS]


def test_make_agent_uses_the_tools_that_are_passed_in():
    seen = []

    @tool
    def ping(word: str) -> str:
        """Say the word back."""
        seen.append(word)
        return f"pong {word}"

    model, agent = agent_for(tool_call_message("ping", {"word": "hi"}), "pong, it said.", tools=[ping])
    messages = agent.invoke({"messages": "Ping hi"})["messages"]
    assert seen == ["hi"]
    assert messages[2].content == "pong hi"
    assert {b["tool_names"][0] for b in model.bindings} == {"ping"}
    assert [b["tool_names"] for b in model.bindings] == [["ping"], ["ping"]]


def test_the_system_prompt_is_the_first_message_of_every_model_call():
    model, agent = agent_for(tool_call_message("check_stock", {"sku": "MUG-01"}), "12 mugs.")
    agent.invoke({"messages": "How many mugs?"})
    assert len(model.calls) == 2
    for sent in model.calls:
        assert isinstance(sent[0], SystemMessage)
        assert sent[0].content == SYSTEM_PROMPT


def test_make_agent_passes_on_a_system_prompt_of_your_own():
    model = scripted("Ahoy!")
    make_agent(model, system_prompt="You are a pirate.").invoke({"messages": "Hi"})
    assert model.calls[0][0].content == "You are a pirate."
    assert [m.type for m in model.calls[0]] == ["system", "human"]


def test_the_agent_binds_the_tools_again_on_every_model_call():
    model, agent = agent_for(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c1"),
        tool_call_message("price_for", {"sku": "MUG-01", "quantity": 2}, call_id="c2"),
        "Done.",
    )
    agent.invoke({"messages": "Stock and price?"})
    assert model.bindings == [BOTH_TOOLS, BOTH_TOOLS, BOTH_TOOLS]


# --- the messages in and out: ask ---


def test_ask_returns_the_whole_conversation_without_the_system_prompt():
    model, agent = agent_for(tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="call_a"), "12 mugs.")
    messages = ask(agent, "How many MUG-01 are in stock?")
    assert [type(m) for m in messages] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert messages[0].content == "How many MUG-01 are in stock?"
    assert messages[1].tool_calls[0]["id"] == "call_a"
    assert (messages[2].tool_call_id, messages[2].content, messages[2].status) == ("call_a", "12", "success")
    assert messages[3].text == "12 mugs."
    assert len(model.calls) == 2


def test_the_model_sees_the_tool_result_in_its_next_call():
    model, agent = agent_for(tool_call_message("check_stock", {"sku": "MUG-01"}), "12 mugs.")
    ask(agent, "How many mugs?")
    first, second = model.calls
    assert [m.type for m in first] == ["system", "human"]
    assert [m.type for m in second] == ["system", "human", "ai", "tool"]
    assert second[-1].content == "12"


def test_ask_returns_at_once_when_the_model_needs_no_tool():
    model, agent = agent_for("Hello! How can I help?")
    messages = ask(agent, "Hello")
    assert [m.type for m in messages] == ["human", "ai"]
    assert len(model.calls) == 1


def test_the_agent_goes_on_while_the_model_keeps_asking_for_tools():
    model, agent = agent_for(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c1"),
        tool_call_message("price_for", {"sku": "MUG-01", "quantity": 3}, call_id="c2"),
        "12 in stock; 3 cost £25.50.",
    )
    messages = ask(agent, "Stock and the price of 3?")
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai", "tool", "ai"]
    assert [m.content for m in messages if m.type == "tool"] == ["12", "£25.50"]
    assert len(model.calls) == 3


def test_the_agent_answers_every_tool_call_of_one_reply_in_order():
    both = AIMessage(
        content="",
        tool_calls=[call("check_stock", {"sku": "MUG-01"}, "call_x"), call("check_stock", {"sku": "TEA-02"}, "call_y")],
    )
    model, agent = agent_for(both, "12 mugs and no tea.")
    messages = ask(agent, "Mugs and tea?")
    assert [(m.tool_call_id, m.content) for m in messages if isinstance(m, ToolMessage)] == [
        ("call_x", "12"),
        ("call_y", "0"),
    ]
    assert len(model.calls) == 2


def test_ask_strips_the_question():
    _, agent = agent_for("Hi.")
    assert ask(agent, "  Hello there  \n")[0].content == "Hello there"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_ask_rejects_a_blank_question_without_calling_the_model(blank):
    model, agent = agent_for("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        ask(agent, blank)
    assert model.calls == []


# --- what the agent does when a tool goes wrong ---


def test_the_agent_survives_a_tool_error_and_the_model_can_correct_itself():
    model, agent = agent_for(
        tool_call_message("check_stock", {"sku": "MUG-1"}, call_id="bad"),
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="good"),
        "12 mugs.",
    )
    messages = ask(agent, "How many mugs?")
    first_result, second_result = [m for m in messages if isinstance(m, ToolMessage)]
    assert (first_result.status, first_result.tool_call_id) == ("error", "bad")
    assert "Unknown SKU 'MUG-1'" in first_result.content
    assert (second_result.status, second_result.tool_call_id, second_result.content) == ("success", "good", "12")
    assert "Unknown SKU 'MUG-1'" in model.calls[1][-1].content
    assert messages[-1].text == "12 mugs."


def test_price_for_turns_an_unknown_product_into_an_error_message_for_the_model():
    model, agent = agent_for(
        tool_call_message("price_for", {"sku": "MUG-1", "quantity": 2}, call_id="call_p"), "No such product."
    )
    messages = ask(agent, "Price of 2 MUG-1?")
    result = messages[2]
    assert (result.status, result.tool_call_id) == ("error", "call_p")
    assert result.content == "Unknown SKU 'MUG-1'. Known SKUs: MUG-01, TEA-02, PEN-03."
    assert model.calls[1][-1].content == result.content
    assert messages[-1].text == "No such product."


@pytest.mark.parametrize("quantity", [0, 101, "many"])
def test_the_agent_turns_invalid_arguments_into_an_error_message(quantity):
    model, agent = agent_for(
        tool_call_message("price_for", {"sku": "MUG-01", "quantity": quantity}, call_id="call_3"), "Sorry."
    )
    messages = ask(agent, "Price?")
    result = messages[2]
    assert (result.status, result.tool_call_id) == ("error", "call_3")
    assert "quantity" in result.content
    assert messages[-1].text == "Sorry."


def test_the_agent_answers_a_call_to_a_tool_that_does_not_exist_with_the_names_of_the_real_ones():
    _, agent = agent_for(tool_call_message("refund_order", {}, call_id="r1"), "I cannot refund orders.")
    messages = ask(agent, "Refund my order")
    assert messages[2].status == "error"
    assert messages[2].tool_call_id == "r1"
    assert "refund_order is not a valid tool" in messages[2].content
    assert "check_stock, price_for" in messages[2].content
    assert messages[-1].text == "I cannot refund orders."


@pytest.mark.parametrize("error", [RuntimeError("disk full"), KeyError("missing")])
def test_an_exception_that_is_not_a_tool_exception_ends_the_run(error):
    @tool
    def broken(word: str) -> str:
        """Always fails."""
        raise error

    model, agent = agent_for(tool_call_message("broken", {"word": "x"}), "never reached", tools=[broken])
    with pytest.raises(type(error)):
        ask(agent, "Break it")
    assert len(model.calls) == 1


# --- the step limit ---


@pytest.mark.parametrize("rounds, limit", [(0, 2), (1, 4), (2, 6), (4, 10)])
def test_recursion_limit_for_counts_two_steps_a_round_and_two_more(rounds, limit):
    assert recursion_limit_for(rounds) == limit


def test_recursion_limit_for_rejects_a_negative_number_of_rounds():
    with pytest.raises(ValueError, match="tool_rounds must be 0 or more."):
        recursion_limit_for(-1)


@pytest.mark.parametrize("rounds", [0, 1, 2, 3])
def test_the_limit_is_exactly_what_a_run_with_that_many_rounds_needs(rounds):
    """The formula is checked against LangGraph itself: one step more than needed works, one step fewer fails."""
    limit = recursion_limit_for(rounds)
    _, enough = agent_for(*stock_calls(rounds), "Done.")
    assert enough.invoke({"messages": "Go"}, {"recursion_limit": limit})["messages"][-1].text == "Done."
    _, too_few = agent_for(*stock_calls(rounds), "Done.")
    with pytest.raises(GraphRecursionError):
        too_few.invoke({"messages": "Go"}, {"recursion_limit": limit - 1})


def test_ask_stops_with_an_agent_step_limit_error_after_max_tool_rounds():
    model, agent = agent_for(*stock_calls(10))
    with pytest.raises(AgentStepLimitError, match="2 rounds") as caught:
        ask(agent, "Keep checking.", max_tool_rounds=2)
    assert isinstance(caught.value.__cause__, GraphRecursionError)
    assert len(model.calls) == 3


def test_ask_allows_four_rounds_by_default():
    model, agent = agent_for(*stock_calls(10))
    with pytest.raises(AgentStepLimitError, match="4 rounds"):
        ask(agent, "Keep checking.")
    assert len(model.calls) == 5


def test_the_last_allowed_round_may_end_with_the_final_answer():
    _, agent = agent_for(*stock_calls(2), "12 mugs.")
    assert ask(agent, "How many mugs?", max_tool_rounds=2)[-1].text == "12 mugs."


def test_no_tool_rounds_means_the_model_must_answer_at_once():
    _, answers = agent_for("Hello!")
    assert ask(answers, "Hi", max_tool_rounds=0)[-1].text == "Hello!"
    _, asks_for_a_tool = agent_for(*stock_calls(3))
    with pytest.raises(AgentStepLimitError):
        ask(asks_for_a_tool, "Hi", max_tool_rounds=0)


def test_ask_rejects_a_negative_number_of_rounds_without_calling_the_model():
    model, agent = agent_for("never used")
    with pytest.raises(ValueError, match="tool_rounds must be 0 or more."):
        ask(agent, "Hi", max_tool_rounds=-1)
    assert model.calls == []


# --- tools_used ---


def test_tools_used_lists_every_tool_the_model_asked_for_in_order():
    _, agent = agent_for(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c1"),
        AIMessage(
            content="",
            tool_calls=[
                call("price_for", {"sku": "MUG-01", "quantity": 3}, "c2"),
                call("check_stock", {"sku": "TEA-02"}, "c3"),
            ],
        ),
        "Done.",
    )
    assert tools_used(ask(agent, "Everything?")) == ["check_stock", "price_for", "check_stock"]


def test_tools_used_is_empty_when_no_tool_was_asked_for():
    assert tools_used([]) == []
    assert tools_used([HumanMessage("Hi"), AIMessage("Hello!")]) == []


def test_tools_used_ignores_tool_messages_and_human_messages():
    messages = [
        HumanMessage("check_stock?"),
        tool_call_message("check_stock", {"sku": "X"}),
        ToolMessage("12", tool_call_id="call_check_stock", name="check_stock"),
    ]
    assert tools_used(messages) == ["check_stock"]


# --- stream_steps ---


def test_stream_steps_yields_one_line_for_each_message_a_step_adds():
    _, agent = agent_for(tool_call_message("check_stock", {"sku": "MUG-01"}), "There are 12 mugs.")
    assert list(stream_steps(agent, "How many mugs?")) == [
        "model asks: check_stock({'sku': 'MUG-01'})",
        "tool says: 12",
        "agent answers: There are 12 mugs.",
    ]


def test_stream_steps_allows_four_rounds_by_default():
    _, agent = agent_for(*stock_calls(10))
    seen = []
    with pytest.raises(AgentStepLimitError, match="4 rounds"):
        for line in stream_steps(agent, "Keep checking."):
            seen.append(line)
    assert seen.count("tool says: 12") == 5


def test_stream_steps_shows_a_tool_error_and_the_recovery():
    _, agent = agent_for(
        tool_call_message("check_stock", {"sku": "MUG-1"}, call_id="c1"),
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c2"),
        "12 mugs.",
    )
    assert list(stream_steps(agent, "How many mugs?")) == [
        "model asks: check_stock({'sku': 'MUG-1'})",
        "tool says: Unknown SKU 'MUG-1'. Known SKUs: MUG-01, TEA-02, PEN-03.",
        "model asks: check_stock({'sku': 'MUG-01'})",
        "tool says: 12",
        "agent answers: 12 mugs.",
    ]


def test_stream_steps_gives_a_line_for_every_tool_call_and_result_of_one_reply():
    both = AIMessage(
        content="",
        tool_calls=[call("check_stock", {"sku": "MUG-01"}, "x"), call("check_stock", {"sku": "TEA-02"}, "y")],
    )
    _, agent = agent_for(both, "Done.")
    lines = list(stream_steps(agent, "Both?"))
    assert lines[:2] == ["model asks: check_stock({'sku': 'MUG-01'})", "model asks: check_stock({'sku': 'TEA-02'})"]
    # The two tools run at the same time, so their results can arrive in either order.
    assert sorted(lines[2:4]) == ["tool says: 0", "tool says: 12"]
    assert lines[4:] == ["agent answers: Done."]


def test_stream_steps_gives_each_step_as_it_finishes_and_not_all_at_the_end():
    ran = []

    @tool
    def ping(word: str) -> str:
        """Say the word back."""
        ran.append(word)
        return word

    model, agent = agent_for(tool_call_message("ping", {"word": "a"}), "Done.", tools=[ping])
    steps = stream_steps(agent, "Ping")
    assert model.calls == []
    assert next(steps) == "model asks: ping({'word': 'a'})"
    assert ran == []
    assert len(model.calls) == 1
    assert next(steps) == "tool says: a"
    assert ran == ["a"]
    assert list(steps) == ["agent answers: Done."]


def test_stream_steps_yields_the_lines_before_the_step_limit_and_then_raises():
    _, agent = agent_for(*stock_calls(10))
    seen = []
    with pytest.raises(AgentStepLimitError, match="1 rounds") as caught:
        for line in stream_steps(agent, "Keep checking.", max_tool_rounds=1):
            seen.append(line)
    assert seen == [
        "model asks: check_stock({'sku': 'MUG-01'})",
        "tool says: 12",
        "model asks: check_stock({'sku': 'MUG-01'})",
        "tool says: 12",
    ]
    assert isinstance(caught.value.__cause__, GraphRecursionError)


@pytest.mark.parametrize("blank", ["", "  \n"])
def test_stream_steps_rejects_a_blank_question_without_calling_the_model(blank):
    model, agent = agent_for("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        list(stream_steps(agent, blank))
    assert model.calls == []


def test_stream_steps_strips_the_question():
    model, agent = agent_for("Hi.")
    list(stream_steps(agent, "  Hello  "))
    assert model.calls[0][-1].content == "Hello"
