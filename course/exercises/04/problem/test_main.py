"""Tests for lesson 4. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import ScriptedChatModel, scripted, tool_call_message
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from pydantic import Field, ValidationError

from main import (
    MODEL_NAME,
    SYSTEM_PROMPT,
    PriceArgs,
    ToolLoopError,
    check_stock,
    describe_tools,
    make_model,
    make_tool_model,
    make_tools,
    price_for,
    run_tool_call,
    run_tool_loop,
)


class RecordingModel(ScriptedChatModel):
    """A scripted model that also notes which tools were bound to the copy that answered each call."""

    tools_seen: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.tools_seen.append(list(self.bound_tool_names))
        return super()._generate(messages, stop, run_manager, **kwargs)


def call(name, args, call_id="call_1"):
    """A tool call as it appears in `AIMessage.tool_calls`."""
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def by_name(tools=None):
    return {t.name: t for t in (tools or make_tools())}


# --- the shop functions and the model (written for you) ---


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
def test_the_shop_functions_raise_a_value_error_for_an_unknown_product(function, arguments):
    with pytest.raises(ValueError, match="Unknown SKU 'NOPE'"):
        function(*arguments)


# --- make_tools and describe_tools ---


def test_make_tools_returns_two_tools_in_order():
    tools = make_tools()
    assert all(isinstance(t, BaseTool) for t in tools)
    assert [t.name for t in tools] == ["check_stock", "price_for"]


def test_a_tool_takes_its_description_from_the_docstring():
    stock, price = make_tools()
    assert stock.description == check_stock.__doc__
    assert price.description == price_for.__doc__


def test_check_stock_has_the_schema_inferred_from_its_type_hints():
    stock, _ = make_tools()
    assert list(stock.args) == ["sku"]
    assert stock.args["sku"]["type"] == "string"


def test_price_for_uses_the_price_args_schema():
    _, price = make_tools()
    assert price.args_schema is PriceArgs
    assert price.args["quantity"]["minimum"] == 1
    assert price.args["quantity"]["maximum"] == 100
    assert price.args["sku"]["description"] == PriceArgs.model_fields["sku"].description


def test_invoking_a_tool_with_its_arguments_returns_the_plain_result():
    stock, price = make_tools()
    assert stock.invoke({"sku": "MUG-01"}) == 12
    assert price.invoke({"sku": "PEN-03", "quantity": 2}) == "£2.40"


def test_a_tool_checks_its_arguments_against_the_schema():
    _, price = make_tools()
    with pytest.raises(ValidationError, match="quantity"):
        price.invoke({"sku": "MUG-01", "quantity": 0})


def test_describe_tools_writes_one_line_per_tool():
    assert describe_tools(make_tools()) == [
        f"check_stock(sku): {check_stock.__doc__}",
        f"price_for(sku, quantity): {price_for.__doc__}",
    ]


def test_describe_tools_handles_any_tool_and_an_empty_list():
    @tool
    def ping() -> str:
        """Say pong."""
        return "pong"

    assert describe_tools([ping]) == ["ping(): Say pong."]
    assert describe_tools([]) == []


# --- make_tool_model ---


def test_make_tool_model_binds_the_tools_by_name():
    model = scripted("ok")
    make_tool_model(model, make_tools())
    assert model.bindings == [{"tool_names": ["check_stock", "price_for"], "tool_choice": None}]


def test_make_tool_model_returns_a_model_that_can_answer_with_tool_calls():
    model = scripted(tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="abc"))
    reply = make_tool_model(model, make_tools()).invoke("How many mugs?")
    assert [(c["name"], c["args"], c["id"]) for c in reply.tool_calls] == [("check_stock", {"sku": "MUG-01"}, "abc")]


def test_the_tools_convert_to_the_schemas_of_a_real_provider_class():
    bound = make_tool_model(ChatOllama(model=MODEL_NAME), make_tools())
    sent = bound.kwargs["tools"]
    assert [t["function"]["name"] for t in sent] == ["check_stock", "price_for"]
    assert sent[1]["function"]["parameters"]["required"] == ["sku", "quantity"]


# --- run_tool_call ---


def test_run_tool_call_returns_a_tool_message_with_the_calls_id():
    message = run_tool_call(by_name(), call("check_stock", {"sku": "MUG-01"}, "call_77"))
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call_77"
    assert message.content == "12"
    assert message.name == "check_stock"
    assert message.status == "success"


def test_run_tool_call_runs_the_tool_with_the_arguments_of_the_call():
    message = run_tool_call(by_name(), call("price_for", {"sku": "MUG-01", "quantity": 3}))
    assert message.content == "£25.50"


def test_run_tool_call_turns_an_error_in_the_tool_into_an_error_message():
    message = run_tool_call(by_name(), call("check_stock", {"sku": "NOPE"}, "call_9"))
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == "call_9"
    assert message.name == "check_stock"
    assert message.content.startswith("Error:")
    assert "Unknown SKU 'NOPE'" in message.content


@pytest.mark.parametrize("quantity", [0, 101, "many"])
def test_run_tool_call_turns_invalid_arguments_into_an_error_message(quantity):
    message = run_tool_call(by_name(), call("price_for", {"sku": "MUG-01", "quantity": quantity}, "call_3"))
    assert message.status == "error"
    assert message.tool_call_id == "call_3"
    assert "quantity" in message.content


def test_run_tool_call_turns_missing_arguments_into_an_error_message():
    message = run_tool_call(by_name(), call("price_for", {"sku": "MUG-01"}))
    assert message.status == "error"
    assert "quantity" in message.content


@pytest.mark.parametrize("error", [RuntimeError("disk full"), KeyError("missing")])
def test_run_tool_call_turns_any_exception_from_the_tool_into_an_error_message(error):
    @tool
    def broken(word: str) -> str:
        """Always fails."""
        raise error

    message = run_tool_call(by_name([broken]), call("broken", {"word": "x"}, "call_6"))
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == "call_6"
    assert message.name == "broken"
    assert message.content.startswith("Error:")
    assert str(error) in message.content


def test_run_tool_call_answers_a_tool_that_does_not_exist_and_lists_the_real_ones():
    message = run_tool_call(by_name(), call("refund_order", {"order": "A1"}, "call_5"))
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    assert message.tool_call_id == "call_5"
    assert message.name == "refund_order"
    assert message.content.startswith("Unknown tool 'refund_order'.")
    assert "check_stock, price_for" in message.content


# --- run_tool_loop ---


def test_the_loop_returns_the_whole_conversation_when_the_model_uses_one_tool():
    model = scripted(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="call_a"),
        "There are 12 mugs in stock.",
    )
    messages = run_tool_loop(model, make_tools(), "How many MUG-01 are in stock?")
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].content == "How many MUG-01 are in stock?"
    assert messages[2].tool_calls[0]["id"] == "call_a"
    assert messages[3].tool_call_id == "call_a"
    assert messages[3].content == "12"
    assert messages[-1].text == "There are 12 mugs in stock."
    assert len(model.calls) == 2


def test_the_model_sees_the_tool_result_in_its_next_call():
    model = scripted(tool_call_message("check_stock", {"sku": "MUG-01"}), "12 mugs.")
    run_tool_loop(model, make_tools(), "How many mugs?")
    first, second = model.calls
    assert [m.type for m in first] == ["system", "human"]
    assert [m.type for m in second] == ["system", "human", "ai", "tool"]
    assert second[-1].content == "12"
    assert second[-2].tool_calls[0]["name"] == "check_stock"


def test_the_loop_returns_at_once_when_the_model_needs_no_tool():
    model = scripted("Hello! How can I help?")
    messages = run_tool_loop(model, make_tools(), "Hello")
    assert [m.type for m in messages] == ["system", "human", "ai"]
    assert len(model.calls) == 1


def test_the_loop_binds_the_tools_it_is_given_once():
    model = scripted(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c1"),
        tool_call_message("price_for", {"sku": "MUG-01", "quantity": 2}, call_id="c2"),
        "Done.",
    )
    run_tool_loop(model, make_tools(), "Stock and price?")
    assert model.bindings == [{"tool_names": ["check_stock", "price_for"], "tool_choice": None}]


def test_every_model_call_in_the_loop_goes_through_the_model_with_the_tools_bound():
    model = RecordingModel(replies=[tool_call_message("check_stock", {"sku": "MUG-01"}), "12 mugs."])
    run_tool_loop(model, make_tools(), "How many mugs?")
    assert model.tools_seen == [["check_stock", "price_for"], ["check_stock", "price_for"]]


def test_the_loop_runs_the_tools_that_are_passed_in():
    seen = []

    @tool
    def ping(word: str) -> str:
        """Say the word back."""
        seen.append(word)
        return f"pong {word}"

    model = scripted(tool_call_message("ping", {"word": "hi"}, call_id="p1"), "pong, it said.")
    messages = run_tool_loop(model, [ping], "Ping hi")
    assert seen == ["hi"]
    assert messages[3].content == "pong hi"
    assert model.bindings[0]["tool_names"] == ["ping"]


def test_the_loop_goes_on_while_the_model_keeps_asking_for_tools():
    model = scripted(
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="c1"),
        tool_call_message("price_for", {"sku": "MUG-01", "quantity": 3}, call_id="c2"),
        "12 in stock; 3 cost £25.50.",
    )
    messages = run_tool_loop(model, make_tools(), "Stock and the price of 3?")
    assert [m.type for m in messages] == ["system", "human", "ai", "tool", "ai", "tool", "ai"]
    assert [m.content for m in messages if m.type == "tool"] == ["12", "£25.50"]
    assert len(model.calls) == 3


def test_the_loop_answers_every_tool_call_of_one_reply_in_order():
    both = AIMessage(
        content="",
        tool_calls=[
            call("check_stock", {"sku": "MUG-01"}, "call_x"),
            call("check_stock", {"sku": "TEA-02"}, "call_y"),
        ],
    )
    model = scripted(both, "12 mugs and no tea.")
    messages = run_tool_loop(model, make_tools(), "Mugs and tea?")
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [("call_x", "12"), ("call_y", "0")]
    assert [m.type for m in messages] == ["system", "human", "ai", "tool", "tool", "ai"]
    assert len(model.calls) == 2


def test_the_loop_survives_a_tool_error_and_the_model_can_correct_itself():
    model = scripted(
        tool_call_message("check_stock", {"sku": "MUG-1"}, call_id="bad"),
        tool_call_message("check_stock", {"sku": "MUG-01"}, call_id="good"),
        "12 mugs.",
    )
    messages = run_tool_loop(model, make_tools(), "How many mugs?")
    first_result, second_result = [m for m in messages if isinstance(m, ToolMessage)]
    assert (first_result.status, first_result.tool_call_id) == ("error", "bad")
    assert "Unknown SKU 'MUG-1'" in first_result.content
    assert (second_result.status, second_result.tool_call_id, second_result.content) == ("success", "good", "12")
    assert "Unknown SKU 'MUG-1'" in model.calls[1][-1].content
    assert messages[-1].text == "12 mugs."


def test_the_loop_survives_a_call_to_a_tool_that_does_not_exist():
    model = scripted(tool_call_message("refund_order", {}, call_id="r1"), "I cannot refund orders.")
    messages = run_tool_loop(model, make_tools(), "Refund my order")
    assert messages[3].status == "error"
    assert messages[3].tool_call_id == "r1"
    assert messages[-1].text == "I cannot refund orders."


def test_the_loop_stops_with_a_tool_loop_error_after_max_steps():
    model = scripted(*[tool_call_message("check_stock", {"sku": "MUG-01"}, call_id=f"c{i}") for i in range(6)])
    with pytest.raises(ToolLoopError, match="2 steps"):
        run_tool_loop(model, make_tools(), "Keep checking.", max_steps=2)
    assert len(model.calls) == 2


def test_the_loop_allows_four_steps_by_default():
    model = scripted(*[tool_call_message("check_stock", {"sku": "MUG-01"}, call_id=f"c{i}") for i in range(8)])
    with pytest.raises(ToolLoopError):
        run_tool_loop(model, make_tools(), "Keep checking.")
    assert len(model.calls) == 4


def test_the_last_allowed_step_may_be_the_final_answer():
    model = scripted(tool_call_message("check_stock", {"sku": "MUG-01"}), "12 mugs.")
    messages = run_tool_loop(model, make_tools(), "How many mugs?", max_steps=2)
    assert messages[-1].text == "12 mugs."


def test_the_loop_strips_the_question():
    model = scripted("Hi.")
    messages = run_tool_loop(model, make_tools(), "  Hello there  \n")
    assert messages[1].content == "Hello there"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_the_loop_rejects_a_blank_question_without_calling_the_model(blank):
    model = scripted("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        run_tool_loop(model, make_tools(), blank)
    assert model.calls == []
    assert model.bindings == []
