"""The fake chat model keeps its promises: replies in order, recorded calls, streaming and tool calling."""

import pytest
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from fakes import ScriptedChatModel, scripted, tool_call_message


def test_returns_the_scripted_replies_in_order_and_records_the_calls():
    model = scripted("one", "two")
    assert model.invoke("first").content == "one"
    assert model.invoke("second").content == "two"
    assert [call[-1].content for call in model.calls] == ["first", "second"]


def test_fails_loudly_when_the_script_runs_out():
    model = scripted("only one")
    model.invoke("a")
    with pytest.raises(AssertionError, match="1 replies but was called 2 times"):
        model.invoke("b")


def test_streams_a_reply_word_by_word():
    chunks = [chunk.content for chunk in scripted("the quick brown fox").stream("go")]
    assert [c for c in chunks if c] == ["the ", "quick ", "brown ", "fox"]


def test_bind_tools_records_names_and_returns_a_usable_model():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    model = scripted("ok")
    bound = model.bind_tools([add])
    assert bound.bound_tool_names == ["add"]
    assert bound.invoke([HumanMessage("hi")]).content == "ok"


def test_bind_tools_returns_a_copy_and_leaves_the_original_unchanged():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    model = scripted("ok")
    with_add = model.bind_tools([add])
    with_multiply = model.bind_tools([multiply])
    assert with_add is not model
    assert model.bound_tool_names == []
    assert with_add.bound_tool_names == ["add"]
    assert with_multiply.bound_tool_names == ["multiply"]


def test_bind_tools_records_tool_choice():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    model = scripted("ok")
    assert model.bind_tools([add]).bound_tool_choice is None
    assert model.bind_tools([add], tool_choice="add").bound_tool_choice == "add"
    assert model.bound_tool_choice is None


def test_a_bound_copy_shares_the_call_log_and_the_place_in_the_script():
    model = scripted("one", "two")
    bound = model.bind_tools([])
    assert bound.invoke("a").content == "one"
    assert model.invoke("b").content == "two"
    assert [call[-1].content for call in bound.calls] == ["a", "b"]


def test_drives_create_agent_through_a_tool_call():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    model = ScriptedChatModel(replies=[tool_call_message("add", {"a": 2, "b": 3}), "The sum is 5."])
    agent = create_agent(model, tools=[add])
    result = agent.invoke({"messages": [HumanMessage("What is 2 + 3?")]})
    assert result["messages"][-1].content == "The sum is 5."
    assert any(message.type == "tool" and message.content == "5" for message in result["messages"])
