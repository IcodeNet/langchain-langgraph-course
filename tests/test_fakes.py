"""The fake chat model keeps its promises: replies in order, recorded calls, streaming and tool calling."""

import pytest
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ValidationError

from fakes import BagOfWordsEmbeddings, ScriptedChatModel, scripted, tool_call_message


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


def test_bindings_records_every_bind_tools_call_on_the_model_and_its_copies():
    model = scripted("ok")
    first = model.bind_tools([], tool_choice="any")
    first.bind_tools([])
    assert [binding["tool_choice"] for binding in model.bindings] == ["any", None]
    assert first.bindings is model.bindings


def test_with_structured_output_returns_a_pydantic_object_from_a_scripted_tool_call():
    class Point(BaseModel):
        """A point on a grid."""

        x: int
        y: int

    model = scripted(tool_call_message("Point", {"x": 1, "y": 2}))
    assert model.with_structured_output(Point).invoke("Where?") == Point(x=1, y=2)
    assert model.bindings == [{"tool_names": ["Point"], "tool_choice": "any"}]


def test_with_structured_output_raises_a_validation_error_for_bad_arguments():
    class Point(BaseModel):
        """A point on a grid."""

        x: int
        y: int

    model = scripted(tool_call_message("Point", {"x": "left", "y": 2}))
    with pytest.raises(ValidationError):
        model.with_structured_output(Point).invoke("Where?")


def test_with_structured_output_returns_none_when_the_reply_has_no_tool_call():
    class Point(BaseModel):
        """A point on a grid."""

        x: int
        y: int

    assert scripted("It is over there.").with_structured_output(Point).invoke("Where?") is None


def test_bag_of_words_gives_the_same_vector_every_time_and_counts_words():
    embeddings = BagOfWordsEmbeddings(size=64)
    first = embeddings.embed_query("delivery delivery refund")
    assert first == embeddings.embed_query("delivery delivery refund")
    assert len(first) == 64
    assert sorted(value for value in first if value) == [1.0, 2.0]


def test_bag_of_words_drops_stopwords_and_trims_endings():
    assert BagOfWordsEmbeddings.words("How do I return the items?") == ["return", "item"]
    assert BagOfWordsEmbeddings.words("Returned, returning and returns") == ["return", "return", "return"]
    assert BagOfWordsEmbeddings.words("glass") == ["glass"]
    assert BagOfWordsEmbeddings.words("is") == []
    assert BagOfWordsEmbeddings.words("bed") == ["bed"]


def test_bag_of_words_texts_that_share_words_are_closer_than_texts_that_do_not():
    embeddings = BagOfWordsEmbeddings()
    question, near, far = embeddings.embed_documents(["refund policy", "refund within thirty days", "opening hours"])

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(question, near) > 0
    assert dot(question, far) == 0


def test_bag_of_words_records_what_it_embedded_and_rejects_a_zero_size():
    embeddings = BagOfWordsEmbeddings()
    embeddings.embed_documents(["a one", "b two"])
    embeddings.embed_query("question")
    assert embeddings.document_batches == [["a one", "b two"]]
    assert embeddings.queries == ["question"]
    with pytest.raises(ValueError, match="size must be at least 1"):
        BagOfWordsEmbeddings(size=0)


def test_bag_of_words_gives_a_text_with_no_topic_words_a_non_zero_vector_that_matches_nothing():
    embeddings = BagOfWordsEmbeddings(size=64)
    empty = embeddings.embed_query("Is it?")
    assert len(empty) == 64
    assert any(empty)
    assert empty == embeddings.embed_query("the")
    assert embeddings.embed_query("") == empty
    assert BagOfWordsEmbeddings(size=1).embed_query("is") == [1.0]
    other = embeddings.embed_query("refund policy")
    assert sum(x * y for x, y in zip(empty, other, strict=True)) == 0


def test_bag_of_words_can_search_a_store_with_a_question_of_only_stopwords():
    from langchain_core.vectorstores import InMemoryVectorStore

    store = InMemoryVectorStore(BagOfWordsEmbeddings())
    store.add_texts(["refund policy"])
    (_, score), = store.similarity_search_with_score("Is it?", k=1)
    assert score == 0.0
