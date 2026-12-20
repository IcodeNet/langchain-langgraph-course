"""Tests for lesson 2. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import ScriptedChatModel, scripted
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from main import MODEL_NAME, PROMPT, answer, build_messages, make_model, stream_answer


class StreamOnlyModel(ScriptedChatModel):
    """A fake that can only stream: a call to `invoke` fails, so code that skips `stream` is caught."""

    def _generate(self, *args, **kwargs):
        raise AssertionError("This model can only stream. Call model.stream, not model.invoke.")


def test_make_model_returns_an_ollama_chat_model():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME
    assert model.temperature == 0


def test_the_prompt_template_has_three_variables():
    assert sorted(PROMPT.input_variables) == ["max_sentences", "persona", "question"]


def test_build_messages_returns_a_system_message_then_a_human_message():
    messages = build_messages("What is a token?")
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]


def test_build_messages_fills_the_variables_with_the_defaults():
    system, human = build_messages("What is a token?")
    assert system.content == "You are a patient tutor. Answer in at most 2 sentences."
    assert human.content == "What is a token?"


def test_build_messages_uses_the_persona_and_the_sentence_limit_it_is_given():
    system, _ = build_messages("Why?", persona="pirate", max_sentences=3)
    assert system.content == "You are a pirate. Answer in at most 3 sentences."


def test_build_messages_strips_spaces_around_the_question():
    _, human = build_messages("  What is a token?  \n")
    assert human.content == "What is a token?"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_build_messages_rejects_a_blank_question(blank):
    with pytest.raises(ValueError, match="The question must not be empty."):
        build_messages(blank)


def test_stream_answer_sends_exactly_the_built_messages():
    model = scripted("A token is a piece of text.")
    list(stream_answer(model, "What is a token?", persona="pirate", max_sentences=3))
    (sent,) = model.calls
    assert [message.type for message in sent] == ["system", "human"]
    assert sent[0].content == "You are a pirate. Answer in at most 3 sentences."
    assert sent[1].content == "What is a token?"


def test_stream_answer_yields_more_than_one_piece():
    pieces = list(stream_answer(scripted("A token is a piece of text."), "What is a token?"))
    assert len(pieces) > 1


def test_stream_answer_pieces_join_up_to_the_full_answer():
    pieces = list(stream_answer(scripted("A token is a piece of text."), "What is a token?"))
    assert "".join(pieces) == "A token is a piece of text."


def test_stream_answer_skips_empty_pieces():
    pieces = list(stream_answer(scripted("one two three"), "Count."))
    assert pieces == ["one ", "two ", "three"]


def test_stream_answer_rejects_a_blank_question_without_calling_the_model():
    model = scripted("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        list(stream_answer(model, "  "))
    assert model.calls == []


def test_answer_returns_the_whole_reply_as_one_string():
    model = scripted("A token is a piece of text.")
    assert answer(model, "What is a token?") == "A token is a piece of text."
    assert len(model.calls) == 1


def test_answer_streams_the_reply_through_stream_answer():
    model = StreamOnlyModel(replies=["A token is a piece of text."])
    assert answer(model, "What is a token?") == "A token is a piece of text."
    assert len(model.calls) == 1


def test_answer_uses_the_pieces_that_stream_answer_yields(monkeypatch):
    import main

    monkeypatch.setattr(main, "stream_answer", lambda *args, **kwargs: iter(["one ", "two"]))
    assert main.answer(scripted("unused"), "Count.") == "one two"
