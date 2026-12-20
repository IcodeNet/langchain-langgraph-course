"""Tests for lesson 1. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import scripted
from langchain_ollama import ChatOllama

from main import MODEL_NAME, SYSTEM_PROMPT, ask, make_model


def test_make_model_returns_an_ollama_chat_model():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME


def test_make_model_uses_the_name_it_is_given():
    assert make_model("qwen3:4b").model == "qwen3:4b"


def test_make_model_sets_the_temperature_to_zero():
    assert make_model().temperature == 0


def test_ask_returns_the_text_of_the_reply():
    model = scripted("Because of Rayleigh scattering.")
    assert ask(model, "Why is the sky blue?") == "Because of Rayleigh scattering."


def test_ask_sends_the_system_prompt_then_the_question():
    model = scripted("ok")
    ask(model, "  What is a token?  ")
    (sent,) = model.calls
    assert [message.type for message in sent] == ["system", "human"]
    assert sent[0].content == SYSTEM_PROMPT
    assert sent[1].content == "What is a token?"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_ask_rejects_a_blank_question_without_calling_the_model(blank):
    model = scripted("never used")
    with pytest.raises(ValueError, match="The question must not be empty."):
        ask(model, blank)
    assert model.calls == []
