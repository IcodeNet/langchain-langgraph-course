"""Tests for lesson 3. They use a scripted fake model, so they need no Ollama and no API key."""

import pytest
from course_support.fakes import scripted, tool_call_message
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from main import (
    MODEL_NAME,
    PROMPT,
    RETRY_NOTE,
    Ticket,
    TicketError,
    build_messages,
    extract_ticket,
    format_ticket,
    make_extractor,
    make_model,
)

GOOD = {"category": "billing", "priority": "high", "summary": "Charged twice and wants a refund."}
BAD_CATEGORY = {"category": "shipping", "priority": "high", "summary": "Parcel is late."}
BAD_PRIORITY = {"category": "billing", "priority": "urgent", "summary": "Charged twice."}
EMPTY_SUMMARY = {"category": "billing", "priority": "low", "summary": ""}
TEXT = "I was charged twice this month and I need a refund today."


class StubModel:
    """A stand-in whose structured output raises the errors in `outcomes`, in order, and then a ticket."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def with_structured_output(self, schema):
        def run(messages):
            self.calls.append(list(messages))
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return RunnableLambda(run)


def test_make_model_returns_an_ollama_chat_model():
    model = make_model()
    assert isinstance(model, ChatOllama)
    assert model.model == MODEL_NAME
    assert model.temperature == 0


def test_the_ticket_schema_accepts_a_valid_ticket():
    ticket = Ticket(**GOOD)
    assert (ticket.category, ticket.priority) == ("billing", "high")


@pytest.mark.parametrize("bad", [BAD_CATEGORY, BAD_PRIORITY, EMPTY_SUMMARY, {**GOOD, "summary": "x" * 81}])
def test_the_ticket_schema_rejects_data_outside_its_rules(bad):
    with pytest.raises(ValidationError):
        Ticket(**bad)


def test_the_ticket_schema_requires_every_field():
    with pytest.raises(ValidationError):
        Ticket(category="billing", priority="low")


def test_the_prompt_template_has_one_variable():
    assert PROMPT.input_variables == ["text"]


def test_build_messages_returns_a_system_message_then_a_human_message():
    messages = build_messages(TEXT)
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage]
    assert messages[1].content == TEXT


def test_build_messages_strips_spaces_around_the_text():
    assert build_messages("  Help!  \n")[1].content == "Help!"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_build_messages_rejects_a_blank_text(blank):
    with pytest.raises(ValueError, match="The ticket text must not be empty."):
        build_messages(blank)


def test_make_extractor_binds_the_ticket_schema_to_the_model():
    model = scripted(tool_call_message("Ticket", GOOD))
    make_extractor(model)
    assert model.bindings == [{"tool_names": ["Ticket"], "tool_choice": "any"}]


def test_make_extractor_returns_a_ticket_object_and_not_a_dict():
    extractor = make_extractor(scripted(tool_call_message("Ticket", GOOD)))
    ticket = extractor.invoke("Charged twice.")
    assert isinstance(ticket, Ticket)
    assert ticket == Ticket(**GOOD)


def test_extract_ticket_returns_the_ticket_and_calls_the_model_once():
    model = scripted(tool_call_message("Ticket", GOOD))
    assert extract_ticket(model, TEXT) == Ticket(**GOOD)
    assert len(model.calls) == 1


def test_extract_ticket_sends_exactly_the_built_messages():
    model = scripted(tool_call_message("Ticket", GOOD))
    extract_ticket(model, f"  {TEXT}  ")
    (sent,) = model.calls
    assert [message.type for message in sent] == ["system", "human"]
    assert sent[1].content == TEXT


def test_extract_ticket_rejects_a_blank_text_without_calling_the_model():
    model = scripted(tool_call_message("Ticket", GOOD))
    with pytest.raises(ValueError, match="The ticket text must not be empty."):
        extract_ticket(model, "  ")
    assert model.calls == []


@pytest.mark.parametrize("bad", [BAD_CATEGORY, BAD_PRIORITY, EMPTY_SUMMARY])
def test_extract_ticket_tries_again_after_an_answer_that_fails_validation(bad):
    model = scripted(tool_call_message("Ticket", bad), tool_call_message("Ticket", GOOD))
    assert extract_ticket(model, TEXT) == Ticket(**GOOD)
    assert len(model.calls) == 2


def test_extract_ticket_tells_the_model_what_went_wrong_before_it_tries_again():
    model = scripted(tool_call_message("Ticket", BAD_CATEGORY), tool_call_message("Ticket", GOOD))
    extract_ticket(model, TEXT)
    first, second = model.calls
    assert second[: len(first)] == first
    assert len(second) == len(first) + 1
    note = second[-1]
    assert note.type == "human"
    assert note.content.startswith(RETRY_NOTE.split("{problem}")[0])
    assert "category" in note.content


def test_extract_ticket_tries_again_when_the_model_does_not_use_the_schema():
    model = scripted("Sure! It is a billing problem.", tool_call_message("Ticket", GOOD))
    assert extract_ticket(model, TEXT) == Ticket(**GOOD)
    assert len(model.calls) == 2


def test_extract_ticket_tries_again_after_an_output_parser_exception():
    model = StubModel(OutputParserException("Invalid json output."), Ticket(**GOOD))
    assert extract_ticket(model, TEXT) == Ticket(**GOOD)
    assert "Invalid json output." in model.calls[1][-1].content


def test_extract_ticket_gives_up_after_max_attempts_with_a_ticket_error():
    model = scripted(*[tool_call_message("Ticket", BAD_CATEGORY)] * 3)
    with pytest.raises(TicketError, match="No valid ticket after 3 attempts"):
        extract_ticket(model, TEXT, max_attempts=3)
    assert len(model.calls) == 3


def test_extract_ticket_keeps_the_validation_error_as_the_cause():
    model = scripted(tool_call_message("Ticket", BAD_CATEGORY), tool_call_message("Ticket", BAD_CATEGORY))
    with pytest.raises(TicketError) as raised:
        extract_ticket(model, TEXT)
    assert isinstance(raised.value.__cause__, ValidationError)


def test_extract_ticket_with_one_attempt_does_not_try_again():
    model = scripted(tool_call_message("Ticket", BAD_CATEGORY), tool_call_message("Ticket", GOOD))
    with pytest.raises(TicketError):
        extract_ticket(model, TEXT, max_attempts=1)
    assert len(model.calls) == 1


def test_extract_ticket_does_not_hide_errors_that_are_not_about_validation():
    # The script holds one bad reply and no more, so the second call raises AssertionError. That is a bug in
    # the test setup or the program, not a bad model answer, and it must reach the caller.
    model = scripted(tool_call_message("Ticket", BAD_CATEGORY))
    with pytest.raises(AssertionError):
        extract_ticket(model, TEXT, max_attempts=2)


def test_format_ticket_writes_one_line():
    assert format_ticket(Ticket(**GOOD)) == "[HIGH] billing: Charged twice and wants a refund."
    assert format_ticket(Ticket(category="other", priority="low", summary="Says hello.")) == "[LOW] other: Says hello."
