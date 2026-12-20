"""Lesson 3: structured output.

Run it with a model server running: `python main.py "I was charged twice this month and need a refund today."`.
"""

import sys
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"


class Ticket(BaseModel):
    """A support ticket: the customer's message sorted into a category and a priority, with a short summary."""

    category: Literal["billing", "technical", "account", "other"] = Field(description="The kind of problem.")
    priority: Literal["low", "medium", "high"] = Field(description="How urgent it is for the customer.")
    summary: str = Field(min_length=1, max_length=80, description="One short sentence that says what the customer needs.")


class TicketError(Exception):
    """Raised when the model never produces a valid ticket."""


PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You sort customer messages for a support team. Read the message and fill in the ticket."),
        ("human", "{text}"),
    ]
)

# The note added to the conversation after a failed attempt. `{problem}` is replaced with what went wrong.
RETRY_NOTE = "That answer was not a valid ticket: {problem} Try again and follow the ticket's fields exactly."


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


def build_messages(text: str) -> list[BaseMessage]:
    """Fill `PROMPT` with the customer's text (stripped of spaces around it) and return its messages.

    A blank text raises `ValueError("The ticket text must not be empty.")`.
    """
    raise NotImplementedError("Not implemented: build_messages")


def make_extractor(model: BaseChatModel) -> Runnable:
    """Return `model` wrapped so that it answers with a `Ticket` object, using `with_structured_output`."""
    raise NotImplementedError("Not implemented: make_extractor")


def extract_ticket(model: BaseChatModel, text: str, max_attempts: int = 2) -> Ticket:
    """Turn a customer's text into a `Ticket`, trying up to `max_attempts` times.

    Build the messages and the extractor, then call the extractor. An attempt fails when the call raises a
    `ValueError` (a Pydantic `ValidationError` and LangChain's `OutputParserException` both are one) or when
    it returns `None` (the model did not use the schema). After a failed attempt, add a human message made
    from `RETRY_NOTE` to the conversation, so the model sees what went wrong, and try again.
    After the last failed attempt, raise `TicketError`. Any other error is not caught.
    """
    raise NotImplementedError("Not implemented: extract_ticket")


def format_ticket(ticket: Ticket) -> str:
    """One line for a screen: `[HIGH] billing: Charged twice this month.` (the priority in capitals)."""
    raise NotImplementedError("Not implemented: format_ticket")


def main() -> None:
    text = " ".join(sys.argv[1:]) or "I was charged twice this month and I need a refund today."
    print(format_ticket(extract_ticket(make_model(), text)))


if __name__ == "__main__":
    main()
