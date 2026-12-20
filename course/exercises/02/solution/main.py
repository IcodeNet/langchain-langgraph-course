"""Lesson 2: messages, prompts and streaming.

Run it with a model server running: `python main.py "Why is the sky blue?"`.
"""

import sys
from collections.abc import Iterator

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"

# A prompt template is a conversation with blanks. `{persona}`, `{max_sentences}` and `{question}` are variables:
# `format_messages` fills them in and returns a list of messages.
PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {persona}. Answer in at most {max_sentences} sentences."),
        ("human", "{question}"),
    ]
)


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer, with the temperature set to 0."""
    return init_chat_model(f"ollama:{name}", temperature=0)


def build_messages(question: str, persona: str = "patient tutor", max_sentences: int = 2) -> list[BaseMessage]:
    """Fill `PROMPT` and return its messages: a system message, then a human message.

    The question is stripped of spaces around it. A blank question raises
    `ValueError("The question must not be empty.")`.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    return PROMPT.format_messages(persona=persona, max_sentences=max_sentences, question=question)


def stream_answer(model: BaseChatModel, question: str, persona: str = "patient tutor", max_sentences: int = 2) -> Iterator[str]:
    """Yield the model's answer piece by piece.

    Build the messages with `build_messages`, call `model.stream(...)` and yield the text of each chunk.
    A chunk with no text (the last one of a streamed reply is often empty) is skipped.
    """
    for chunk in model.stream(build_messages(question, persona, max_sentences)):
        if chunk.text:
            yield chunk.text


def answer(model: BaseChatModel, question: str, persona: str = "patient tutor", max_sentences: int = 2) -> str:
    """Return the whole answer: the pieces from `stream_answer`, joined together."""
    return "".join(stream_answer(model, question, persona, max_sentences))


def main() -> None:
    question = " ".join(sys.argv[1:]) or "In one sentence, what is streaming?"
    for piece in stream_answer(make_model(), question):
        print(piece, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
