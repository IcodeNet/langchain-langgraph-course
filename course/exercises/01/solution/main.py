"""Lesson 1: set-up and the first model call.

Run it with a model server running: `python main.py "Why is the sky blue?"`.
"""

import sys

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

# A small model from the Ollama library. Ollama downloads it once with `ollama pull llama3.2`.
MODEL_NAME = "llama3.2"
SYSTEM_PROMPT = "You are a concise assistant. Answer in one or two sentences."


def make_model(name: str = MODEL_NAME) -> BaseChatModel:
    """Return a chat model that talks to Ollama on this computer.

    Use `init_chat_model` with the "ollama:" prefix, and set the temperature to 0 so the same question
    gets (nearly) the same answer each time.
    """
    return init_chat_model(f"ollama:{name}", temperature=0)


def ask(model: BaseChatModel, question: str) -> str:
    """Send one question to the model and return the text of its reply.

    The model receives two messages: the system prompt, then the question as a human message. A blank
    question raises `ValueError("The question must not be empty.")` before the model is called.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question must not be empty.")
    reply = model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(question)])
    return reply.text


def main() -> None:
    question = " ".join(sys.argv[1:]) or "In one sentence, what is a chat model?"
    print(ask(make_model(), question))


if __name__ == "__main__":
    main()
