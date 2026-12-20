"""A scripted fake chat model for tests.

A real chat model needs a running model server or a paid API key, and its answers change from run to run. A test
needs the opposite: the same answer every time, with no network. `ScriptedChatModel` returns the replies you give it,
in order, and records what it was asked.

LangChain ships `GenericFakeChatModel` and `FakeMessagesListChatModel`, but neither implements `bind_tools`, which
`create_agent` and tool calling need (the base class raises `NotImplementedError`). This model does.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, PrivateAttr

Reply = str | AIMessage


def tool_call_message(name: str, args: dict[str, Any] | None = None, *, call_id: str | None = None) -> AIMessage:
    """An AI message that asks to run one tool, as a real model's tool call does.

    >>> tool_call_message("add", {"a": 1, "b": 2}).tool_calls[0]["name"]
    'add'
    """
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args or {}, "id": call_id or f"call_{name}", "type": "tool_call"}],
    )


class ScriptedChatModel(BaseChatModel):
    """A chat model that replays a fixed script.

    Each call to the model returns the next item of `replies`. A string becomes an AI message with that text; an
    `AIMessage` (for example from `tool_call_message`) is returned as it is. When the script runs out, the model
    raises `AssertionError`, so a test that makes more calls than it planned fails loudly.

    `calls` holds the messages of every call, and `bound_tool_names` the names of the tools last bound with
    `bind_tools`, so a test can check what the code sent.
    """

    replies: list[Reply] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    _next: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _next_reply(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        if self._next >= len(self.replies):
            raise AssertionError(
                f"ScriptedChatModel has {len(self.replies)} replies but was called {self._next + 1} times."
            )
        reply = self.replies[self._next]
        self._next += 1
        return reply if isinstance(reply, AIMessage) else AIMessage(content=reply)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_reply(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._next_reply(messages)
        text = reply.content if isinstance(reply.content, str) else ""
        words = text.split(" ") if text else []
        for index, word in enumerate(words):
            piece = word if index == len(words) - 1 else word + " "
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
        # The final chunk carries the tool calls, if any, so a streamed reply ends like a real one.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": call["name"], "args": _json(call["args"]), "id": call["id"], "index": i}
                    for i, call in enumerate(reply.tool_calls)
                ],
                chunk_position="last",
            )
        )

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:
        """Remember the tool names and return the same model. The script decides whether a tool is called."""
        names: list[str] = []
        for tool in tools:
            if isinstance(tool, dict):
                names.append(str(tool.get("name") or tool.get("function", {}).get("name", "")))
            else:
                names.append(getattr(tool, "name", getattr(tool, "__name__", str(tool))))
        self.bound_tool_names = names
        return self


def _json(value: Any) -> str:
    import json

    return json.dumps(value)


def scripted(*replies: Reply) -> ScriptedChatModel:
    """A `ScriptedChatModel` that returns `replies` in order.

    >>> scripted("Hello!").invoke("Hi").content
    'Hello!'
    """
    return ScriptedChatModel(replies=list(replies))
