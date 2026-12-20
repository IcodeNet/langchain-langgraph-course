"""A scripted fake chat model for tests.

A real chat model needs a running model server or a paid API key, and its answers change from run to run. A test
needs the opposite: the same answer every time, with no network. `ScriptedChatModel` returns the replies you give it,
in order, and records what it was asked.

LangChain ships `GenericFakeChatModel` and `FakeMessagesListChatModel`, but neither implements `bind_tools`, which
`create_agent` and tool calling need (the base class raises `NotImplementedError`). This model does.
"""

from __future__ import annotations

import json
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

    `calls` holds the messages of every call, and `bound_tool_names` and `bound_tool_choice` the tool names and
    `tool_choice` of the model returned by `bind_tools`, so a test can check what the code sent. `bindings` lists
    every `bind_tools` call made on this model or any copy of it, with its tool names and `tool_choice`, so a test
    can see that `with_structured_output` bound the schema (it calls `bind_tools` itself).
    """

    replies: list[Reply] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    bound_tool_choice: Any = None
    bindings: list[dict[str, Any]] = Field(default_factory=list)
    # One shared cell, so a copy made by `bind_tools` carries on from the same place in the script.
    _position: list[int] = PrivateAttr(default_factory=lambda: [0])

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _next_reply(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        index = self._position[0]
        if index >= len(self.replies):
            raise AssertionError(f"ScriptedChatModel has {len(self.replies)} replies but was called {index + 1} times.")
        reply = self.replies[index]
        self._position[0] = index + 1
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
                    {"name": call["name"], "args": json.dumps(call["args"]), "id": call["id"], "index": i}
                    for i, call in enumerate(reply.tool_calls)
                ],
                chunk_position="last",
            )
        )

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None, **kwargs: Any) -> ScriptedChatModel:
        """Return a copy that records the tool names and `tool_choice`. The script decides whether a tool is called.

        The copy shares this model's place in the script, its call log and its `bindings` list, so a test reads `calls` from either model
        and an agent that binds the tools on every turn still moves through the script. Binding never changes the
        model it is called on, so two bindings do not overwrite each other's tool names.
        """
        names: list[str] = []
        for tool in tools:
            if isinstance(tool, dict):
                names.append(str(tool.get("name") or tool.get("function", {}).get("name", "")))
            else:
                names.append(getattr(tool, "name", getattr(tool, "__name__", str(tool))))
        self.bindings.append({"tool_names": names, "tool_choice": tool_choice})
        return self.model_copy(update={"bound_tool_names": names, "bound_tool_choice": tool_choice})


def scripted(*replies: Reply) -> ScriptedChatModel:
    """A `ScriptedChatModel` that returns `replies` in order.

    >>> scripted("Hello!").invoke("Hi").content
    'Hello!'
    """
    return ScriptedChatModel(replies=list(replies))
