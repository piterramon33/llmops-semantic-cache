"""Step 04 (miss path) - call Claude and report token usage so the cache can price it."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    # False when the text should not be reused even though the turn ended normally: on a stream,
    # a refusal partway through keeps the text already sent and a fallback model continues it,
    # so the answer is part one model's declined attempt and part another's.
    cacheable: bool = True


class LLMClient(Protocol):
    model: str

    async def complete(self, system: str | None, messages: list[dict]) -> LLMResult: ...

    # Optional. Yields text as it is written, then one LLMResult. Clients without it still work
    # with stream: true; the answer then arrives in one piece.
    # def stream(self, system: str | None, messages: list[dict]) -> AsyncIterator[str | LLMResult]: ...


class ClaudeClient:
    """Thin wrapper over the Anthropic Messages API.

    Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login` profile).
    Server-side refusal fallbacks are on, so a request a safety classifier declines is re-run on
    a fallback model inside the same call instead of failing outright.
    """

    def __init__(self, model: str, effort: str, max_tokens: int, client=None) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            # Imported only when it's needed: tests pass a fake and skip the SDK import (it's slow).
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic()
        self._client = client

    def _request(self, system: str | None, messages: list[dict]) -> dict:
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "output_config": {"effort": self.effort},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        return kwargs

    async def complete(self, system: str | None, messages: list[dict]) -> LLMResult:
        response = await self._client.beta.messages.create(**self._request(system, messages))
        # Without streaming, a refusal partway through leaves the declined text out of the response,
        # so whatever text is here is a clean answer.
        return _result(response, cacheable=True)

    async def stream(self, system: str | None, messages: list[dict]) -> AsyncIterator[str | LLMResult]:
        """Yield the answer's text as Claude writes it, then the LLMResult for the whole message.

        Closing the generator early (the client went away) closes the HTTP stream with it.
        """
        async with self._client.beta.messages.stream(**self._request(system, messages)) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
        yield _result(final, cacheable=not _fell_back_after_text(final.content))


def _fell_back_after_text(content) -> bool:
    """True when a fallback block follows text: a refusal partway through, with the partial kept.

    A fallback before any output comes first in the content and leaves a clean answer.
    """
    seen_text = False
    for block in content:
        if block.type == "text":
            seen_text = True
        elif block.type == "fallback" and seen_text:
            return True
    return False


def _result(response, cacheable: bool) -> LLMResult:
    text = "".join(block.text for block in response.content if block.type == "text")
    usage = response.usage
    return LLMResult(
        text=text,
        model=response.model,
        stop_reason=response.stop_reason,
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cacheable=cacheable,
    )
