"""Step 04 (miss path) - call Claude and report token usage so the cache can price it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    model: str

    async def complete(self, system: str | None, messages: list[dict]) -> LLMResult: ...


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

    async def complete(self, system: str | None, messages: list[dict]) -> LLMResult:
        kwargs = {}
        if system:
            kwargs["system"] = system
        response = await self._client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kwargs,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return LLMResult(
            text=text,
            model=response.model,
            stop_reason=response.stop_reason,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
        )
