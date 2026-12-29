from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from app.schemas import ChatRequest

FinishReason = Literal["stop", "length", "content_filter"]


class ProviderError(Exception):
    """Any failure while calling a provider."""


class RetryableError(ProviderError):
    """Might work on another try: timeout, connection error, 429 or 5xx."""


class FatalError(ProviderError):
    """Will fail the same way again, such as a bad request or a wrong key."""


@dataclass(frozen=True)
class Completion:
    content: str
    finish_reason: FinishReason
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class StreamChunk:
    """A piece of text, or the final chunk, which has the finish reason and token counts."""

    content: str = ""
    finish_reason: FinishReason | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def check_status(provider: str, status: int, body: str) -> None:
    if status == 429 or status >= 500:
        raise RetryableError(f"{provider} returned {status}: {body}")
    if status != 200:
        raise FatalError(f"{provider} returned {status}: {body}")


class Provider(ABC):
    @abstractmethod
    async def complete(self, request: ChatRequest, model: str) -> Completion:
        """Send the chat to the provider and return its whole answer."""

    @abstractmethod
    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        """Send the chat and yield the answer in pieces, ending with one final chunk."""


# This file creates a consistent contract: every provider receives the same request and
# returns the same response format, while provider-specific failures are categorized as
# temporary or permanent.
