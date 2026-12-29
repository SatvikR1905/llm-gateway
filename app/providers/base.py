from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from app.schemas import ChatRequest


class ProviderError(Exception):
    """Any failure while calling a provider."""


class RetryableError(ProviderError):
    """Might work on another try: timeout, connection error, 429 or 5xx."""


class FatalError(ProviderError):
    """Will fail the same way again, such as a bad request or a wrong key."""


@dataclass(frozen=True)
class Completion:
    content: str
    finish_reason: Literal["stop", "length"]
    input_tokens: int
    output_tokens: int


class Provider(ABC):
    @abstractmethod
    async def complete(self, request: ChatRequest, model: str) -> Completion:
        """Send the chat to the provider and return its whole answer."""


# In simple terms, this file creates a consistent contract: every provider receives the same request and returns the same response format, while provider-specific failures are categorized as temporary or permanent.
