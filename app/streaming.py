import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing

from app.providers.base import ProviderError, StreamChunk

logger = logging.getLogger(__name__)


def sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def openai_events(
    first: StreamChunk, rest: AsyncIterator[StreamChunk], model: str
) -> AsyncIterator[str]:
    shared = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }

    def event(chunk: StreamChunk) -> str:
        delta = {"content": chunk.content} if chunk.content else {}
        choice = {"index": 0, "delta": delta, "finish_reason": chunk.finish_reason}
        data = {**shared, "choices": [choice]}
        if chunk.finish_reason:
            data["usage"] = {
                "prompt_tokens": chunk.input_tokens,
                "completion_tokens": chunk.output_tokens,
                "total_tokens": chunk.input_tokens + chunk.output_tokens,
            }
        return sse(data)

    async with aclosing(rest):
        try:
            role = {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            yield sse({**shared, "choices": [role]})
            yield event(first)
            async for chunk in rest:
                yield event(chunk)
            yield "data: [DONE]\n\n"
        except ProviderError as exc:
            logger.warning("Stream failed after it started: %r", exc)
            yield sse({"error": {"message": "The model provider failed", "type": "provider_error"}})
