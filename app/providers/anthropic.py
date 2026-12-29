import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    Completion,
    FinishReason,
    Provider,
    RetryableError,
    StreamChunk,
    check_status,
)
from app.schemas import ChatRequest

logger = logging.getLogger(__name__)
DEFAULT_MAX_TOKENS = 16000


class AnthropicProvider(Provider):
    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str) -> None:
        self.client = client
        self.url = f"{base_url}/v1/messages"
        self.headers = {"x-api-key": api_key, "anthropic-version": "2026-10-21"}

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        payload = self._build_payload(request, model, stream=False)
        try:
            response = await self.client.post(self.url, json=payload, headers=self.headers)
        except httpx.TransportError as exc:
            raise RetryableError(f"Could not get a reply from Anthropic: {exc!r}") from exc
        check_status("Anthropic", response.status_code, response.text)
        data = response.json()
        return Completion(
            content="".join(b["text"] for b in data["content"] if b["type"] == "text"),
            finish_reason=self._finish_reason(data["stop_reason"]),
            input_tokens=data["usage"]["input_tokens"],
            output_tokens=data["usage"]["output_tokens"],
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(request, model, stream=True)
        input_tokens = 0
        try:
            async with self.client.stream(
                "POST", self.url, json=payload, headers=self.headers
            ) as response:
                if response.status_code != 200:
                    await response.aread()
                    check_status("Anthropic", response.status_code, response.text)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = json.loads(line.removeprefix("data:"))
                    if data["type"] == "error":
                        raise RetryableError(f"Anthropic failed mid-stream: {data['error']}")
                    if data["type"] == "message_start":
                        input_tokens = data["message"]["usage"]["input_tokens"]
                    elif data["type"] == "content_block_delta":
                        if data["delta"]["type"] == "text_delta":
                            yield StreamChunk(content=data["delta"]["text"])
                    elif data["type"] == "message_delta":
                        yield StreamChunk(
                            finish_reason=self._finish_reason(data["delta"]["stop_reason"]),
                            input_tokens=input_tokens,
                            output_tokens=data["usage"]["output_tokens"],
                        )
                        return
        except httpx.TransportError as exc:
            raise RetryableError(f"Lost the connection to Anthropic: {exc!r}") from exc
        raise RetryableError("Anthropic's stream ended before the answer was complete")

    def _build_payload(self, request: ChatRequest, model: str, stream: bool) -> dict:
        if request.temperature is not None:
            logger.warning("Anthropic no longer accepts temperature, so it was not sent")
        payload = {
            "model": model,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
            "messages": [m.model_dump() for m in request.messages if m.role != "system"],
            "output_config": {"effort": "low"},
            "stream": stream,
        }
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        if system:
            payload["system"] = system
        return payload

    def _finish_reason(self, stop_reason: str) -> FinishReason:
        return {"max_tokens": "length", "refusal": "content_filter"}.get(stop_reason, "stop")
