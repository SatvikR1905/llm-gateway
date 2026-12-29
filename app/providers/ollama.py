import json
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    Completion,
    Provider,
    RetryableError,
    StreamChunk,
    check_status,
)
from app.schemas import ChatRequest


class OllamaProvider(Provider):
    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self.client = client
        self.url = f"{base_url}/api/chat"

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        payload = self._build_payload(request, model, stream=False)
        try:
            response = await self.client.post(self.url, json=payload)
        except httpx.TransportError as exc:
            raise RetryableError(f"Could not get a reply from Ollama: {exc!r}") from exc

        check_status("Ollama", response.status_code, response.text)
        return self._parse(response.json())

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(request, model, stream=True)
        try:
            async with self.client.stream("POST", self.url, json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    check_status("Ollama", response.status_code, response.text)
                async for line in response.aiter_lines():
                    data = json.loads(line)
                    if "error" in data:
                        raise RetryableError(f"Ollama failed mid-stream: {data['error']}")
                    if text := data["message"]["content"]:
                        yield StreamChunk(content=text)
                    if data["done"]:
                        end = self._parse(data)
                        yield StreamChunk(
                            finish_reason=end.finish_reason,
                            input_tokens=end.input_tokens,
                            output_tokens=end.output_tokens,
                        )
                        return
        except httpx.TransportError as exc:
            raise RetryableError(f"Lost the connection to Ollama: {exc!r}") from exc
        raise RetryableError("Ollama's stream ended before the answer was complete")

    def _build_payload(self, request: ChatRequest, model: str, stream: bool) -> dict:
        options = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        return {
            "model": model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": stream,
            "options": options,
        }

    def _parse(self, data: dict) -> Completion:
        return Completion(
            content=data["message"]["content"],
            finish_reason="length" if data.get("done_reason") == "length" else "stop",
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )


# This file translates requests from gateway format into Ollama format and translates
# Ollama responses back into gateway format.
