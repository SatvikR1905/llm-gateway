import httpx

from app.providers.base import Completion, FatalError, Provider, RetryableError
from app.schemas import ChatRequest


class OllamaProvider(Provider):
    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self.client = client
        self.url = f"{base_url}/api/chat"

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        payload = self._build_payload(request, model)
        try:
            response = await self.client.post(self.url, json=payload)
        except httpx.TransportError as exc:
            raise RetryableError(f"Could not get a reply from Ollama: {exc!r}") from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableError(f"Ollama returned {response.status_code}: {response.text}")
        if response.status_code != 200:
            raise FatalError(f"Ollama returned {response.status_code}: {response.text}")

        return self._parse(response.json())

    def _build_payload(self, request: ChatRequest, model: str) -> dict:
        options = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        return {
            "model": model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": False,
            "options": options,
        }

    def _parse(self, data: dict) -> Completion:
        return Completion(
            content=data["message"]["content"],
            finish_reason="length" if data.get("done_reason") == "length" else "stop",
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )


# In simple terms, this file translates requests from gateway format into Ollama format and translates Ollama responses back into gateway format.
