import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import load_config
from app.providers.anthropic import AnthropicProvider
from app.providers.base import ProviderError
from app.providers.ollama import OllamaProvider
from app.schemas import ChatRequest, ChatResponse, Choice, Message, Usage
from app.streaming import openai_events

logger = logging.getLogger(__name__)

# httpx gives up after 5 seconds by default. A local model can take longer than that
# just to load into memory, so the read timeout is long for now. Wednesday replaces
# this with separate first-token and between-token timeouts.
TIMEOUT = httpx.Timeout(connect=2.0, read=120.0, write=10.0, pool=5.0)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.config = load_config()
    # One client for the whole process, so connections are reused between requests.
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        ollama_url = app.state.config.providers["ollama"].base_url
        app.state.providers = {"ollama": OllamaProvider(client, ollama_url)}
        if hosted := app.state.config.providers.get("anthropic"):
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("Set ANTHROPIC_API_KEY in .env")
            app.state.providers["anthropic"] = AnthropicProvider(client, hosted.base_url, api_key)
        yield


app = FastAPI(title="LLM gateway", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(body: ChatRequest, request: Request):
    targets = request.app.state.config.models.get(body.model)
    if not targets:
        raise HTTPException(status_code=404, detail=f"Unknown model: {body.model}")

    target = targets[0]
    provider = request.app.state.providers[target.provider]
    try:
        if body.stream:
            chunks = provider.stream(body, target.model)
            first = await anext(chunks)
            return StreamingResponse(
                openai_events(first, chunks, body.model), media_type="text/event-stream"
            )
        result = await provider.complete(body, target.model)
    except ProviderError as exc:
        logger.warning("%s failed: %r", target.provider, exc)
        raise HTTPException(status_code=502, detail="The model provider failed") from exc

    return ChatResponse(
        model=body.model,
        choices=[
            Choice(
                message=Message(role="assistant", content=result.content),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=result.input_tokens,
            completion_tokens=result.output_tokens,
            total_tokens=result.input_tokens + result.output_tokens,
        ),
    )


# It receives the API request, finds the configured provider and model, calls it, handles
# failures, and returns the response in the expected format.
