# LLM gateway

One OpenAI-style endpoint in front of several model providers.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Docker Desktop and the
[Ollama Mac app](https://docs.ollama.com/macos). Ollama runs on the Mac itself, not in
Docker, because containers on a Mac can't use its GPU.

1. Start Ollama, pull a model, and put its tag in `app/config.yaml`.
2. Run `uv sync`, then `uv run uvicorn app.main:app --reload`, or `docker compose up --build`.
3. Send a request:

```sh
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "fast", "messages": [{"role": "user", "content": "Say hello"}]}'
```

Tests: `uv run pytest`. They use a fake Ollama, so they need no model.
