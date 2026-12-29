# LLM gateway

One OpenAI-style endpoint in front of several model providers.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Docker Desktop, the
[Ollama Mac app](https://docs.ollama.com/macos) and an Anthropic API key. Ollama runs on
the Mac itself, not in Docker, because containers on a Mac can't use its GPU.

1. Start Ollama and run `ollama pull llama3.2:3b`.
2. Copy `.env.example` to `.env` and put your key in it. Git ignores `.env`.
3. Run `docker compose up --build`, or
   `uv run --env-file .env uvicorn app.main:app --port 8001 --reload`.
4. Send a request. Use `fast` for the local model or `hosted` for Claude, and set
   `stream` to true or false:

```sh
curl -N http://localhost:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "hosted", "stream": true, "messages": [{"role": "user", "content": "Say hello"}]}'
```

Tests: `uv run pytest`. They use fake providers, so they need no model and no key.
