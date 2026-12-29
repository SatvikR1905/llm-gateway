"""Fake Ollama and Anthropic servers on real local ports. The tests only talk HTTP on
both sides, so they don't care how you name or structure the code in between."""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

from app.main import app


class Fake:
    """status and reply drive normal answers. For streams, `cut` drops the connection
    halfway, `stream_error` sends the provider's own error event halfway, and `endless`
    keeps sending text until the gateway hangs up, which sets `hung_up`."""

    def __init__(self, reply: dict, content_type: str) -> None:
        self.requests: list[dict] = []
        self.status = 200
        self.reply = reply
        self.content_type = content_type
        self.cut = self.stream_error = self.endless = False
        self.hung_up = threading.Event()


def ollama_lines(fake: Fake):
    def text(piece: str) -> str:
        message = {"role": "assistant", "content": piece}
        return json.dumps({"message": message, "done": False}) + "\n"

    yield text("Hello ")
    while fake.endless:
        yield text("again ")
    if fake.cut:
        return
    if fake.stream_error:
        yield json.dumps({"error": "boom"}) + "\n"
        return
    yield text("from the fake")
    end = {**fake.reply, "message": {"role": "assistant", "content": ""}}
    yield json.dumps(end) + "\n"


def anthropic_lines(fake: Fake):
    def event(data: dict) -> str:
        return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"

    def text(piece: str) -> str:
        delta = {"type": "text_delta", "text": piece}
        return event({"type": "content_block_delta", "index": 1, "delta": delta})

    usage = fake.reply["usage"]
    yield event({"type": "message_start", "message": {"usage": {**usage, "output_tokens": 1}}})
    yield event({"type": "ping"})
    thinking = {"type": "signature_delta", "signature": "abc"}
    yield event({"type": "content_block_delta", "index": 0, "delta": thinking})
    yield text("Hello ")
    while fake.endless:
        yield text("again ")
    if fake.cut:
        return
    if fake.stream_error:
        error = {"type": "overloaded_error", "message": "Overloaded"}
        yield event({"type": "error", "error": error})
        return
    yield text("from the fake")
    delta = {"stop_reason": fake.reply["stop_reason"]}
    end = {"output_tokens": usage["output_tokens"]}
    yield event({"type": "message_delta", "delta": delta, "usage": end})
    yield event({"type": "message_stop"})


def serve(fake: Fake, lines):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append(
                {"path": self.path, "body": body, "headers": dict(self.headers.items())}
            )
            self.send_response(fake.status)
            if body.get("stream") and fake.status == 200:
                self.send_header("Content-Type", fake.content_type)
                self.end_headers()
                try:
                    for line in lines(fake):
                        self.wfile.write(line.encode())
                        time.sleep(0.02)
                except OSError:
                    fake.hung_up.set()
                return
            data = json.dumps(fake.reply if fake.status == 200 else {"error": "boom"}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()

    def stop() -> None:
        fake.endless = False
        server.shutdown()
        server.server_close()

    fake.stop = stop
    fake.url = f"http://127.0.0.1:{server.server_port}"
    return fake


@pytest.fixture
def ollama():
    reply = {
        "model": "test-model:1b",
        "created_at": "2026-12-28T12:00:00Z",
        "message": {"role": "assistant", "content": "Hello from the fake"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 5,
    }
    fake = serve(Fake(reply, "application/x-ndjson"), ollama_lines)
    yield fake
    fake.stop()


@pytest.fixture
def anthropic():
    reply = {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "text", "text": "Hello from the fake"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 11, "output_tokens": 5},
    }
    fake = serve(Fake(reply, "text/event-stream"), anthropic_lines)
    yield fake
    fake.stop()


@pytest.fixture
def config(ollama, anthropic, monkeypatch, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "providers": {
                    "ollama": {"base_url": ollama.url},
                    "anthropic": {"base_url": anthropic.url},
                },
                "models": {
                    "fast": [{"provider": "ollama", "model": "test-model:1b"}],
                    "hosted": [{"provider": "anthropic", "model": "test-claude"}],
                },
            }
        )
    )
    monkeypatch.setenv("GATEWAY_CONFIG", str(path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)


@pytest.fixture
def client(config):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def live_url(config):
    """The gateway on a real port, because TestClient can't hang up halfway."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            httpx.get(f"{url}/healthz")
            break
        except httpx.TransportError:
            time.sleep(0.05)
    yield url
    server.should_exit = True
    thread.join(timeout=5)
