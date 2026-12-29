"""A fake Ollama on a real local port. The tests only talk HTTP on both sides,
so they don't care how you name or structure the code in between."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app


class FakeOllama:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status = 200
        self.reply = {
            "model": "test-model:1b",
            "created_at": "2026-12-28T12:00:00Z",
            "message": {"role": "assistant", "content": "Hello from the fake"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 11,
            "eval_count": 5,
        }


@pytest.fixture
def ollama(monkeypatch, tmp_path):
    fake = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append({"path": self.path, "body": body})
            data = json.dumps(fake.reply if fake.status == 200 else {"error": "boom"}).encode()
            self.send_response(fake.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def stop() -> None:
        server.shutdown()
        server.server_close()

    fake.stop = stop
    config = {
        "providers": {"ollama": {"base_url": f"http://127.0.0.1:{server.server_port}"}},
        "models": {"fast": [{"provider": "ollama", "model": "test-model:1b"}]},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("GATEWAY_CONFIG", str(path))
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    yield fake
    stop()


@pytest.fixture
def client(ollama):
    with TestClient(app) as test_client:
        yield test_client
