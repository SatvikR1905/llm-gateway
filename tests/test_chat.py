"""Day 1 is done when these pass and a real curl works."""

URL = "/v1/chat/completions"
HELLO = {"model": "fast", "messages": [{"role": "user", "content": "Say hello"}]}


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_returns_an_openai_style_answer(client):
    response = client.post(URL, json=HELLO)
    assert response.status_code == 200
    body = response.json()
    assert body["id"]
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == "fast"
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"] == {"role": "assistant", "content": "Hello from the fake"}
    assert choice["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}


def test_translates_the_request_for_ollama(client, ollama):
    client.post(URL, json={**HELLO, "temperature": 0, "max_tokens": 20})
    assert len(ollama.requests) == 1
    sent = ollama.requests[0]
    assert sent["path"] == "/api/chat"
    assert sent["body"]["model"] == "test-model:1b"
    assert sent["body"]["messages"] == HELLO["messages"]
    assert sent["body"]["stream"] is False
    assert sent["body"]["options"]["temperature"] == 0
    assert sent["body"]["options"]["num_predict"] == 20


def test_reports_when_the_answer_was_cut_off(client, ollama):
    ollama.reply["done_reason"] = "length"
    assert client.post(URL, json=HELLO).json()["choices"][0]["finish_reason"] == "length"


def test_unknown_model_is_404_and_never_reaches_a_provider(client, ollama):
    assert client.post(URL, json={**HELLO, "model": "nope"}).status_code == 404
    assert ollama.requests == []


def test_missing_messages_is_a_client_error(client, ollama):
    assert client.post(URL, json={"model": "fast"}).status_code in (400, 422)
    assert ollama.requests == []


def test_streaming_is_refused_until_tomorrow(client, ollama):
    assert client.post(URL, json={**HELLO, "stream": True}).status_code in (400, 422)
    assert ollama.requests == []


def test_provider_error_becomes_a_gateway_error(client, ollama):
    ollama.status = 500
    assert client.post(URL, json=HELLO).status_code == 502


def test_provider_down_becomes_a_gateway_error(client, ollama):
    ollama.stop()
    assert client.post(URL, json=HELLO).status_code in (502, 503)
