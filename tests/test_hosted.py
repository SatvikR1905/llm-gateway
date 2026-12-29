"""Part 1 is done when these pass and a real curl to the hosted model works."""

import pytest

URL = "/v1/chat/completions"
HELLO = {"model": "hosted", "messages": [{"role": "user", "content": "Say hello"}]}


def test_same_response_shape_as_ollama(client):
    hosted = client.post(URL, json=HELLO)
    local = client.post(URL, json={**HELLO, "model": "fast"})
    assert hosted.status_code == local.status_code == 200
    hosted, local = hosted.json(), local.json()
    assert hosted["model"] == "hosted"
    for body in (hosted, local):
        del body["id"], body["created"], body["model"]
    assert hosted == local


def test_translates_the_request_for_anthropic(client, anthropic):
    messages = [{"role": "system", "content": "Be brief"}, *HELLO["messages"]]
    client.post(URL, json={**HELLO, "messages": messages, "max_tokens": 20})
    sent = anthropic.requests[0]
    assert sent["path"] == "/v1/messages"
    headers = {name.lower(): value for name, value in sent["headers"].items()}
    assert headers["x-api-key"] == "test-key"
    assert headers["anthropic-version"]
    assert sent["body"]["model"] == "test-claude"
    assert sent["body"]["system"] == "Be brief"
    assert sent["body"]["messages"] == HELLO["messages"]
    assert sent["body"]["max_tokens"] == 20


def test_max_tokens_is_always_sent(client, anthropic):
    client.post(URL, json=HELLO)
    assert anthropic.requests[0]["body"]["max_tokens"] > 0


def test_temperature_is_left_out(client, anthropic):
    assert client.post(URL, json={**HELLO, "temperature": 0}).status_code == 200
    assert "temperature" not in anthropic.requests[0]["body"]


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("max_tokens", "length"), ("refusal", "content_filter")],
)
def test_finish_reason(client, anthropic, stop_reason, expected):
    anthropic.reply["stop_reason"] = stop_reason
    assert client.post(URL, json=HELLO).json()["choices"][0]["finish_reason"] == expected


@pytest.mark.parametrize("status", [401, 429, 529])
def test_provider_errors_become_502(client, anthropic, status):
    anthropic.status = status
    assert client.post(URL, json=HELLO).status_code == 502
