"""Part 2 is done when these pass and `curl -N` shows both models streaming."""

import json

import httpx
import pytest

URL = "/v1/chat/completions"


@pytest.fixture(params=["fast", "hosted"])
def model(request):
    return request.param


@pytest.fixture
def fake(model, ollama, anthropic):
    return ollama if model == "fast" else anthropic


def ask(model: str) -> dict:
    messages = [{"role": "user", "content": "Say hello"}]
    return {"model": model, "messages": messages, "stream": True}


def read_events(response) -> list:
    data = [line.removeprefix("data: ") for line in response.text.split("\n\n") if line]
    return [item if item == "[DONE]" else json.loads(item) for item in data]


def test_streams_openai_style_chunks(client, model):
    response = client.post(URL, json=ask(model))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *chunks, done = read_events(response)
    assert done == "[DONE]"
    assert {chunk["object"] for chunk in chunks} == {"chat.completion.chunk"}
    assert {chunk["model"] for chunk in chunks} == {model}
    assert len({chunk["id"] for chunk in chunks}) == 1
    choices = [chunk["choices"][0] for chunk in chunks]
    assert choices[0]["delta"]["role"] == "assistant"
    pieces = [choice["delta"]["content"] for choice in choices if choice["delta"].get("content")]
    assert pieces == ["Hello ", "from the fake"]
    assert [choice["finish_reason"] for choice in choices] == [None, None, None, "stop"]
    assert chunks[-1]["usage"] == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}


def test_failure_before_the_first_token_is_a_normal_502(client, model, fake):
    fake.status = 500
    assert client.post(URL, json=ask(model)).status_code == 502


def test_provider_down_is_a_normal_502(client, model, fake):
    fake.stop()
    assert client.post(URL, json=ask(model)).status_code == 502


@pytest.mark.parametrize("failure", ["cut", "stream_error"])
def test_failure_midway_sends_an_error_event_and_no_done(client, model, fake, failure):
    setattr(fake, failure, True)
    events = read_events(client.post(URL, json=ask(model)))
    assert "error" in events[-1]
    assert "[DONE]" not in events


def test_client_hanging_up_cancels_the_provider_call(live_url, model, fake):
    fake.endless = True
    with httpx.stream("POST", live_url + URL, json=ask(model)) as response:
        next(response.iter_lines())
    assert fake.hung_up.wait(timeout=3)
