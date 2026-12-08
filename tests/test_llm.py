"""M3 LLM client tests (DESIGN.md §4.6): HttpLlmClient request shape via
httpx.MockTransport (no network), defensive JSON extraction, MockLlmClient.
"""

from __future__ import annotations

import json

import httpx
import pytest

from docintell.llm import (
    HttpLlmClient,
    LlmError,
    MockLlmClient,
    extract_json_object,
)

MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "usr"},
]


# --- HttpLlmClient -----------------------------------------------------------------


def test_http_client_request_shape() -> None:
    """POST {base}/chat/completions with temperature=0 and the message list."""
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
        )

    client = HttpLlmClient(
        base_url="http://llm.test/v1/",
        model="qwen4-35b",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    assert client.complete(MESSAGES) == "{}"

    req = captured[0]
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body["model"] == "qwen4-35b"
    assert body["temperature"] == 0
    assert body["messages"] == MESSAGES


def test_http_client_no_api_key_no_auth_header() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    client = HttpLlmClient(
        base_url="http://llm.test/v1", model="m", transport=httpx.MockTransport(handler)
    )
    client.complete(MESSAGES)
    assert "Authorization" not in captured[0].headers


def test_http_client_bad_shape_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    client = HttpLlmClient(
        base_url="http://llm.test/v1", model="m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmError):
        client.complete(MESSAGES)


def test_http_client_empty_content_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    client = HttpLlmClient(
        base_url="http://llm.test/v1", model="m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmError):
        client.complete(MESSAGES)


def test_http_client_http_error_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = HttpLlmClient(
        base_url="http://llm.test/v1", model="m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(httpx.HTTPStatusError):
        client.complete(MESSAGES)


# --- extract_json_object -------------------------------------------------------------


def test_extract_json_plain() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}


def test_extract_json_code_fenced() -> None:
    text = '```json\n{"doc_type": "CLAIM_FORM"}\n```'
    assert extract_json_object(text) == {"doc_type": "CLAIM_FORM"}


def test_extract_json_fenced_unlabeled() -> None:
    text = '```\n{"a": [1, 2]}\n```'
    assert extract_json_object(text) == {"a": [1, 2]}


def test_extract_json_wrapped_in_prose() -> None:
    text = 'Sure! Here is the result:\n{"a": {"b": 2}}\nHope that helps!'
    assert extract_json_object(text) == {"a": {"b": 2}}


@pytest.mark.parametrize("text", ["", "   ", "no json here", "[1, 2, 3]"])
def test_extract_json_missing_raises(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json_object(text)


# --- MockLlmClient -------------------------------------------------------------------


def test_mock_client_scripts_and_records() -> None:
    mock = MockLlmClient(responses=["first", "second"])
    assert mock.complete(MESSAGES) == "first"
    assert mock.complete([{"role": "user", "content": "next"}]) == "second"
    assert len(mock.calls) == 2
    assert mock.calls[0] == MESSAGES
    with pytest.raises(LlmError):
        mock.complete(MESSAGES)  # scripted responses exhausted


def test_mock_client_handler() -> None:
    mock = MockLlmClient(
        handler=lambda messages: f"echo:{messages[-1]['content']}"
    )
    assert mock.complete([{"role": "user", "content": "hi"}]) == "echo:hi"


def test_mock_client_error() -> None:
    mock = MockLlmClient(error=RuntimeError("endpoint down"))
    with pytest.raises(RuntimeError, match="endpoint down"):
        mock.complete(MESSAGES)
