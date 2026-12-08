"""LLM client for the extraction stage (DESIGN.md §4.6, M3).

Vendor-agnostic BYO client (same philosophy as CS1 and as M2's
``HttpOcrClient`` / ``HttpPiiLlmClient``): ``HttpLlmClient`` posts to an
OpenAI-compatible ``/chat/completions`` endpoint (``LLM_BASE_URL`` /
``LLM_MODEL`` / ``LLM_API_KEY`` from env) at temperature 0 and returns the raw
assistant content; JSON is requested via the prompt and parsed defensively by
``extract_json_object`` (models may wrap the JSON in prose or code fences).

``MockLlmClient`` serves scripted responses for tests — no endpoint, no network
(all M3 tests run without one; live runs happen in M5).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Protocol

import httpx

Message = dict[str, str]  # {"role": ..., "content": ...}


class LlmError(Exception):
    """Raised when the LLM endpoint returns an unusable response (transport is fine)."""


class LlmClient(Protocol):
    """One structured-output completion over a chat message list (§4.6)."""

    def complete(self, messages: Sequence[Message]) -> str:
        """Return the assistant content string. Raises on transport/shape failure."""
        ...


def extract_json_object(text: str) -> dict:
    """Defensively pull the JSON object out of an LLM reply; raise ``ValueError``.

    Tolerates: leading/trailing prose, ``` / ```json code fences, and trailing
    whitespace. Grabs the first ``{...}`` span (greedy to the last ``}``, which
    is correct for single-object replies). Raises ``ValueError`` when no parseable
    JSON object is present — the caller (extract.py) treats that as a retryable
    schema violation.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty LLM response")
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if not brace:
        raise ValueError("no JSON object found in LLM response")
    data = json.loads(brace.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON is not an object")
    return data


class HttpLlmClient:
    """Real LLM client: OpenAI-compatible ``/chat/completions``, temperature 0.

    Raises ``LlmError`` on an unexpected response shape and httpx errors on
    transport failure — the extraction pipeline catches both and retries
    (≤2 retries, §4.6); the runner never crashes on a single bad document.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def complete(self, messages: Sequence[Message]) -> str:
        payload = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": 0,  # §4.6: deterministic extraction
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"unexpected LLM response shape: {data!r:.200}") from exc
        if not isinstance(content, str) or not content.strip():
            raise LlmError("LLM response contained no content")
        return content


class MockLlmClient:
    """Test double: scripted responses, records every request (DESIGN.md §4.6 mocks).

    - ``responses``: one string per call, in order. When exhausted, raises
      ``LlmError`` (mirrors a real endpoint going quiet mid-run).
    - ``handler``: optional ``messages -> str`` for input-dependent replies
      (e.g. asserting on the retry prompt); takes precedence when set.
    - ``error``: when set, every call raises it (endpoint-failure simulation).
    """

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        handler: Callable[[Sequence[Message]], str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.handler = handler
        self.error = error
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message]) -> str:
        self.calls.append([dict(m) for m in messages])
        if self.error is not None:
            raise self.error
        if self.handler is not None:
            return self.handler(messages)
        if not self.responses:
            raise LlmError("MockLlmClient: no scripted response left")
        return self.responses.pop(0)
