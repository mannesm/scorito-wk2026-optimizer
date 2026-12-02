"""LLM client: pure request/parse split, JSON-mode body, robust parsing, key redaction.

NO network: only the pure builders/parsers are exercised here (chat_json's HTTP path is covered by
mocking at the flag-enrichment layer). conftest forces NETWORK_DISABLED + blocks sockets.
"""

from __future__ import annotations

import json

import pytest
from scorito_data.errors import LLMError, NetworkDisabledError
from scorito_data.llm import (
    LLMClient,
    build_chat_request,
    parse_chat_response,
    parse_json_content,
)


def test_build_chat_request_shape_and_json_mode() -> None:
    url, headers, body = build_chat_request(
        messages=[{"role": "user", "content": "hi"}],
        model="deepseek/deepseek-chat",
        base_url="https://openrouter.ai/api",
        api_key="sk-secret",
        json_mode=True,
    )
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-secret"
    assert body["model"] == "deepseek/deepseek-chat"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.0


def test_build_chat_request_base_url_already_has_v1() -> None:
    url, _h, _b = build_chat_request(
        messages=[],
        model="m",
        base_url="https://openrouter.ai/api/v1/",
        api_key="k",
    )
    assert url == "https://openrouter.ai/api/v1/chat/completions"


def test_build_chat_request_no_json_mode_omits_response_format() -> None:
    _u, _h, body = build_chat_request(
        messages=[], model="m", base_url="https://x/api", api_key="k", json_mode=False
    )
    assert "response_format" not in body


def test_parse_chat_response_happy() -> None:
    payload = {"choices": [{"message": {"content": '{"ok": true}'}}]}
    assert parse_chat_response(payload) == '{"ok": true}'


def test_parse_chat_response_provider_error_raises() -> None:
    with pytest.raises(LLMError, match="provider returned an error"):
        parse_chat_response({"error": {"message": "rate limited"}})


def test_parse_chat_response_no_choices_raises() -> None:
    with pytest.raises(LLMError, match="no choices"):
        parse_chat_response({"choices": []})


def test_parse_chat_response_empty_content_raises() -> None:
    with pytest.raises(LLMError, match="empty content"):
        parse_chat_response({"choices": [{"message": {"content": "   "}}]})


def test_parse_json_content_plain() -> None:
    assert parse_json_content('{"a": 1}') == {"a": 1}


def test_parse_json_content_strips_code_fence() -> None:
    fenced = '```json\n{"a": 1}\n```'
    assert parse_json_content(fenced) == {"a": 1}


def test_parse_json_content_malformed_raises() -> None:
    with pytest.raises(LLMError, match="not valid JSON"):
        parse_json_content("{not json")


def test_parse_json_content_non_object_raises() -> None:
    with pytest.raises(LLMError, match="not an object"):
        parse_json_content("[1, 2, 3]")


def test_chat_json_blocks_when_network_disabled() -> None:
    # conftest sets NETWORK_DISABLED=1 for all tests -> must raise BEFORE any HTTP.
    client = LLMClient(api_key="k", base_url="https://x/api", model="m")
    with pytest.raises(NetworkDisabledError):
        client.chat_json([{"role": "user", "content": "hi"}])


def test_client_defaults_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LLMClient(api_key="explicit-key")
    # model/base_url fall back to workspace Settings defaults
    assert client.base_url
    assert client.model
    assert client.api_key == "explicit-key"


class _FakeResp:
    """A 200 response whose body is NOT valid JSON (truncated/empty page from a flaky upstream)."""

    status_code = 200
    text = "<html>502 upstream hiccup</html>"

    def json(self):  # noqa: ANN202
        raise json.JSONDecodeError("Expecting value", self.text, 0)


class _FakeClientCtx:
    def __init__(self, resp: _FakeResp) -> None:
        self._resp = resp

    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *exc):  # noqa: ANN002, ANN204
        return False

    def post(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        return self._resp


def test_chat_json_non_json_2xx_body_raises_llmerror_not_decodeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REGRESSION: a 2xx response with a non-JSON body must raise the typed LLMError (retryable),
    never let a raw json.JSONDecodeError escape (which previously crashed the batch runner)."""
    import httpx

    monkeypatch.setenv("NETWORK_DISABLED", "")  # allow the (mocked) HTTP path
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: _FakeClientCtx(_FakeResp()))
    # max_retries=0 -> exactly one attempt, then the LLMError surfaces (no real sleeping/looping)
    client = LLMClient(api_key="k", base_url="https://x/api", model="m", max_retries=0)
    with pytest.raises(LLMError, match="not valid JSON"):
        client.chat_json([{"role": "user", "content": "hi"}])
