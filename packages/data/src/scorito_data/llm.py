"""Minimal OpenAI-compatible chat client over httpx for the runtime LLM (ADR-0007).

Runtime LLM calls (the player-flag crosswalk enrichment) go through OpenRouter's
OpenAI-compatible `/v1/chat/completions` endpoint with a CHEAP model (DeepSeek/Qwen). This is a
build-time tool, never the hot path.

Design: the network bit is a thin shell around two PURE functions —
  - ``build_chat_request(...)``  -> (url, headers, json_body)
  - ``parse_chat_response(...)`` -> the assistant message content (str), then ``parse_json_content``
so the request shape and the parsing logic are unit-testable WITHOUT any network. The only impure
method is ``LLMClient.chat_json``, which does the POST + retries.

Safety:
  - The API key is sent as a Bearer header (never a query param) and is REDACTED from every log line
    and from any error text we raise.
  - A non-2xx response, a transport error, an empty choice, or unparseable JSON all RAISE LLMError
    (no silent failures — the caller skips the affected team rather than corrupting the crosswalk).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .dependencies import get_logger, network_disabled, settings
from .errors import LLMError, NetworkDisabledError

log = get_logger(__name__)

DEFAULT_TIMEOUT_S = 60.0
DEFAULT_MAX_RETRIES = 2  # => up to 3 attempts total
DEFAULT_BACKOFF_S = 1.5


def _redact(text: str, api_key: str = "") -> str:
    """Remove any literal occurrence of the API key from a string (logs + raised errors)."""
    if api_key:
        return text.replace(api_key, "REDACTED")
    return text


def _base_url(raw: str) -> str:
    """Normalise an OpenRouter/OpenAI base URL to its `.../v1` root (no trailing slash).

    Accepts ``https://openrouter.ai/api`` or ``.../api/v1`` (or an OpenAI-style ``.../v1``) and
    always returns a `.../v1` root so the endpoint is exactly ``<root>/chat/completions``.
    """
    root = raw.rstrip("/")
    if not root.endswith("/v1"):
        root = f"{root}/v1"
    return root


def build_chat_request(
    *,
    messages: list[dict[str, str]],
    model: str,
    base_url: str,
    api_key: str,
    json_mode: bool = True,
    temperature: float = 0.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """PURE: build the (url, headers, body) for an OpenAI-compatible chat completion.

    ``json_mode`` sets ``response_format={"type": "json_object"}`` so the model must return a single
    JSON object. ``temperature=0.0`` for determinism (crosswalk, not creative writing).
    """
    url = f"{_base_url(base_url)}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return url, headers, body


def parse_chat_response(payload: dict[str, Any]) -> str:
    """PURE: extract the assistant message content from a chat-completion response body.

    Raises LLMError on any shape we don't expect (missing choices, empty content, API error object).
    """
    if not isinstance(payload, dict):
        raise LLMError(f"LLM response was not a JSON object (got {type(payload).__name__}).")
    if "error" in payload and payload["error"]:
        err = payload["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise LLMError(f"LLM provider returned an error: {msg}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response had no choices.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM response choice had empty content.")
    return content


def parse_json_content(content: str) -> dict[str, Any]:
    """PURE: parse the assistant content as a JSON object.

    Tolerates a fenced ```json ... ``` wrapper (some models add one even in JSON mode). Raises
    LLMError if the content is not valid JSON or is not a JSON object.
    """
    text = content.strip()
    if text.startswith("```"):
        # strip a leading ```json / ``` fence and the trailing ```
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[: -len("```")]
        text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM content was not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise LLMError(f"LLM JSON was not an object (got {type(obj).__name__}).")
    return obj


@dataclass
class LLMClient:
    """A small OpenAI-compatible chat client. ``chat_json`` returns a parsed JSON object.

    Defaults are pulled from workspace Settings (LLM_API_KEY / LLM_BASE_URL / LLM_MODEL). The model
    is env-overridable so the architect can swap the cheap model without code changes.
    """

    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_s: float = DEFAULT_BACKOFF_S
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = settings()
        self.api_key = self.api_key if self.api_key is not None else s.llm_api_key
        self.base_url = self.base_url if self.base_url is not None else s.llm_base_url
        self.model = self.model if self.model is not None else s.llm_model
        if not self.extra_headers and s.llm_default_headers:
            self.extra_headers = dict(s.llm_default_headers)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """POST a chat completion and return the parsed JSON object from the assistant message.

        Retries transport errors + 5xx/429 with backoff. Raises LLMError on exhausted retries or any
        unrecoverable response. Raises NetworkDisabledError if the offline kill-switch is set.
        """
        if network_disabled():
            raise NetworkDisabledError("LLM call attempted while NETWORK_DISABLED is set.")
        if not self.api_key:
            raise LLMError("No LLM_API_KEY configured (set it in .env to run the live enrichment).")

        assert self.base_url is not None and self.model is not None  # set in __post_init__
        url, headers, body = build_chat_request(
            messages=messages,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            json_mode=json_mode,
            temperature=temperature,
            extra_headers=self.extra_headers or None,
        )

        last_err: Exception | None = None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, headers=headers, json=body)
                if resp.status_code in (429,) or 500 <= resp.status_code < 600:
                    raise LLMError(f"LLM HTTP {resp.status_code}: {_redact(resp.text, self.api_key)[:300]}")
                if resp.status_code >= 400:
                    # client error (e.g. 400/401/404) -> not retryable, raise immediately
                    raise LLMError(
                        f"LLM HTTP {resp.status_code} (non-retryable): "
                        f"{_redact(resp.text, self.api_key)[:300]}"
                    )
                # A 2xx with a non-JSON body (truncated / empty / HTML error page from a flaky
                # upstream) is an LLM failure, not a programmer error — wrap it as a RETRYABLE LLMError
                # rather than letting json.JSONDecodeError escape uncaught (no silent failures).
                try:
                    payload = resp.json()
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"LLM 2xx response body was not valid JSON: {exc} "
                        f"(body starts: {_redact(resp.text, self.api_key)[:200]!r})"
                    ) from exc
                content = parse_chat_response(payload)
                return parse_json_content(content)
            except (httpx.TransportError, LLMError) as exc:
                last_err = exc
                # a non-retryable client error already carries "non-retryable" — don't loop on it
                if isinstance(exc, LLMError) and "non-retryable" in str(exc):
                    raise
                if attempt < attempts:
                    sleep_for = self.backoff_s * attempt
                    log.warning(
                        "llm.retry",
                        attempt=attempt,
                        of=attempts,
                        sleep_s=sleep_for,
                        error=_redact(str(exc), self.api_key)[:200],
                    )
                    time.sleep(sleep_for)
                    continue
        raise LLMError(
            f"LLM call failed after {attempts} attempt(s): "
            f"{_redact(str(last_err), self.api_key) if last_err else 'unknown error'}"
        )


__all__ = [
    "LLMClient",
    "build_chat_request",
    "parse_chat_response",
    "parse_json_content",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_MAX_RETRIES",
]
