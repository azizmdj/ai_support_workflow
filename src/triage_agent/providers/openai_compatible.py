"""OpenAI-compatible chat completions: hosted APIs and local servers such as Ollama or vLLM."""

from __future__ import annotations

import httpx

from . import ProviderError

# Used when models.yaml sets no value for a provider of this kind.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 300
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULTS = {"temperature": DEFAULT_TEMPERATURE, "max_tokens": DEFAULT_MAX_TOKENS, "timeout_seconds": DEFAULT_TIMEOUT_SECONDS}


class OpenAICompatibleModel:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(headers=headers, timeout=timeout_seconds, transport=transport)

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        try:
            response = self._client.post(self.url, json=body)
        except httpx.TimeoutException:
            raise ProviderError("timeout") from None
        except httpx.HTTPError as exc:
            raise ProviderError(f"connection error ({type(exc).__name__})") from None
        if response.status_code >= 400:
            raise ProviderError(f"HTTP {response.status_code}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("malformed response") from None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("empty response")
        return content
