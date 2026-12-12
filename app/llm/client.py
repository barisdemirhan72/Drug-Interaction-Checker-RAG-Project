"""Minimal OpenAI-compatible chat client (Groq, OpenAI, Ollama, ...) built on httpx."""
import httpx


class LLMError(RuntimeError):
    pass


def _error_detail(resp: httpx.Response) -> str:
    """The provider's own error message (e.g. 'model has been decommissioned'), if any."""
    try:
        err = resp.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else err
        return str(msg or "")[:200]
    except (ValueError, AttributeError):
        return ""


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None, reasoning_effort: str = ""):
        self.model = model
        self.reasoning_effort = reasoning_effort
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers,
                                  timeout=timeout, transport=transport)

    def chat_json(self, system: str, user: str, max_tokens: int = 3000) -> str:
        """Return the model's reply text, asking the API for JSON mode when it supports it."""
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:  # reasoning models (e.g. gpt-oss) think before answering
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            r = self._http.post("/chat/completions", json=payload)
            if r.status_code == 400:
                # JSON mode unsupported, or it rejected the output: ask for plain text instead
                # (our parser extracts the JSON itself)
                payload.pop("response_format")
                r = self._http.post("/chat/completions", json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as e:
            detail = _error_detail(e.response)
            raise LLMError(f"LLM request failed: HTTP {e.response.status_code}"
                           + (f" ({detail})" if detail else "")) from e
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise LLMError(f"LLM request failed: {type(e).__name__}") from e

    def close(self):
        self._http.close()


def make_client(settings) -> ChatClient | None:
    if not settings.llm_configured:
        return None
    base, key, model = settings.llm_endpoint
    effort = settings.llm_reasoning_effort or ("low" if "gpt-oss" in model else "")
    return ChatClient(base, key, model, timeout=settings.llm_timeout, reasoning_effort=effort)
