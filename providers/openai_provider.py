from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any

import openai
from openai.types.chat import ChatCompletionMessageParam

from .base import (
    Completion,
    Message,
    PermanentProviderError,
    ProviderError,
    TransientProviderError,
    check_dimensions,
)

DEFAULT_CHAT_MODEL = "gpt-4.1-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


@contextmanager
def _errors() -> Iterator[None]:
    """Translate SDK exceptions into our transient/permanent split."""
    try:
        yield
    except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError) as exc:
        raise TransientProviderError(f"openai: {exc}") from exc
    except openai.APIStatusError as exc:
        if exc.status_code >= 500:
            raise TransientProviderError(f"openai {exc.status_code}: {exc.message}") from exc
        raise PermanentProviderError(f"openai {exc.status_code}: {exc.message}") from exc
    except openai.OpenAIError as exc:
        raise ProviderError(f"openai: {exc}") from exc


class OpenAIChat:
    name = "openai"

    def __init__(self, *, api_key: str, model: str = "", timeout: float = 60.0) -> None:
        # Retries are owned by our code (Celery / tenacity), not hidden inside the SDK.
        self._client = openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model or DEFAULT_CHAT_MODEL

    def _request(
        self, system: str, messages: list[Message], max_tokens: int, temperature: float | None
    ) -> dict[str, Any]:
        payload: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "user":
                payload.append({"role": "user", "content": m.content})
            else:
                payload.append({"role": "assistant", "content": m.content})
        return {
            "model": self.model,
            "messages": payload,
            "max_completion_tokens": max_tokens,
            "temperature": openai.omit if temperature is None else temperature,
        }

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Completion:
        with _errors():
            response = self._client.chat.completions.create(
                **self._request(system, messages, max_tokens, temperature)
            )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=response.model,
            truncated=response.choices[0].finish_reason == "length",
        )

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Generator[str | Completion]:
        parts: list[str] = []
        finish_reason = model = None
        input_tokens = output_tokens = 0
        with _errors():
            response = self._client.chat.completions.create(
                **self._request(system, messages, max_tokens, temperature),
                stream=True,
                stream_options={"include_usage": True},
            )
            with response:  # closing the generator closes the HTTP response
                for chunk in response:
                    model = chunk.model or model
                    if chunk.usage:  # the last chunk, with include_usage
                        input_tokens = chunk.usage.prompt_tokens
                        output_tokens = chunk.usage.completion_tokens
                    for choice in chunk.choices:
                        finish_reason = choice.finish_reason or finish_reason
                        if text := choice.delta.content:
                            parts.append(text)
                            yield text
        yield Completion(
            text="".join(parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model or self.model,
            truncated=finish_reason == "length",
        )


class OpenAIEmbeddings:
    name = "openai"

    def __init__(self, *, api_key: str, model: str = "", dim: int, timeout: float = 60.0) -> None:
        self._client = openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model or DEFAULT_EMBEDDING_MODEL
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with _errors():
            response = self._client.embeddings.create(
                model=self.model, input=texts, dimensions=self.dim
            )
        ordered = sorted(response.data, key=lambda d: d.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise TransientProviderError("openai returned missing or duplicate embedding indices")
        vectors = [item.embedding for item in ordered]
        return check_dimensions(vectors, self.dim, self.model, expected_count=len(texts))

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
