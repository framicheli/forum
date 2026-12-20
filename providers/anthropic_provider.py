from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any

import anthropic

from .base import Completion, Message, PermanentProviderError, ProviderError, TransientProviderError

DEFAULT_CHAT_MODEL = "claude-haiku-5-5"


_TRANSIENT_TYPES = {"overloaded_error", "api_error"}


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except (
        anthropic.APITimeoutError,
        anthropic.APIConnectionError,
        anthropic.RateLimitError,
    ) as exc:
        raise TransientProviderError(f"anthropic: {exc}") from exc
    except anthropic.APIStatusError as exc:
        # 529 (overloaded) and other 5xx are worth retrying. An error event mid-stream arrives
        # on the 200 response, so its status says nothing: go by the error type.
        body = exc.body if isinstance(exc.body, dict) else {}
        error_type = (body.get("error") or {}).get("type") if body else None
        if exc.status_code >= 500 or exc.status_code < 400 or error_type in _TRANSIENT_TYPES:
            raise TransientProviderError(f"anthropic {exc.status_code}: {exc.message}") from exc
        raise PermanentProviderError(f"anthropic {exc.status_code}: {exc.message}") from exc
    except anthropic.AnthropicError as exc:
        raise ProviderError(f"anthropic: {exc}") from exc


class AnthropicChat:
    """Chat only: Anthropic has no embeddings API, so pair it with OpenAI or Ollama embeddings."""

    name = "anthropic"

    def __init__(self, *, api_key: str, model: str = "", timeout: float = 60.0) -> None:
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model or DEFAULT_CHAT_MODEL

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,  # not supported by current Claude models; ignored
        disable_thinking: bool = False,
    ) -> Completion:
        with _errors():
            response = self._client.messages.create(
                model=self.model,
                system=system,
                messages=_payload(messages),
                max_tokens=max_tokens,
                thinking={"type": "disabled"} if disable_thinking else anthropic.omit,
            )
        return _completion(response)

    def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        temperature: float | None = None,  # ignored, as in complete()
    ) -> Generator[str | Completion]:
        with (
            _errors(),
            self._client.messages.stream(  # closing the generator closes the HTTP response
                model=self.model, system=system, messages=_payload(messages), max_tokens=max_tokens
            ) as stream,
        ):
            yield from stream.text_stream
            final = stream.get_final_message()
        yield _completion(final)


def _payload(messages: list[Message]) -> list[Any]:
    return [{"role": m.role, "content": m.content} for m in messages]


def _completion(response: Any) -> Completion:
    return Completion(
        text="".join(block.text for block in response.content if block.type == "text"),
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        model=response.model,
        truncated=response.stop_reason == "max_tokens",
    )
