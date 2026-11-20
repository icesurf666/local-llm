"""Small, provider-agnostic wrapper around the OpenAI Chat Completions API."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from resilience import RetryPolicy, run_with_retry

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """An expected failure while communicating with the language model."""


class LLMAPIError(LLMClientError):
    """The provider could not complete a request."""


class LLMResponseError(LLMClientError):
    """The provider completed a request but returned unusable content."""


class LLMClient:
    """Calls OpenAI or any service compatible with its Chat Completions endpoint."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        retry_policy: RetryPolicy | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMClientError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.retry_policy = retry_policy or RetryPolicy(
            max_attempts=int(os.getenv("LLM_MAX_ATTEMPTS", "3")),
            base_delay_seconds=float(os.getenv("LLM_RETRY_BASE_SECONDS", "0.5")),
        )
        self.sleeper = sleeper
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
            max_retries=0,
        )

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        """Retry connection, timeout, rate-limit, and server-side API failures."""
        if isinstance(error, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        return isinstance(error, APIStatusError) and error.status_code >= 500

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> str:
        """Return plain model text, turning SDK failures into one project exception."""
        logger.info("Calling model=%s", self.model)
        request: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        try:
            response = run_with_retry(
                lambda: self.client.chat.completions.create(**request),
                should_retry=self._is_retryable,
                policy=self.retry_policy,
                on_retry=lambda error, attempt, delay: logger.warning(
                    "Transient API error (%s); retry %d/%d in %.1fs",
                    type(error).__name__,
                    attempt,
                    self.retry_policy.max_attempts - 1,
                    delay,
                ),
                **({"sleeper": self.sleeper} if self.sleeper is not None else {}),
            )
        except AuthenticationError as exc:
            raise LLMAPIError("API authentication failed. Check OPENAI_API_KEY.") from exc
        except RateLimitError as exc:
            raise LLMAPIError("API rate limit or quota was reached after retries.") from exc
        except (APIConnectionError, APIError) as exc:
            raise LLMAPIError(f"LLM API request failed after retries: {exc}") from exc

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise LLMResponseError("The model returned an empty response.")
        return content.strip()
