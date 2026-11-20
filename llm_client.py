"""Small, provider-agnostic wrapper around the OpenAI Chat Completions API."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

logger = logging.getLogger(__name__)


class LLMClientError(RuntimeError):
    """An expected failure while communicating with the language model."""


class LLMClient:
    """Calls OpenAI or any service compatible with its Chat Completions endpoint."""

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise LLMClientError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
        )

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
            response = self.client.chat.completions.create(**request)
        except AuthenticationError as exc:
            raise LLMClientError("API authentication failed. Check OPENAI_API_KEY.") from exc
        except RateLimitError as exc:
            raise LLMClientError("API rate limit or quota was reached. Try again later.") from exc
        except (APIConnectionError, APIError) as exc:
            raise LLMClientError(f"LLM API request failed: {exc}") from exc

        content = response.choices[0].message.content
        if not content or not content.strip():
            raise LLMClientError("The model returned an empty response.")
        return content.strip()
