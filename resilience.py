"""Small retry primitives shared by LLM-facing code."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import sleep
from typing import TypeVar

ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential-backoff settings for transient requests."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must not be negative")


def run_with_retry(
    operation: Callable[[], ResultT],
    should_retry: Callable[[Exception], bool],
    policy: RetryPolicy,
    on_retry: Callable[[Exception, int, float], None],
    sleeper: Callable[[float], None] = sleep,
) -> ResultT:
    """Run an operation until success or a non-retryable/final failure."""
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            is_last_attempt = attempt == policy.max_attempts
            if is_last_attempt or not should_retry(exc):
                raise
            delay = policy.base_delay_seconds * (2 ** (attempt - 1))
            on_retry(exc, attempt, delay)
            sleeper(delay)

    raise RuntimeError("Retry loop ended unexpectedly")
