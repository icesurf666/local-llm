"""Pydantic contracts for data returned by the LLM."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_SUMMARY_CHARS = 240
MAX_KEY_POINT_CHARS = 140
MAX_FINAL_ANSWER_CHARS = 280

Category = Literal["support", "feedback", "complaint", "sales", "general_question"]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]


class TextAnalysis(BaseModel):
    """Validated classification and extraction result from the first LLM call."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_CHARS)
    category: Category
    intent: str = Field(min_length=1, max_length=120)
    sentiment: Sentiment
    key_points: list[str] = Field(min_length=3, max_length=3)

    @field_validator("key_points")
    @classmethod
    def validate_key_points(cls, value: list[str]) -> list[str]:
        """Reject empty and overly long items after list-level validation."""
        for point in value:
            if not point:
                raise ValueError("Key points must not be empty.")
            if len(point) > MAX_KEY_POINT_CHARS:
                raise ValueError(
                    f"Key points must not exceed {MAX_KEY_POINT_CHARS} characters."
                )
        return value


class FinalAnswer(BaseModel):
    """Validated response produced after category-based routing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    final_answer: str = Field(min_length=1, max_length=MAX_FINAL_ANSWER_CHARS)


class PipelineResult(TextAnalysis):
    """The public result returned after classification and routed generation."""

    final_answer: str = Field(min_length=1, max_length=MAX_FINAL_ANSWER_CHARS)
