"""Pydantic contracts for data returned by the LLM."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_SUMMARY_CHARS = 240
MAX_KEY_POINT_CHARS = 140
MAX_FINAL_ANSWER_CHARS = 400

Category = Literal["support", "feedback", "complaint", "sales", "general_question"]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]


class MeaningExtraction(BaseModel):
    """Meaning extracted from the raw text during the first LLM step."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_CHARS)
    key_points: list[str] = Field(min_length=3, max_length=3)
    important_details: list[str] = Field(min_length=1, max_length=5)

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


class RequestClassification(BaseModel):
    """Request type and intent derived from extracted meaning."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    category: Category
    intent: str = Field(min_length=1, max_length=120)
    sentiment: Sentiment


class TextAnalysis(BaseModel):
    """Structured data assembled from extraction and classification outputs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    summary: str = Field(min_length=1, max_length=MAX_SUMMARY_CHARS)
    category: Category
    intent: str = Field(min_length=1, max_length=120)
    sentiment: Sentiment
    key_points: list[str] = Field(min_length=3, max_length=3)
    important_details: list[str] = Field(min_length=1, max_length=5)


class FinalAnswer(BaseModel):
    """Validated response produced after category-based routing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    final_answer: str = Field(min_length=1, max_length=MAX_FINAL_ANSWER_CHARS)


class SelfCheck(BaseModel):
    """Result of checking the final answer against the source text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    grounded_in_input: bool
    important_details_preserved: bool
    issues: list[str] = Field(max_length=3)


class CompletedSelfCheck(SelfCheck):
    status: Literal["completed"] = "completed"


class UnavailableSelfCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["unavailable"]
    grounded_in_input: None = None
    important_details_preserved: None = None
    issues: list[str] = Field(min_length=1, max_length=3)


class PipelineResult(TextAnalysis):
    """The public result returned after classification and routed generation."""

    final_answer: str = Field(min_length=1, max_length=MAX_FINAL_ANSWER_CHARS)
    self_check: CompletedSelfCheck | UnavailableSelfCheck
