"""Reusable multi-step text-intelligence workflow."""

from __future__ import annotations

import logging
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from llm_client import LLMClientError, LLMResponseError
from prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    DEFAULT_PROMPT_VARIANT,
    SELF_CHECK_SYSTEM_PROMPT,
    build_classification_prompt,
    build_fallback_system_prompt,
    build_self_check_prompt,
    build_user_prompt,
    get_prompt_variant,
)
from router import build_response_prompt, get_route
from schemas import (
    CompletedSelfCheck,
    FinalAnswer,
    MeaningExtraction,
    PipelineResult,
    RequestClassification,
    SelfCheck,
    TextAnalysis,
    UnavailableSelfCheck,
)

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


class CompletionClient(Protocol):
    """Minimal interface required by the pipeline."""

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> str:
        """Return the raw text response from a model."""


def parse_model_response(raw_response: str, schema: type[ModelT], stage: str) -> ModelT:
    """Validate one model response and raise a readable output error."""
    try:
        return schema.model_validate_json(raw_response)
    except ValidationError as exc:
        first_error = exc.errors()[0]
        if first_error["type"] == "json_invalid":
            raise LLMResponseError(f"The model returned invalid JSON during {stage}.") from exc
        location = ".".join(str(item) for item in first_error["loc"])
        raise LLMResponseError(
            f"The model response failed {stage} validation at '{location}': {first_error['msg']}"
        ) from exc


class TextIntelligencePipeline:
    """Analyze one text through extraction, routing, and self-check stages."""

    def __init__(
        self,
        client: CompletionClient,
        prompt_variant: str = DEFAULT_PROMPT_VARIANT,
    ) -> None:
        self.client = client
        self.prompt = get_prompt_variant(prompt_variant)

    def process(self, text: str) -> PipelineResult:
        """Run all pipeline stages and return only validated data."""
        if not text or not text.strip():
            raise ValueError("Input text must not be empty.")

        logger.info(
            "Extract meaning: input_chars=%d prompt=%s",
            len(text),
            self.prompt.name,
        )
        meaning = self._call_and_validate(
            self.prompt.system_prompt,
            build_user_prompt(text),
            MeaningExtraction,
            "meaning-extraction",
        )

        logger.debug("Classify request")
        classification = self._call_and_validate(
            CLASSIFICATION_SYSTEM_PROMPT,
            build_classification_prompt(meaning.model_dump()),
            RequestClassification,
            "classification",
        )

        analysis = TextAnalysis(**meaning.model_dump(), **classification.model_dump())

        route = get_route(analysis.category)
        logger.info("Generate final answer: route=%s", route.category)
        final_answer = self._call_and_validate(
            route.system_prompt,
            build_response_prompt(text, analysis),
            FinalAnswer,
            "final-answer",
            max_tokens=80,
        )

        logger.debug("Check final answer")
        self_check = self._run_self_check(text, analysis, final_answer)
        return PipelineResult(
            **analysis.model_dump(), **final_answer.model_dump(), self_check=self_check
        )

    def _call_and_validate(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[ModelT],
        stage: str,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Call a stage once, then retry bad model output with a strict fallback."""
        try:
            response = self.client.complete(system_prompt, user_prompt, max_tokens=max_tokens)
            return parse_model_response(response, schema, stage)
        except LLMResponseError as initial_error:
            logger.warning("%s output failed validation; using fallback: %s", stage, initial_error)
            fallback_prompt = build_fallback_system_prompt(stage, schema)
            try:
                fallback_response = self.client.complete(
                    fallback_prompt, user_prompt, max_tokens=max_tokens
                )
                return parse_model_response(fallback_response, schema, f"{stage} fallback")
            except LLMResponseError as fallback_error:
                raise LLMClientError(
                    f"{stage} failed after fallback: {fallback_error}"
                ) from fallback_error

    def _run_self_check(
        self,
        text: str,
        analysis: TextAnalysis,
        final_answer: FinalAnswer,
    ) -> CompletedSelfCheck | UnavailableSelfCheck:
        """Return a warning object when the optional self-check cannot run."""
        try:
            check = self._call_and_validate(
                SELF_CHECK_SYSTEM_PROMPT,
                build_self_check_prompt(
                    text,
                    analysis.model_dump(),
                    final_answer.final_answer,
                ),
                SelfCheck,
                "self-check",
            )
        except LLMClientError as exc:
            logger.warning("Self-check unavailable; returning answer with warning: %s", exc)
            return UnavailableSelfCheck(
                status="unavailable",
                issues=[f"Self-check unavailable: {exc}"],
            )
        if not check.grounded_in_input or not check.important_details_preserved:
            logger.warning("Self-check flagged answer: issues=%s", check.issues)
        return CompletedSelfCheck(**check.model_dump())


def process_text(
    text: str,
    client: CompletionClient,
    prompt_variant: str = DEFAULT_PROMPT_VARIANT,
) -> PipelineResult:
    """Convenience function for one-off script and test usage."""
    return TextIntelligencePipeline(client, prompt_variant).process(text)
