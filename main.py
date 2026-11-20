"""Day 6 CLI: run a resilient multi-step LLM workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from llm_client import LLMClient, LLMClientError, LLMResponseError
from prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    DEFAULT_PROMPT_VARIANT,
    PROMPT_VARIANTS,
    SELF_CHECK_SYSTEM_PROMPT,
    build_classification_prompt,
    build_fallback_system_prompt,
    build_self_check_prompt,
    build_user_prompt,
    get_prompt_variant,
)
from router import build_response_prompt, get_route
from schemas import (
    FinalAnswer,
    MeaningExtraction,
    PipelineResult,
    RequestClassification,
    SelfCheck,
    TextAnalysis,
)

logger = logging.getLogger(__name__)
EXAMPLES_DIR = Path(__file__).parent / "sample_inputs"
ModelT = TypeVar("ModelT", bound=BaseModel)


def parse_model_response(raw_response: str, schema: type[ModelT], stage: str) -> ModelT:
    """Validate one model response and return a helpful error for bad JSON or data."""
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


def call_and_validate(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    schema: type[ModelT],
    stage: str,
    max_tokens: int | None = None,
) -> ModelT:
    """Call one LLM stage and retry once with a schema-driven fallback prompt."""
    try:
        response = client.complete(system_prompt, user_prompt, max_tokens=max_tokens)
        return parse_model_response(response, schema, stage)
    except LLMResponseError as initial_error:
        logger.warning("%s output failed validation; using fallback: %s", stage, initial_error)
        fallback_prompt = build_fallback_system_prompt(stage, schema)
        try:
            fallback_response = client.complete(
                fallback_prompt, user_prompt, max_tokens=max_tokens
            )
            return parse_model_response(fallback_response, schema, f"{stage} fallback")
        except LLMResponseError as fallback_error:
            raise LLMClientError(
                f"{stage} failed after fallback: {fallback_error}"
            ) from fallback_error


def process_text(
    text: str, client: LLMClient, prompt_variant: str = DEFAULT_PROMPT_VARIANT
) -> PipelineResult:
    """Run extraction, classification, assembly, generation, and self-check steps."""
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    prompt = get_prompt_variant(prompt_variant)
    logger.info("Step 1/5 extract meaning: input_chars=%d prompt=%s", len(text), prompt.name)
    meaning = call_and_validate(
        client,
        prompt.system_prompt,
        build_user_prompt(text),
        MeaningExtraction,
        "meaning-extraction",
    )

    logger.info("Step 2/5 classify request: summary=%r", meaning.summary)
    classification = call_and_validate(
        client,
        CLASSIFICATION_SYSTEM_PROMPT,
        build_classification_prompt(meaning.model_dump()),
        RequestClassification,
        "classification",
    )

    logger.info(
        "Step 3/5 build structured analysis: category=%s intent=%s",
        classification.category,
        classification.intent,
    )
    analysis = TextAnalysis(**meaning.model_dump(), **classification.model_dump())

    route = get_route(analysis.category)
    logger.info("Step 4/5 generate final answer: route=%s", route.category)

    final_answer = call_and_validate(
        client,
        route.system_prompt,
        build_response_prompt(text, analysis),
        FinalAnswer,
        "final-answer",
        max_tokens=80,
    )

    logger.info("Step 5/5 self-check final answer")
    try:
        self_check = call_and_validate(
            client,
            SELF_CHECK_SYSTEM_PROMPT,
            build_self_check_prompt(
                text,
                meaning.model_dump(),
                analysis.model_dump(),
                final_answer.final_answer,
            ),
            SelfCheck,
            "self-check",
        )
    except LLMClientError as exc:
        logger.warning("Self-check unavailable; returning answer with warning: %s", exc)
        self_check = SelfCheck(
            grounded_in_input=False,
            important_details_preserved=False,
            issues=[f"Self-check unavailable: {exc}"],
        )
    result = PipelineResult(
        **analysis.model_dump(), **final_answer.model_dump(), self_check=self_check
    )
    if not self_check.grounded_in_input or not self_check.important_details_preserved:
        logger.warning("Self-check flagged answer: issues=%s", self_check.issues)

    logger.info(
        "Completed workflow: category=%s sentiment=%s grounded=%s details_preserved=%s",
        result.category,
        result.sentiment,
        result.self_check.grounded_in_input,
        result.self_check.important_details_preserved,
    )
    return result


def load_example_files() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*.txt"))


def compare_prompt_variants(client: LLMClient) -> dict[str, dict[str, Any]]:
    """Run every prompt against the same demo texts for reproducible comparison."""
    comparison: dict[str, dict[str, Any]] = {}
    for path in load_example_files():
        text = path.read_text(encoding="utf-8")
        comparison[path.stem] = {}
        for variant_name in PROMPT_VARIANTS:
            try:
                comparison[path.stem][variant_name] = process_text(
                    text, client, variant_name
                ).model_dump()
            except LLMClientError as exc:
                # A failed contract is useful data when comparing prompt reliability.
                comparison[path.stem][variant_name] = {"error": str(exc)}
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 6 resilient multi-step LLM workflow")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to process")
    group.add_argument("--file", type=Path, help="Path to a UTF-8 text file")
    group.add_argument("--demo", action="store_true", help="Run all ten sample inputs")
    group.add_argument(
        "--compare-prompts",
        action="store_true",
        help="Run all prompt variants against the same ten sample inputs",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=tuple(PROMPT_VARIANTS),
        default=DEFAULT_PROMPT_VARIANT,
        help=f"Prompt to use for --text, --file, and --demo (default: {DEFAULT_PROMPT_VARIANT})",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    parser.add_argument("--verbose", action="store_true", help="Enable request-stage logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        client = LLMClient()
        if args.compare_prompts:
            payload = compare_prompt_variants(client)
        elif args.demo:
            payload: dict[str, Any] = {
                path.stem: process_text(
                    path.read_text(encoding="utf-8"), client, args.prompt_variant
                ).model_dump()
                for path in load_example_files()
            }
        else:
            text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
            payload = process_text(text, client, args.prompt_variant).model_dump()
    except (OSError, ValueError, LLMClientError) as exc:
        logger.error("Pipeline failed: %s", exc)
        print(f"Error: {exc}")
        return 1

    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        logger.info("Saved output to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
