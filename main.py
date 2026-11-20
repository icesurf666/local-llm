"""Day 4 CLI: classify text, route it, and generate a category-aware response."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from llm_client import LLMClient, LLMClientError
from prompts import (
    DEFAULT_PROMPT_VARIANT,
    PROMPT_VARIANTS,
    build_user_prompt,
    get_prompt_variant,
)
from router import build_response_prompt, get_route
from schemas import FinalAnswer, PipelineResult, TextAnalysis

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
            raise LLMClientError(f"The model returned invalid JSON during {stage}.") from exc
        location = ".".join(str(item) for item in first_error["loc"])
        raise LLMClientError(
            f"The model response failed {stage} validation at '{location}': {first_error['msg']}"
        ) from exc


def process_text(
    text: str, client: LLMClient, prompt_variant: str = DEFAULT_PROMPT_VARIANT
) -> PipelineResult:
    """Classify a text, select a route, and generate a validated final answer."""
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    prompt = get_prompt_variant(prompt_variant)
    logger.info("Processing input: %d characters; prompt=%s", len(text), prompt.name)
    classification_response = client.complete(prompt.system_prompt, build_user_prompt(text))
    analysis = parse_model_response(
        classification_response, TextAnalysis, "classification"
    )
    route = get_route(analysis.category)
    logger.info("Selected route=%s intent=%s", route.category, analysis.intent)

    answer_response = client.complete(route.system_prompt, build_response_prompt(text, analysis))
    final_answer = parse_model_response(answer_response, FinalAnswer, "final-answer")
    result = PipelineResult(**analysis.model_dump(), **final_answer.model_dump())

    logger.info(
        "Validated pipeline result: category=%s sentiment=%s key_points=%d",
        result.category,
        result.sentiment,
        len(result.key_points),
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
    parser = argparse.ArgumentParser(description="Day 4 classification and routing pipeline")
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
