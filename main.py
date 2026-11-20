"""Day 2 CLI: analyze text with versioned, quality-constrained prompts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from llm_client import LLMClient, LLMClientError
from prompts import (
    DEFAULT_PROMPT_VARIANT,
    MAX_HELPFUL_RESPONSE_CHARS,
    MAX_KEY_POINT_CHARS,
    MAX_SUMMARY_CHARS,
    PROMPT_VARIANTS,
    build_user_prompt,
    get_prompt_variant,
)

logger = logging.getLogger(__name__)
EXAMPLES_DIR = Path(__file__).parent / "sample_inputs"


def process_text(
    text: str, client: LLMClient, prompt_variant: str = DEFAULT_PROMPT_VARIANT
) -> dict[str, Any]:
    """Run one prompt variant and verify the requested quality constraints."""
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    prompt = get_prompt_variant(prompt_variant)
    logger.info("Processing input: %d characters; prompt=%s", len(text), prompt.name)
    raw_response = client.complete(prompt.system_prompt, build_user_prompt(text))
    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise LLMClientError("The model returned invalid JSON.") from exc

    required = {"summary", "key_points", "helpful_response"}
    if not isinstance(result, dict) or set(result) != required:
        raise LLMClientError("The model response has an unexpected JSON structure.")
    if (
        not isinstance(result["summary"], str)
        or not isinstance(result["helpful_response"], str)
        or not isinstance(result["key_points"], list)
        or len(result["key_points"]) != 3
        or not all(isinstance(point, str) for point in result["key_points"])
    ):
        raise LLMClientError("The model response must contain exactly three key points.")
    if (
        not result["summary"].strip()
        or not result["helpful_response"].strip()
        or not all(point.strip() for point in result["key_points"])
        or len(result["summary"]) > MAX_SUMMARY_CHARS
        or len(result["helpful_response"]) > MAX_HELPFUL_RESPONSE_CHARS
        or any(len(point) > MAX_KEY_POINT_CHARS for point in result["key_points"])
    ):
        raise LLMClientError("The model response violates the configured length limits.")

    logger.info("Text processed successfully")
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
                comparison[path.stem][variant_name] = process_text(text, client, variant_name)
            except LLMClientError as exc:
                # A failed contract is useful data when comparing prompt reliability.
                comparison[path.stem][variant_name] = {"error": str(exc)}
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 2 LLM prompt-quality pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to process")
    group.add_argument("--file", type=Path, help="Path to a UTF-8 text file")
    group.add_argument("--demo", action="store_true", help="Run all three sample inputs")
    group.add_argument(
        "--compare-prompts",
        action="store_true",
        help="Run all prompt variants against the same sample inputs",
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
                )
                for path in load_example_files()
            }
        else:
            text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
            payload = process_text(text, client, args.prompt_variant)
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
