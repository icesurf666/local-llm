"""Day 1 CLI: summarize a text and extract three practical key points."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from llm_client import LLMClient, LLMClientError
from prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)
EXAMPLES_DIR = Path(__file__).parent / "sample_inputs"


def process_text(text: str, client: LLMClient) -> dict[str, Any]:
    """Run the Day 1 pipeline and make the model output convenient to consume."""
    if not text or not text.strip():
        raise ValueError("Input text must not be empty.")

    logger.info("Processing input: %d characters", len(text))
    raw_response = client.complete(SYSTEM_PROMPT, build_user_prompt(text))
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

    logger.info("Text processed successfully")
    return result


def load_example_files() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*.txt"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 1 LLM text-processing pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to process")
    group.add_argument("--file", type=Path, help="Path to a UTF-8 text file")
    group.add_argument("--demo", action="store_true", help="Run all three sample inputs")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    parser.add_argument("--verbose", action="store_true", help="Enable request-stage logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        client = LLMClient()
        if args.demo:
            payload: dict[str, Any] = {
                path.stem: process_text(path.read_text(encoding="utf-8"), client)
                for path in load_example_files()
            }
        else:
            text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
            payload = process_text(text, client)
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
