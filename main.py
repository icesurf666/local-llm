"""CLI entry point for the resilient text-intelligence workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from llm_client import LLMClient, LLMClientError
from pipeline import process_text
from prompts import DEFAULT_PROMPT_VARIANT, PROMPT_VARIANTS

logger = logging.getLogger(__name__)
EXAMPLES_DIR = Path(__file__).parent / "sample_inputs"


def load_example_files() -> list[Path]:
    """Return demo inputs in a stable order for reproducible runs."""
    return sorted(EXAMPLES_DIR.glob("*.txt"))


def run_demo(client: LLMClient, prompt_variant: str) -> dict[str, Any]:
    """Process every demo input with one prompt variant."""
    return {
        path.stem: process_text(
            path.read_text(encoding="utf-8"), client, prompt_variant
        ).model_dump()
        for path in load_example_files()
    }


def compare_prompt_variants(client: LLMClient) -> dict[str, dict[str, Any]]:
    """Run each extraction prompt against the same demo inputs."""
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
                comparison[path.stem][variant_name] = {"error": str(exc)}
    return comparison


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface without performing any I/O."""
    parser = argparse.ArgumentParser(description="Resilient text-intelligence LLM workflow")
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
    return parser


def main() -> int:
    """Parse CLI arguments, run the workflow, and render JSON for the user."""
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        client = LLMClient()
        if args.compare_prompts:
            payload = compare_prompt_variants(client)
        elif args.demo:
            payload = run_demo(client, args.prompt_variant)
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
