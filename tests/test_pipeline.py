"""Offline tests for Day 4 schema validation and category-based routing."""

from __future__ import annotations

import json
import unittest

from llm_client import LLMClientError
from main import process_text
from schemas import PipelineResult


class FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.system_prompts: list[str] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.system_prompts.append(system_prompt)
        return self.responses.pop(0)


VALID_RESPONSE = {
    "summary": "A customer needs a delivery update.",
    "category": "complaint",
    "intent": "check delayed delivery",
    "sentiment": "negative",
    "key_points": ["The order is late.", "No date is shown.", "The item is needed soon."],
}
VALID_FINAL_ANSWER = {"final_answer": "Contact support to confirm the delivery date."}


class StructuredOutputTests(unittest.TestCase):
    def test_valid_response_is_parsed_by_schema(self) -> None:
        client = FakeClient([json.dumps(VALID_RESPONSE), json.dumps(VALID_FINAL_ANSWER)])
        result = process_text("My delivery is late.", client)
        self.assertIsInstance(result, PipelineResult)
        self.assertEqual(result.category, "complaint")
        self.assertIn("customer complaints", client.system_prompts[1])

    def test_invalid_json_has_clear_error(self) -> None:
        with self.assertRaisesRegex(LLMClientError, "invalid JSON during classification"):
            process_text("text", FakeClient(["{not-json"]))

    def test_missing_field_has_clear_error(self) -> None:
        malformed = VALID_RESPONSE.copy()
        del malformed["intent"]
        with self.assertRaisesRegex(LLMClientError, "intent"):
            process_text("text", FakeClient([json.dumps(malformed)]))

    def test_wrong_type_has_clear_error(self) -> None:
        malformed = VALID_RESPONSE | {"key_points": "not a list"}
        with self.assertRaisesRegex(LLMClientError, "classification validation"):
            process_text("text", FakeClient([json.dumps(malformed)]))

    def test_support_category_uses_support_route(self) -> None:
        support = VALID_RESPONSE | {
            "category": "support",
            "intent": "fix login error",
            "sentiment": "neutral",
        }
        client = FakeClient([json.dumps(support), json.dumps(VALID_FINAL_ANSWER)])
        process_text("I cannot log in.", client)
        self.assertIn("technical support", client.system_prompts[1])


if __name__ == "__main__":
    unittest.main()
