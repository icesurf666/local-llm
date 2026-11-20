"""Offline tests for Day 5 validation, routing, and chain sequencing."""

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

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> str:
        self.system_prompts.append(system_prompt)
        return self.responses.pop(0)


VALID_MEANING = {
    "summary": "A customer needs a delivery update.",
    "key_points": ["The order is late.", "No date is shown.", "The item is needed soon."],
    "important_details": ["The order was expected yesterday.", "The item is needed soon."],
}
VALID_CLASSIFICATION = {
    "category": "complaint",
    "intent": "check delayed delivery",
    "sentiment": "negative",
}
VALID_FINAL_ANSWER = {"final_answer": "Contact support to confirm the delivery date."}
VALID_SELF_CHECK = {
    "grounded_in_input": True,
    "important_details_preserved": True,
    "issues": [],
}
FLAGGED_SELF_CHECK = {
    "grounded_in_input": False,
    "important_details_preserved": True,
    "issues": ["The answer adds an unsupported account-status claim."],
}


class StructuredOutputTests(unittest.TestCase):
    def test_valid_response_is_parsed_by_schema(self) -> None:
        client = FakeClient(
            [
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        result = process_text("My delivery is late.", client)
        self.assertIsInstance(result, PipelineResult)
        self.assertEqual(result.category, "complaint")
        self.assertTrue(result.self_check.grounded_in_input)
        self.assertEqual(len(client.system_prompts), 4)
        self.assertIn("customer complaints", client.system_prompts[2])

    def test_invalid_json_has_clear_error(self) -> None:
        with self.assertRaisesRegex(LLMClientError, "invalid JSON during meaning-extraction"):
            process_text("text", FakeClient(["{not-json"]))

    def test_missing_field_has_clear_error(self) -> None:
        malformed = VALID_MEANING.copy()
        del malformed["important_details"]
        with self.assertRaisesRegex(LLMClientError, "important_details"):
            process_text("text", FakeClient([json.dumps(malformed)]))

    def test_wrong_type_has_clear_error(self) -> None:
        malformed = VALID_MEANING | {"key_points": "not a list"}
        with self.assertRaisesRegex(LLMClientError, "meaning-extraction validation"):
            process_text("text", FakeClient([json.dumps(malformed)]))

    def test_support_category_uses_support_route(self) -> None:
        support = VALID_CLASSIFICATION | {
            "category": "support",
            "intent": "fix login error",
            "sentiment": "neutral",
        }
        client = FakeClient(
            [
                json.dumps(VALID_MEANING),
                json.dumps(support),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        process_text("I cannot log in.", client)
        self.assertIn("technical support", client.system_prompts[2])

    def test_self_check_warning_is_preserved_in_result(self) -> None:
        client = FakeClient(
            [
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(FLAGGED_SELF_CHECK),
            ]
        )
        result = process_text("My delivery is late.", client)
        self.assertFalse(result.self_check.grounded_in_input)
        self.assertEqual(len(result.self_check.issues), 1)


if __name__ == "__main__":
    unittest.main()
