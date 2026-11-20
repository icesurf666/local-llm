"""Offline tests for the Day 3 JSON schema and error messages."""

from __future__ import annotations

import json
import unittest

from llm_client import LLMClientError
from main import process_text
from schemas import TextAnalysis


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.response


VALID_RESPONSE = {
    "summary": "A customer needs a delivery update.",
    "category": "complaint",
    "sentiment": "negative",
    "key_points": ["The order is late.", "No date is shown.", "The item is needed soon."],
    "final_answer": "Contact support to confirm the delivery date and available options.",
}


class StructuredOutputTests(unittest.TestCase):
    def test_valid_response_is_parsed_by_schema(self) -> None:
        result = process_text("My delivery is late.", FakeClient(json.dumps(VALID_RESPONSE)))
        self.assertIsInstance(result, TextAnalysis)
        self.assertEqual(result.category, "complaint")

    def test_invalid_json_has_clear_error(self) -> None:
        with self.assertRaisesRegex(LLMClientError, "invalid JSON"):
            process_text("text", FakeClient("{not-json"))

    def test_missing_field_has_clear_error(self) -> None:
        malformed = VALID_RESPONSE.copy()
        del malformed["final_answer"]
        with self.assertRaisesRegex(LLMClientError, "final_answer"):
            process_text("text", FakeClient(json.dumps(malformed)))

    def test_wrong_type_has_clear_error(self) -> None:
        malformed = VALID_RESPONSE | {"key_points": "not a list"}
        with self.assertRaisesRegex(LLMClientError, "schema validation"):
            process_text("text", FakeClient(json.dumps(malformed)))


if __name__ == "__main__":
    unittest.main()
