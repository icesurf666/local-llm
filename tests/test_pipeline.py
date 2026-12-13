"""Offline tests for retries, fallback, routing, and failure handling."""

from __future__ import annotations

import json
import unittest

from llm_client import LLMClientError, LLMResponseError
from pipeline import process_text
from resilience import RetryPolicy, run_with_retry
from schemas import PipelineResult


class FakeClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = responses
        self.system_prompts: list[str] = []

    def complete(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> str:
        self.system_prompts.append(system_prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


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


class ReliabilityTests(unittest.TestCase):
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

    def test_invalid_json_uses_fallback(self) -> None:
        client = FakeClient(
            [
                "{not-json",
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        result = process_text("text", client)
        self.assertEqual(result.category, "complaint")
        self.assertEqual(len(client.system_prompts), 5)
        self.assertIn("previous meaning-extraction response was unusable", client.system_prompts[1])

    def test_missing_field_uses_fallback(self) -> None:
        malformed = VALID_MEANING.copy()
        del malformed["important_details"]
        client = FakeClient(
            [
                json.dumps(malformed),
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        self.assertEqual(process_text("text", client).summary, VALID_MEANING["summary"])

    def test_wrong_type_uses_fallback(self) -> None:
        malformed = VALID_MEANING | {"key_points": "not a list"}
        client = FakeClient(
            [
                json.dumps(malformed),
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        self.assertEqual(process_text("text", client).category, "complaint")

    def test_empty_response_uses_fallback(self) -> None:
        client = FakeClient(
            [
                LLMResponseError("The model returned an empty response."),
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        self.assertTrue(process_text("text", client).self_check.grounded_in_input)

    def test_too_long_final_answer_uses_fallback(self) -> None:
        too_long = {"final_answer": "x" * 401}
        client = FakeClient(
            [
                json.dumps(VALID_MEANING),
                json.dumps(VALID_CLASSIFICATION),
                json.dumps(too_long),
                json.dumps(VALID_FINAL_ANSWER),
                json.dumps(VALID_SELF_CHECK),
            ]
        )
        result = process_text("text", client)
        self.assertEqual(result.final_answer, VALID_FINAL_ANSWER["final_answer"])
        self.assertIn("previous final-answer response was unusable", client.system_prompts[3])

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
        self.assertEqual(result.self_check.status, "completed")
        self.assertFalse(result.self_check.grounded_in_input)
        self.assertEqual(len(result.self_check.issues), 1)

    def test_unavailable_self_check_preserves_answer_without_flagging_it(self) -> None:
        client = FakeClient([
            json.dumps(VALID_MEANING),
            json.dumps(VALID_CLASSIFICATION),
            json.dumps(VALID_FINAL_ANSWER),
            LLMClientError("service offline"),
        ])
        with self.assertLogs("pipeline", level="WARNING") as logs:
            payload = process_text("My delivery is late.", client).model_dump()
        self.assertEqual(payload["final_answer"], VALID_FINAL_ANSWER["final_answer"])
        self.assertEqual(payload["self_check"], {
            "status": "unavailable",
            "grounded_in_input": None,
            "important_details_preserved": None,
            "issues": ["Self-check unavailable: service offline"],
        })
        self.assertFalse(any("flagged answer" in line for line in logs.output))

    def test_transient_operation_retries_with_backoff(self) -> None:
        attempts = 0
        delays: list[float] = []

        def operation() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise ConnectionError("temporary outage")
            return "ok"

        result = run_with_retry(
            operation,
            should_retry=lambda error: isinstance(error, ConnectionError),
            policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.1),
            on_retry=lambda error, attempt, delay: delays.append(delay),
            sleeper=lambda delay: None,
        )
        self.assertEqual(result, "ok")
        self.assertEqual(attempts, 3)
        self.assertEqual(delays, [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
