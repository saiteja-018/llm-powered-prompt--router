"""Tests for intent router behavior and edge cases."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from router import PromptRouterService, parse_classifier_json


class FakeLLMClient:
    """Deterministic fake client for test coverage without network calls."""

    def __init__(self, classifier_output: str = '{"intent": "code", "confidence": 0.95}') -> None:
        self.classifier_output = classifier_output

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        if "intent classifier" in system_prompt.lower():
            return self.classifier_output
        return f"[persona-response] {user_message}"


class RaisingLLMClient:
    """LLM client that raises errors to test graceful fallback paths."""

    def __init__(self, raise_on_classifier: bool = True, raise_on_generation: bool = True) -> None:
        self.raise_on_classifier = raise_on_classifier
        self.raise_on_generation = raise_on_generation

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        is_classifier = "intent classifier" in system_prompt.lower()
        if is_classifier and self.raise_on_classifier:
            raise RuntimeError("classifier unavailable")
        if (not is_classifier) and self.raise_on_generation:
            raise RuntimeError("generation unavailable")
        return '{"intent": "code", "confidence": 0.9}' if is_classifier else "ok"


class RouterTests(unittest.TestCase):
    def test_parse_classifier_json_happy_path(self) -> None:
        parsed = parse_classifier_json('{"intent": "data", "confidence": 0.82}')
        self.assertEqual(parsed["intent"], "data")
        self.assertAlmostEqual(parsed["confidence"], 0.82)

    def test_parse_classifier_json_malformed_defaults_unclear(self) -> None:
        parsed = parse_classifier_json("not json")
        self.assertEqual(parsed, {"intent": "unclear", "confidence": 0.0})

    def test_unclear_intent_returns_clarifying_question(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = str(Path(tmp) / "route_log.jsonl")
            service = PromptRouterService(
                llm_client=FakeLLMClient('{"intent": "unclear", "confidence": 0.2}'),
                confidence_threshold=0.0,
                log_path=log_path,
            )
            result = service.handle_message("hey")
            self.assertEqual(result.intent, "unclear")
            self.assertTrue(result.final_response.endswith("career advice."))

    def test_confidence_threshold_forces_unclear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = str(Path(tmp) / "route_log.jsonl")
            service = PromptRouterService(
                llm_client=FakeLLMClient('{"intent": "code", "confidence": 0.4}'),
                confidence_threshold=0.7,
                log_path=log_path,
            )
            parsed = service.classify_intent("fxi thsi bug pls")
            self.assertEqual(parsed, {"intent": "unclear", "confidence": 0.0})

    def test_manual_override_skips_classifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = str(Path(tmp) / "route_log.jsonl")
            service = PromptRouterService(
                llm_client=FakeLLMClient("invalid-json"),
                log_path=log_path,
            )
            result = service.handle_message("@code fix this bug")
            self.assertEqual(result.intent, "code")
            self.assertAlmostEqual(result.confidence, 1.0)

    def test_jsonl_logging_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "route_log.jsonl"
            service = PromptRouterService(
                llm_client=FakeLLMClient('{"intent": "career", "confidence": 0.9}'),
                log_path=str(log_file),
            )
            service.handle_message("I am not sure what role to apply for")

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertIn("intent", payload)
            self.assertIn("confidence", payload)
            self.assertIn("user_message", payload)
            self.assertIn("final_response", payload)

    def test_classifier_exception_defaults_to_unclear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = str(Path(tmp) / "route_log.jsonl")
            service = PromptRouterService(
                llm_client=RaisingLLMClient(raise_on_classifier=True, raise_on_generation=False),
                log_path=log_path,
            )
            parsed = service.classify_intent("help")
            self.assertEqual(parsed["intent"], "api_error")
            self.assertEqual(parsed["confidence"], 0.0)

    def test_generation_exception_returns_retry_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = str(Path(tmp) / "route_log.jsonl")
            service = PromptRouterService(
                llm_client=RaisingLLMClient(raise_on_classifier=False, raise_on_generation=True),
                confidence_threshold=0.0,
                log_path=log_path,
            )
            result = service.handle_message("how do i write python unit tests?")
            self.assertEqual(result.intent, "code")
            self.assertIn("could not reach the language model service", result.final_response.lower())


if __name__ == "__main__":
    unittest.main()
