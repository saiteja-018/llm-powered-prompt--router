"""Intent classification and prompt routing service."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_client import GeminiLLMClient, LLMClient
from prompts import CLARIFYING_QUESTION, CLASSIFIER_PROMPT, EXPERT_PROMPTS, SUPPORTED_INTENTS


DEFAULT_INTENT = {"intent": "unclear", "confidence": 0.0}


def _extract_first_json_object(text: str) -> str:
    """Extract first JSON object from raw text, including wrapped content."""
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found.")
    return text[start : end + 1]


def _normalize_intent(raw_intent: str) -> str:
    intent = (raw_intent or "").strip().lower()
    return intent if intent in SUPPORTED_INTENTS else "unclear"


def _to_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if confidence < 0.0:
        return 0.0
    if confidence > 1.0:
        return 1.0
    return confidence


def parse_classifier_json(raw_text: str) -> dict[str, Any]:
    """Parse classifier output into a safe, schema-compliant object."""
    try:
        raw_json = _extract_first_json_object(raw_text)
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict):
            return dict(DEFAULT_INTENT)

        intent = _normalize_intent(str(parsed.get("intent", "unclear")))
        confidence = _to_confidence(parsed.get("confidence", 0.0))
        return {"intent": intent, "confidence": confidence}
    except (json.JSONDecodeError, ValueError, TypeError):
        return dict(DEFAULT_INTENT)


def parse_manual_override(message: str) -> tuple[str | None, str]:
    """Support user override like: @code help me with this."""
    match = re.match(r"^\s*@([a-zA-Z_]+)\s+(.*)$", message, flags=re.DOTALL)
    if not match:
        return None, message

    requested_intent = match.group(1).lower().strip()
    cleaned_message = match.group(2).strip()
    if requested_intent in EXPERT_PROMPTS:
        return requested_intent, cleaned_message
    return None, message


@dataclass
class RouteResult:
    intent: str
    confidence: float
    final_response: str


class PromptRouterService:
    """Two-stage LLM router: classify intent, then route to persona."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        classifier_model: str | None = None,
        generation_model: str | None = None,
        confidence_threshold: float = 0.7,
        log_path: str = "route_log.jsonl",
    ) -> None:
        self.llm_client = llm_client or GeminiLLMClient()
        self.classifier_model = classifier_model or os.getenv("CLASSIFIER_MODEL", "gemini-3-flash-preview")
        self.classifier_fallback_model = os.getenv("CLASSIFIER_MODEL_FALLBACK", "").strip()
        self.generation_model = generation_model or os.getenv("GENERATION_MODEL", "gemini-3-flash-preview")
        self.confidence_threshold = confidence_threshold
        self.log_path = Path(log_path)

    def _classifier_models(self) -> list[str]:
        models = [self.classifier_model]
        if self.classifier_fallback_model and self.classifier_fallback_model not in models:
            models.append(self.classifier_fallback_model)
        return models

    def classify_intent(self, message: str) -> dict[str, Any]:
        """Call LLM classifier and return {intent, confidence}."""
        raw = ""
        success = False
        last_error = None
        for model in self._classifier_models():
            for attempt in range(3):
                try:
                    raw = self.llm_client.complete(
                        system_prompt=CLASSIFIER_PROMPT,
                        user_message=message,
                        model=model,
                        temperature=0.0,
                        max_tokens=200,
                    )
                    success = True
                    break
                except Exception as e:
                    last_error = e
                    if attempt < 2:
                        # Short backoff to smooth transient provider failures.
                        time.sleep(0.5 * (attempt + 1))
            if success:
                break

        if not success:
            # Explicit API failure fallback.
            return {"intent": "api_error", "confidence": 0.0, "message": str(last_error)}

        parsed = parse_classifier_json(raw)

        if parsed["intent"] != "unclear" and parsed["confidence"] < self.confidence_threshold:
            return dict(DEFAULT_INTENT)

        return parsed

    def route_and_respond(self, message: str, intent_obj: dict[str, Any]) -> str:
        """Route a message using intent data and return final generated response."""
        original_intent = str(intent_obj.get("intent", "unclear"))
        
        if original_intent == "api_error":
            return (
                f"**Critical Provider Error**\n"
                f"The router failed to classify the prompt because your Google API Key is invalid or rate limited.\n"
                f"Google SDK Error: {intent_obj.get('message', 'Unknown Error')}\n"
                f"Please update your `.env` file with a valid GEMINI_API_KEY."
            )
            
        intent = _normalize_intent(original_intent)
        if intent == "unclear":
            return CLARIFYING_QUESTION

        system_prompt = EXPERT_PROMPTS[intent]
        try:
            return self.llm_client.complete(
                system_prompt=system_prompt,
                user_message=message,
                model=self.generation_model,
                temperature=0.2,
                max_tokens=700,
            )
        except Exception as e:
            return (
                "Provider Error: I could not reach the language model service right now.\n"
                f"Specifically, the Google SDK reported: {e}\n"
                "Please verify your GEMINI_API_KEY in the .env file is valid and active."
            )

    def log_route(
        self,
        *,
        user_message: str,
        intent: str,
        confidence: float,
        final_response: str,
    ) -> None:
        """Append one JSONL log record for observability."""
        entry = {
            "intent": intent,
            "confidence": confidence,
            "user_message": user_message,
            "final_response": final_response,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=True) + "\n")

    def handle_message(self, message: str) -> RouteResult:
        """End-to-end handler: classify, route, respond, and log."""
        override_intent, clean_message = parse_manual_override(message)
        if override_intent:
            intent_obj = {"intent": override_intent, "confidence": 1.0}
        else:
            intent_obj = self.classify_intent(clean_message)

        final_response = self.route_and_respond(clean_message, intent_obj)
        
        raw_intent = str(intent_obj.get("intent", "unclear"))
        if raw_intent == "api_error":
            intent = "api_error"
        else:
            intent = _normalize_intent(raw_intent)
            
        confidence = _to_confidence(intent_obj.get("confidence", 0.0))

        self.log_route(
            user_message=clean_message,
            intent=intent,
            confidence=confidence,
            final_response=final_response,
        )

        return RouteResult(intent=intent, confidence=confidence, final_response=final_response)
