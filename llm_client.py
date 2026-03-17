"""LLM client abstraction and Gemini AI Studio implementation."""

from __future__ import annotations

import os
from typing import Protocol

from google import genai
from google.genai import types
from dotenv import load_dotenv


# Load local .env values into process environment (does not override existing vars).
load_dotenv()


class LLMClient(Protocol):
    """Minimal interface used by router functions for model calls."""

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Return raw model text output."""


class GeminiLLMClient:
    """Gemini AI Studio-backed client using generate_content."""

    def __init__(self, api_key: str | None = None) -> None:
        # Preferred pattern: read GEMINI_API_KEY from environment.
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key

        if not os.getenv("GEMINI_API_KEY"):
            raise ValueError("GEMINI_API_KEY is not set.")

        self._client = genai.Client()

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        is_classifier_call = "intent classifier" in system_prompt.lower() and "json" in system_prompt.lower()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        if is_classifier_call:
            config.response_mime_type = "application/json"

        response = self._client.models.generate_content(
            model=model,
            contents=user_message,
            config=config,
        )
        text = getattr(response, "text", None)
        return (text or "").strip()
