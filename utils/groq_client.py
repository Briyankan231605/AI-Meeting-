"""
Groq API client for meeting summarization.
Groq is free (no credit card required) with generous daily limits.
Get a key at https://console.groq.com
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import config

logger = logging.getLogger(__name__)


class GroqError(Exception):
    """Base exception for Groq integration failures."""

    def __init__(self, message: str, code: str = "groq_error", hint: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.hint = hint or ""


class GroqNotConfiguredError(GroqError):
    def __init__(self):
        super().__init__(
            "Groq API key is not configured. Add GROQ_API_KEY to your .env file.",
            code="api_key_missing",
            hint="Get a free key (no credit card) at https://console.groq.com",
        )


def is_api_configured() -> bool:
    return bool(config.GROQ_API_KEY)


def _get_client():
    if not config.GROQ_API_KEY:
        raise GroqNotConfiguredError()
    try:
        from groq import Groq
    except ImportError as exc:
        raise GroqError(
            "Groq package not installed. Run: pip install groq",
            code="package_missing",
        ) from exc
    return Groq(api_key=config.GROQ_API_KEY)


def generate_json_completion(prompt: str, system: str) -> Dict[str, Any]:
    """Generate structured JSON summary using Groq (llama-3.3-70b-versatile by default)."""
    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            # Note: response_format json_object is NOT supported on all Groq models.
            # We rely on prompt instructions and parse JSON from the raw text instead.
        )
        raw = (response.choices[0].message.content or "").strip()
        if not raw:
            raise GroqError("Empty response from Groq.", code="empty_response")

        # Extract the JSON block — strip any markdown fences the model may add
        if "```" in raw:
            # Pull content between first ``` and last ```
            start = raw.find("```")
            end = raw.rfind("```")
            if start != end:
                raw = raw[start + 3: end].strip()
                # Strip optional language tag (```json)
                if raw.startswith("json"):
                    raw = raw[4:].strip()

        return json.loads(raw)
    except GroqNotConfiguredError:
        raise
    except json.JSONDecodeError as exc:
        logger.error("Groq returned non-JSON: %s", raw[:300] if 'raw' in dir() else '?')
        raise GroqError(
            "Could not parse JSON from Groq response.",
            code="invalid_json",
        ) from exc
    except GroqError:
        raise
    except Exception as exc:
        err = str(exc).lower()
        if "api_key" in err or "authentication" in err or "401" in err:
            raise GroqError(
                "Invalid Groq API key. Check GROQ_API_KEY in your .env file.",
                code="invalid_api_key",
                hint="https://console.groq.com",
            ) from exc
        if "quota" in err or "rate" in err or "429" in err or "limit" in err:
            raise GroqError(
                "Groq rate limit reached. Wait a moment and try again.",
                code="rate_limit",
            ) from exc
        logger.exception("Groq summarization failed: %s", exc)
        raise GroqError(f"Summarization failed: {exc}", code="summarize_failed") from exc
