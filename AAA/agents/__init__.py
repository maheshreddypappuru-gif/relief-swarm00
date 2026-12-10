"""Specialized autonomous AI agents for disaster logistics coordination.

Exports the four collaborating swarm agents along with a shared, resilient
Google GenAI JSON helper that falls back cleanly with structured logging
whenever ``GEMINI_API_KEY`` is unset or an upstream API call fails.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from google.genai import types

from config import GEMINI_MODEL, GEMINI_TEMPERATURE, get_gemini_client

logger = logging.getLogger(__name__)


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around a JSON response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


async def call_gemini_json(
    agent_name: str,
    system_instruction: str,
    prompt: str,
) -> dict[str, Any] | None:
    """Invoke Gemini asynchronously and parse a structured JSON object response.

    Args:
        agent_name: Human-readable agent identifier for structured logs.
        system_instruction: Role-specific system prompt guiding the model.
        prompt: Grounded operational telemetry and task context.

    Returns:
        Parsed JSON dictionary if the Gemini call succeeds, or ``None`` when
        the API key is missing, the SDK raises an error, or output is invalid.
    """
    client = get_gemini_client()
    if client is None:
        logger.warning(
            "GEMINI_API_KEY missing; activating deterministic fallback | agent=%s",
            agent_name,
            extra={"agent": agent_name, "fallback_reason": "missing_api_key"},
        )
        return None

    try:
        response = await client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=GEMINI_TEMPERATURE,
                response_mime_type="application/json",
            ),
        )
        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            logger.warning(
                "Gemini returned empty response; using deterministic fallback | agent=%s",
                agent_name,
                extra={"agent": agent_name, "fallback_reason": "empty_response"},
            )
            return None

        parsed = json.loads(_strip_json_fences(raw_text))
        if not isinstance(parsed, dict):
            logger.warning(
                "Gemini returned non-object JSON; using deterministic fallback | agent=%s",
                agent_name,
                extra={"agent": agent_name, "fallback_reason": "invalid_json_type"},
            )
            return None
        return parsed
    except Exception as exc:
        logger.warning(
            "Gemini API call failed; activating deterministic fallback | agent=%s error=%s",
            agent_name,
            exc,
            extra={"agent": agent_name, "error": str(exc), "fallback_reason": "api_error"},
        )
        return None


from agents.dispatch_agent import generate_dispatch_plan
from agents.inventory_agent import match_inventory
from agents.routing_agent import compute_safe_route
from agents.weather_agent import analyze_weather

__all__ = [
    "analyze_weather",
    "call_gemini_json",
    "compute_safe_route",
    "generate_dispatch_plan",
    "match_inventory",
]
