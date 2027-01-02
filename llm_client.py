"""Lazy Anthropic Claude client used by query parsing and recommendations.

Importing this module never requires ANTHROPIC_API_KEY. The official Anthropic
SDK is used directly because the pinned langchain 0.0.300 stack cannot drive
current Claude models cleanly.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from config import (
    DEFAULT_CLAUDE_MODEL,
    MissingSecretError,
    LLM_TIMEOUT_SECONDS,
    get_secret,
    require_secret,
)

_client = None

PARSE_TOOL_NAME = "parse_sports_query"
PARSE_TOOL = {
    "name": PARSE_TOOL_NAME,
    "description": (
        "Return structured sports-query fields extracted from the user's natural-language request."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "sport_type": {
                "type": "string",
                "enum": ["football", "college_football", "basketball"],
                "description": "Sport type. 'football' means soccer / association football.",
            },
            "team_name": {
                "type": ["string", "null"],
                "description": "Primary team name, or null if none was mentioned.",
            },
            "away_team_name": {
                "type": ["string", "null"],
                "description": "Second team for 'X vs Y' queries, otherwise null.",
            },
            "competition_code": {
                "type": ["string", "null"],
                "description": "Full league name, or null if not mentioned.",
            },
            "season": {
                "type": ["integer", "null"],
                "description": "Season start year as YYYY, only when the user mentioned a year or season.",
            },
        },
        "required": ["sport_type"],
    },
}


def reset_client() -> None:
    """Clear the cached SDK client. Used by tests."""
    global _client
    _client = None


def get_model_name() -> str:
    return get_secret("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL


def get_client():
    """Return a cached Anthropic client, creating it on first use."""
    global _client
    if _client is None:
        api_key = require_secret("ANTHROPIC_API_KEY")
        from anthropic import Anthropic

        _client = Anthropic(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)
    return _client


def _block_type(block: Any) -> Optional[str]:
    if isinstance(block, dict):
        return block.get("type")
    return getattr(block, "type", None)


def extract_text(message: Any) -> str:
    """Join text blocks, ignoring thinking / tool blocks."""
    parts = []
    for block in getattr(message, "content", None) or []:
        if _block_type(block) != "text":
            continue
        text = block.get("text") if isinstance(block, dict) else getattr(block, "text", "")
        if text:
            parts.append(text)
    return "".join(parts).strip()


def extract_tool_input(message: Any, tool_name: str = PARSE_TOOL_NAME) -> Optional[Dict[str, Any]]:
    for block in getattr(message, "content", None) or []:
        if _block_type(block) != "tool_use":
            continue
        name = block.get("name") if isinstance(block, dict) else getattr(block, "name", None)
        if name != tool_name:
            continue
        payload = block.get("input") if isinstance(block, dict) else getattr(block, "input", None)
        if isinstance(payload, dict):
            return payload
    return None


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from model text, including fenced markdown."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("Claude did not return structured query JSON.")
    payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("Claude returned JSON that was not an object.")
    return payload


def complete_text(
    system: str,
    user: str,
    max_tokens: int = 1024,
    effort: str = "low",
) -> str:
    """Call Claude and return the concatenated text response."""
    client = get_client()
    message = client.messages.create(
        model=get_model_name(),
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
        timeout=LLM_TIMEOUT_SECONDS,
    )
    text = extract_text(message)
    if not text:
        raise RuntimeError("Claude returned an empty response.")
    return text


def parse_query_with_claude(system: str, user_query: str) -> Dict[str, Any]:
    """Parse a sports query with forced tool use, falling back to JSON text."""
    client = get_client()
    message = client.messages.create(
        model=get_model_name(),
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_query}],
        tools=[PARSE_TOOL],
        tool_choice={"type": "tool", "name": PARSE_TOOL_NAME},
        timeout=LLM_TIMEOUT_SECONDS,
    )
    payload = extract_tool_input(message)
    if payload is not None:
        return payload
    return extract_json_object(extract_text(message))


def missing_anthropic_key() -> bool:
    return not get_secret("ANTHROPIC_API_KEY")


# Re-export for callers that want a single import.
__all__ = [
    "MissingSecretError",
    "complete_text",
    "extract_json_object",
    "extract_text",
    "extract_tool_input",
    "get_client",
    "get_model_name",
    "missing_anthropic_key",
    "parse_query_with_claude",
    "reset_client",
]
