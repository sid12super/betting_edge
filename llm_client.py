"""Deprecated compatibility shim. Import from betting_edge.agents.llm instead."""

from betting_edge.agents.llm import (  # noqa: F401
    MissingSecretError,
    complete_text,
    extract_json_object,
    extract_text,
    extract_tool_input,
    get_client,
    get_model_name,
    missing_anthropic_key,
    parse_query_with_claude,
    reset_client,
)
