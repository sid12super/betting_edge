"""Deprecated compatibility shim. Import from betting_edge.agents.query instead."""

from betting_edge.agents.query import (  # noqa: F401
    SportsDataQuery,
    detect_fixture,
    parse_user_query,
    resolve_temporal,
)
from betting_edge.agents.llm import parse_query_with_claude  # noqa: F401
from betting_edge.data.team_names import fuzzy_match_league, fuzzy_match_team  # noqa: F401
