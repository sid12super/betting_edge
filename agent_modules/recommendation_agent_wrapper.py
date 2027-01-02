"""Deprecated compatibility shim. Import RecommendationAgent from betting_edge.agents.recommendation."""

from betting_edge.agents.llm import complete_text  # noqa: F401
from betting_edge.agents.recommendation import (  # noqa: F401
    RecommendationAgent,
    load_recommendation_agent,
)

RecommendationAgentLC = RecommendationAgent
