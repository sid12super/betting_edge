"""Typed agent implementations for query parsing, prediction, verification,
behavior, recommendation, and ethics.
"""

from betting_edge.agents.behavior import BehaviorAgent, load_behavior_agent
from betting_edge.agents.ethics import EthicsAgent, ethics_check_status, load_ethics_agent
from betting_edge.agents.odds import fetch_odds_for_match
from betting_edge.agents.prediction import PredictionAgent, load_prediction_agent
from betting_edge.agents.query import QueryAgent, parse_user_query
from betting_edge.agents.recommendation import RecommendationAgent, load_recommendation_agent
from betting_edge.agents.schemas import (
    BehaviorInput,
    BehaviorResult,
    DeepAnalysisResult,
    EthicsResult,
    PredictionResult,
    QueryLookupResult,
    RecommendationResult,
    SportsDataQuery,
    UserContext,
    VerificationResult,
)
from betting_edge.agents.verification import (
    VerificationAgent,
    calculate_value_edges,
    load_verification_agent,
    resolve_market_odds,
)

__all__ = [
    "BehaviorAgent",
    "BehaviorInput",
    "BehaviorResult",
    "DeepAnalysisResult",
    "EthicsAgent",
    "EthicsResult",
    "PredictionAgent",
    "PredictionResult",
    "QueryAgent",
    "QueryLookupResult",
    "RecommendationAgent",
    "RecommendationResult",
    "SportsDataQuery",
    "UserContext",
    "VerificationAgent",
    "VerificationResult",
    "calculate_value_edges",
    "ethics_check_status",
    "fetch_odds_for_match",
    "load_behavior_agent",
    "load_ethics_agent",
    "load_prediction_agent",
    "load_recommendation_agent",
    "load_verification_agent",
    "parse_user_query",
    "resolve_market_odds",
]
