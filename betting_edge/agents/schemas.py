"""Typed inputs and outputs for the betting-edge agents."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


SportType = Literal["football", "college_football", "basketball"]
RiskTolerance = Literal["Low", "Medium", "High"]
EthicsStatus = Literal["pass", "fail", "unchecked"]


class SportsDataQuery(BaseModel):
    sport_type: SportType = Field(
        ..., description="Sport type. 'football' means Soccer/Association Football."
    )
    team_name: Optional[str] = Field(
        None,
        description="Primary team name exactly as it appears in the DB vocab, or as the user typed it.",
    )
    away_team_name: Optional[str] = Field(
        None,
        description="Second team name for fixture queries (e.g. 'Arsenal vs Liverpool').",
    )
    competition_code: Optional[str] = Field(
        None,
        description="Full league name as stored in the database.",
    )
    season: Optional[int] = Field(
        None,
        description="Season start year as YYYY integer, only when the user mentioned a year or season.",
    )


class PredictionResult(BaseModel):
    status: str = "ok"
    predicted_winner_model: Optional[str] = None
    home_win_probability: float = 0.0
    away_win_probability: float = 0.0
    draw_probability: float = 0.0
    raw_probabilities: List[float] = Field(default_factory=list)
    message: Optional[str] = None

    class Config:
        extra = "allow"


class MarketOdds(BaseModel):
    home_team_odds: Optional[float] = None
    away_team_odds: Optional[float] = None
    draw_odds: Optional[float] = None


class VerificationResult(BaseModel):
    value_edge: Union[float, str] = "--"
    confidence: str = "--"
    raw_value_edge: Union[float, str] = "--"
    recommended_bet_side: str = "None"
    message: str = ""
    all_value_edges: Dict[str, float] = Field(default_factory=dict)
    market_odds: Optional[MarketOdds] = None


class BehaviorInput(BaseModel):
    raw_value_edge: Union[float, str] = 0.0
    confidence: str = "Low"
    value_edge_rating: str = "Low"
    recommended_bet_side: str = "None"
    all_value_edges: Dict[str, float] = Field(default_factory=dict)
    model_home_prob: Optional[float] = None
    model_draw_prob: Optional[float] = None
    model_away_prob: Optional[float] = None
    home_odds: Optional[float] = None
    away_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    user_risk_tolerance: str = "Medium"
    user_id: str = "default_user"


class BehaviorResult(BaseModel):
    action: str
    risk_factor: float
    action_index: Optional[int] = None
    bucket_label: Optional[str] = None
    bucket_description: Optional[str] = None
    match_context: Dict[str, float] = Field(default_factory=dict)
    user_profile: Dict[str, float] = Field(default_factory=dict)
    interaction_context: Dict[str, float] = Field(default_factory=dict)
    profile_source: str = "risk_slider_mapping"


class RecommendationResult(BaseModel):
    recommendation_text: str
    recommended_bet_side: str
    recommendation_strategy: str
    safest_bet_side: str
    safest_probability: float


class EthicsResult(BaseModel):
    status: EthicsStatus
    violation_prob: Optional[float] = None
    safe_prob: Optional[float] = None
    backend: str
    message: Optional[str] = None


class UserContext(BaseModel):
    risk_tolerance: str = "Medium"
    user_id: str = "default_user"


class QueryLookupResult(BaseModel):
    status: str
    message: str
    filtered_matches: List[Dict[str, Any]] = Field(default_factory=list)
    original_query_params: Optional[Dict[str, Any]] = None
    query_fallback_used: Optional[str] = None


class DeepAnalysisResult(BaseModel):
    status: str
    message: str
    prediction: Optional[Dict[str, Any]] = None
    verification: Optional[Dict[str, Any]] = None
    action: Optional[Dict[str, Any]] = None
    behavior_user_profile: Optional[Dict[str, float]] = None
    behavior_bucket: Optional[str] = None
    recommendation: Optional[Dict[str, Any]] = None
    ethics: Optional[Dict[str, Any]] = None
    detailed_stats: List[Dict[str, Any]] = Field(default_factory=list)
    detailed_odds: List[Dict[str, Any]] = Field(default_factory=list)
    match: Optional[Dict[str, Any]] = None
