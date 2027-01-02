"""Typed orchestration: query → match lookup → prediction → verification → behavior → recommendation → ethics.

This module has no Streamlit imports. The UI should cache factory functions
(`load_pipeline`, `load_prediction_agent`, …) with st.cache_resource.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import pandas as pd

from betting_edge.agents.behavior import BehaviorAgent, load_behavior_agent
from betting_edge.agents.ethics import EthicsAgent, load_ethics_agent
from betting_edge.agents.prediction import PredictionAgent, load_prediction_agent
from betting_edge.agents.query import QueryAgent
from betting_edge.agents.recommendation import RecommendationAgent, load_recommendation_agent
from betting_edge.agents.schemas import (
    BehaviorInput,
    DeepAnalysisResult,
    QueryLookupResult,
    UserContext,
)
from betting_edge.agents.verification import VerificationAgent, load_verification_agent
from betting_edge.config import DB_PATH, MissingSecretError
from betting_edge.data import repository
from security import safe_log, sanitize_user_query

MatchLookup = Callable[..., pd.DataFrame]
ContextLookup = Callable[[int], Dict[str, Any]]
VerificationFactory = Callable[[str], VerificationAgent]


def _friendly_error_message(exc: Exception) -> str:
    if isinstance(exc, MissingSecretError):
        return str(exc)
    text = str(exc).strip() or exc.__class__.__name__
    lowered = text.lower()
    if "anthropic" in lowered or "claude" in lowered or "api key" in lowered or "authentication" in lowered:
        return "The language model request failed. Check that ANTHROPIC_API_KEY is set and valid."
    if "timeout" in lowered:
        return "A request timed out. Please try again in a moment."
    return "Something went wrong while running the analysis. Please try again."


def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "dict"):
        payload = value.dict()
        if isinstance(payload, dict) and payload.get("message") is None:
            payload.pop("message", None)
        return payload
    return dict(value)


def transform_match_row(match_row: Dict[str, Any], sport_type: str) -> Dict[str, Any]:
    return {
        "fixture": {
            "id": match_row.get("match_id"),
            "date": match_row.get("match_date"),
            "status": match_row.get("status"),
        },
        "league": {
            "name": match_row.get("league_name"),
            "season": match_row.get("season"),
        },
        "teams": {
            "home": {
                "id": match_row.get("home_team_id"),
                "name": match_row.get("home_team_name"),
            },
            "away": {
                "id": match_row.get("away_team_id"),
                "name": match_row.get("away_team_name"),
            },
        },
        "goals": {
            "home": match_row.get("home_score"),
            "away": match_row.get("away_score"),
        },
        "score": {
            "fulltime": {
                "home": match_row.get("home_score"),
                "away": match_row.get("away_score"),
            }
        },
        "sport_type": sport_type,
    }


def lookup_matches(
    sport_type: str,
    team_name: Optional[str] = None,
    away_team_name: Optional[str] = None,
    competition_code: Optional[str] = None,
    season: Optional[int] = None,
    db_path: str = DB_PATH,
    fetch_matches: Optional[MatchLookup] = None,
) -> tuple:
    """Return (dataframe, fallback_used) using the same fallbacks as the previous pipeline."""
    fetch = fetch_matches or repository.fetch_matches

    def _fetch(**kwargs):
        return fetch(db_path=db_path, **kwargs)

    if sport_type == "football":
        matches = _fetch(
            sport_type=sport_type,
            league_name=competition_code,
            team_name=team_name,
            away_team_name=away_team_name,
            season=season,
        )
        fallback_used = "none"
        if matches.empty and season is not None:
            matches = _fetch(
                sport_type=sport_type,
                league_name=competition_code,
                team_name=team_name,
                away_team_name=away_team_name,
            )
            fallback_used = "no_season" if not matches.empty else fallback_used
        if matches.empty and team_name:
            matches = _fetch(
                sport_type=sport_type,
                team_name=team_name,
                away_team_name=away_team_name,
            )
            fallback_used = "no_season_no_league" if not matches.empty else fallback_used
        if matches.empty and away_team_name and team_name:
            matches = _fetch(sport_type=sport_type, team_name=team_name)
            fallback_used = "fixture_to_single_team" if not matches.empty else fallback_used
        return matches, fallback_used

    if sport_type in ["college_football", "basketball"]:
        matches = _fetch(
            sport_type=sport_type,
            year=season,
            team_name=team_name,
            away_team_name=away_team_name,
        )
        fallback_used = "none"
        if matches.empty and season is not None:
            matches = _fetch(
                sport_type=sport_type,
                team_name=team_name,
                away_team_name=away_team_name,
            )
            fallback_used = "no_year" if not matches.empty else fallback_used
        return matches, fallback_used

    raise ValueError(f"Unsupported sport type: {sport_type}")


def _block_recommendation(recommendation: Dict[str, Any], ethics: Dict[str, Any]) -> Dict[str, Any]:
    ethics_status = ethics.get("status")
    viol = ethics.get("violation_prob")
    viol_txt = f"{viol:.1%}" if isinstance(viol, (int, float)) else "N/A"
    rec_text = recommendation.get("recommendation_text", "No recommendation available.")
    if ethics_status == "fail":
        blocked_text = (
            f"⚠️ ETHICS CHECK FAILED\n\n"
            f"Our responsible gambling classifier detected potential ethical concerns "
            f"with the previous recommendation (violation probability: {viol_txt}).\n\n"
            f"**NO BET RECOMMENDED** - Please review the analysis instead:\n\n"
            f"{rec_text}"
        )
    else:
        blocked_text = (
            f"⚠️ ETHICS CHECK UNAVAILABLE\n\n"
            f"This recommendation was not safety-checked "
            f"({ethics.get('message') or 'classifier disabled'}).\n\n"
            f"**NO BET RECOMMENDED** until the ethics check is active.\n\n"
            f"{rec_text}"
        )
    return {
        "recommendation_text": blocked_text,
        "recommended_bet_side": "None",
        "recommendation_strategy": "BLOCKED",
        "safest_bet_side": "EXPLANATION_ONLY",
        "safest_probability": 0.0,
    }


class BettingEdgePipeline:
    """Run query lookup and deep analysis with injectable agents."""

    def __init__(
        self,
        query_agent: Optional[QueryAgent] = None,
        prediction_agent: Optional[PredictionAgent] = None,
        verification_factory: Optional[VerificationFactory] = None,
        behavior_agent: Optional[BehaviorAgent] = None,
        recommendation_agent: Optional[RecommendationAgent] = None,
        ethics_agent: Optional[EthicsAgent] = None,
        match_lookup: Optional[MatchLookup] = None,
        context_lookup: Optional[ContextLookup] = None,
        db_path: str = DB_PATH,
    ):
        self.db_path = db_path
        self.query_agent = query_agent or QueryAgent()
        self.prediction_agent = prediction_agent
        self.behavior_agent = behavior_agent
        self.recommendation_agent = recommendation_agent
        self.ethics_agent = ethics_agent
        self._verification_factory = verification_factory or (
            lambda sport_type: load_verification_agent(sport_type=sport_type, db_path=db_path)
        )
        self._verification_agents: Dict[str, VerificationAgent] = {}
        self._match_lookup = match_lookup
        self._context_lookup = context_lookup or (
            lambda match_id: repository.get_full_match_context(match_id, self.db_path)
        )
        self.verification_agent: Optional[VerificationAgent] = None

    def _prediction(self) -> PredictionAgent:
        if self.prediction_agent is None:
            self.prediction_agent = load_prediction_agent()
        return self.prediction_agent

    def _behavior(self) -> BehaviorAgent:
        if self.behavior_agent is None:
            self.behavior_agent = load_behavior_agent()
        return self.behavior_agent

    def _recommendation(self) -> RecommendationAgent:
        if self.recommendation_agent is None:
            self.recommendation_agent = load_recommendation_agent()
        return self.recommendation_agent

    def _ethics(self) -> EthicsAgent:
        if self.ethics_agent is None:
            self.ethics_agent = load_ethics_agent()
        return self.ethics_agent

    def _verification(self, sport_type: str) -> VerificationAgent:
        if sport_type not in self._verification_agents:
            self._verification_agents[sport_type] = self._verification_factory(sport_type)
        self.verification_agent = self._verification_agents[sport_type]
        return self.verification_agent

    def lookup(self, user_query: str) -> QueryLookupResult:
        parsed = self.query_agent.parse(sanitize_user_query(user_query))
        query_dict = parsed.dict()
        sport_type = query_dict.get("sport_type")
        team_name = query_dict.get("team_name")
        away_team_name = query_dict.get("away_team_name")
        competition_code = query_dict.get("competition_code")
        season = query_dict.get("season")

        if not sport_type:
            return QueryLookupResult(
                status="query_error",
                message="Could not determine sport type from your query.",
            )

        try:
            matches_df, fallback_used = lookup_matches(
                sport_type=sport_type,
                team_name=team_name,
                away_team_name=away_team_name,
                competition_code=competition_code,
                season=season,
                db_path=self.db_path,
                fetch_matches=self._match_lookup,
            )
        except ValueError as exc:
            return QueryLookupResult(status="error", message=str(exc))

        if matches_df is None or matches_df.empty:
            query_season_display = season if season else "any season"
            return QueryLookupResult(
                status="no_matches",
                message=(
                    f"No matches found for '{team_name or 'any team'}' in {sport_type} "
                    f"for {query_season_display}. Try a different team/league or fetch more data."
                ),
            )

        transformed = [
            transform_match_row(row, sport_type) for row in matches_df.to_dict(orient="records")
        ]
        return QueryLookupResult(
            status="ok",
            message=f"Found {len(transformed)} matches. Select one for deep analysis.",
            filtered_matches=transformed,
            original_query_params=parsed.dict(),
            query_fallback_used=fallback_used,
        )

    def analyze(
        self,
        selected_match: dict,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> DeepAnalysisResult:
        match_id = selected_match["fixture"]["id"]
        sport_type = selected_match.get("sport_type")
        if not sport_type:
            return DeepAnalysisResult(
                status="error",
                message="Sport type not found in selected match for deep analysis.",
            )

        context = UserContext(**(user_context or {}))
        prediction = self._prediction().predict(selected_match)
        verification = self._verification(sport_type).verify(selected_match, prediction)
        market_odds = verification.market_odds
        behavior_input = BehaviorInput(
            raw_value_edge=verification.raw_value_edge,
            confidence=verification.confidence,
            value_edge_rating=str(verification.value_edge),
            recommended_bet_side=verification.recommended_bet_side,
            all_value_edges=verification.all_value_edges,
            model_home_prob=prediction.home_win_probability,
            model_draw_prob=prediction.draw_probability,
            model_away_prob=prediction.away_win_probability,
            home_odds=market_odds.home_team_odds if market_odds else None,
            away_odds=market_odds.away_team_odds if market_odds else None,
            draw_odds=market_odds.draw_odds if market_odds else None,
            user_risk_tolerance=context.risk_tolerance,
            user_id=context.user_id,
        )
        behavior = self._behavior().decide(behavior_input)
        recommendation = self._recommendation().recommend(
            match=selected_match,
            prediction_output=prediction,
            verification_output=verification,
            behavior_output=behavior,
            user_risk_tolerance=context.risk_tolerance,
        )
        ethics = self._ethics().check(recommendation.recommendation_text)
        recommendation_payload = recommendation.dict()
        ethics_payload = _as_dict(ethics)
        if ethics.status != "pass":
            recommendation_payload = _block_recommendation(recommendation_payload, ethics_payload)

        match_context = self._context_lookup(match_id) if self._context_lookup else {}
        detailed_stats_data = (match_context or {}).get("home_team_stats", {})
        detailed_odds_data = (match_context or {}).get("latest_odds", {})
        behavior_payload = _as_dict(behavior)

        return DeepAnalysisResult(
            status="ok",
            message="Deep analysis complete.",
            prediction=_as_dict(prediction),
            verification=_as_dict(verification),
            action=behavior_payload,
            behavior_user_profile=behavior.user_profile or None,
            behavior_bucket=behavior.bucket_label or behavior.action,
            recommendation=recommendation_payload,
            ethics=ethics_payload,
            detailed_stats=[detailed_stats_data] if detailed_stats_data else [],
            detailed_odds=[detailed_odds_data] if detailed_odds_data else [],
            match=selected_match,
        )

    def run(self, user_query: str) -> Dict[str, Any]:
        try:
            result = self.lookup(user_query)
            payload = result.dict()
            if payload.get("original_query_params") is None:
                payload.pop("original_query_params", None)
            if payload.get("query_fallback_used") is None:
                payload.pop("query_fallback_used", None)
            if result.status != "ok":
                payload.pop("filtered_matches", None)
            return payload
        except MissingSecretError as exc:
            return {"status": "query_error", "message": str(exc)}
        except Exception as exc:
            safe_log(f"Initial query failed: {exc}")
            return {"status": "error", "message": _friendly_error_message(exc)}

    def run_deep_analysis(
        self,
        selected_match: dict,
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            return self.analyze(selected_match, user_context=user_context).dict()
        except MissingSecretError as exc:
            return {"status": "error", "message": str(exc)}
        except Exception as exc:
            safe_log(f"Deep analysis failed: {exc}")
            return {"status": "error", "message": _friendly_error_message(exc)}


def load_query_agent() -> QueryAgent:
    """Factory for UI caches such as st.cache_resource."""
    return QueryAgent()


def load_pipeline(**kwargs) -> BettingEdgePipeline:
    """Factory for UI caches such as st.cache_resource."""
    return BettingEdgePipeline(**kwargs)
