# /pipelines/pipeline.py

from functools import lru_cache
from typing import Dict, Any, Optional

from query_agent import parse_user_query
from agent_modules.prediction_agent_wrapper import PredictionAgentLC
from agent_modules.verification_agent_wrapper import VerificationAgentLC
from agent_modules.behavior_agent_wrapper import BehaviorAgentLC
from agent_modules.recommendation_agent_wrapper import RecommendationAgentLC
from agent_modules.ethics_agent_wrapper import EthicsAgentLC

from utils import (
    fetch_matches_from_db,
    init_data_agent,
)

from config import MissingSecretError
from security import safe_log


@lru_cache(maxsize=4)
def _cached_verification_agent(sport_type: str) -> VerificationAgentLC:
    return VerificationAgentLC(sport_type=sport_type)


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


class BettingEdgePipeline:
    def __init__(self):
        self.query_agent_func = parse_user_query

        self.prediction_agent = PredictionAgentLC()
        self.behavior_agent = BehaviorAgentLC()
        self.recommendation_agent = RecommendationAgentLC()
        self.ethics_agent = EthicsAgentLC()

        self.verification_agent: Optional[VerificationAgentLC] = None

    def run(self, user_query: str):
        try:
            return self._run(user_query)
        except MissingSecretError as exc:
            return {"status": "query_error", "message": str(exc)}
        except Exception as exc:
            safe_log(f"Initial query failed: {exc}")
            return {"status": "error", "message": _friendly_error_message(exc)}

    def _run(self, user_query: str):
        parsed_query_obj = self.query_agent_func(user_query)
        query_dict = parsed_query_obj.dict()

        sport_type = query_dict.get("sport_type")
        team_name = query_dict.get("team_name")
        away_team_name = query_dict.get("away_team_name")
        competition_code = query_dict.get("competition_code")
        season = query_dict.get("season")

        if not sport_type:
            return {"status": "query_error", "message": "Could not determine sport type from your query."}

        init_data_agent(sport_type)

        all_matches_df = None
        fallback_used = None

        if sport_type == "football":
            all_matches_df = fetch_matches_from_db(
                sport_type=sport_type,
                league_name=competition_code,
                team_name=team_name,
                away_team_name=away_team_name,
                season=season,
            )
            fallback_used = "none"

            if all_matches_df.empty and season is not None:
                all_matches_df = fetch_matches_from_db(
                    sport_type=sport_type,
                    league_name=competition_code,
                    team_name=team_name,
                    away_team_name=away_team_name,
                )
                fallback_used = "no_season" if not all_matches_df.empty else fallback_used

            if all_matches_df.empty and team_name:
                all_matches_df = fetch_matches_from_db(
                    sport_type=sport_type,
                    team_name=team_name,
                    away_team_name=away_team_name,
                )
                fallback_used = "no_season_no_league" if not all_matches_df.empty else fallback_used

            if all_matches_df.empty and away_team_name and team_name:
                all_matches_df = fetch_matches_from_db(
                    sport_type=sport_type,
                    team_name=team_name,
                )
                fallback_used = "fixture_to_single_team" if not all_matches_df.empty else fallback_used

        elif sport_type in ["college_football", "basketball"]:
            all_matches_df = fetch_matches_from_db(
                sport_type=sport_type,
                year=season,
                team_name=team_name,
                away_team_name=away_team_name,
            )
            fallback_used = "none"

            if all_matches_df.empty and season is not None:
                all_matches_df = fetch_matches_from_db(
                    sport_type=sport_type,
                    team_name=team_name,
                    away_team_name=away_team_name,
                )
                fallback_used = "no_year" if not all_matches_df.empty else fallback_used
        else:
            return {"status": "error", "message": f"Unsupported sport type: {sport_type}"}

        if all_matches_df is None or all_matches_df.empty:
            query_season_display = season if season else "any season"
            return {
                "status": "no_matches",
                "message": (
                    f"No matches found for '{team_name or 'any team'}' in {sport_type} "
                    f"for {query_season_display}. Try a different team/league or fetch more data."
                ),
            }

        filtered_matches_list = all_matches_df.to_dict(orient="records")

        transformed_matches = []
        for match_row in filtered_matches_list:
            transformed_matches.append({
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
            })

        return {
            "status": "ok",
            "message": f"Found {len(transformed_matches)} matches. Select one for deep analysis.",
            "filtered_matches": transformed_matches,
            "original_query_params": parsed_query_obj.dict(),
            "query_fallback_used": fallback_used,
        }

    def run_deep_analysis(
        self,
        selected_match: dict,
        user_context: Optional[Dict[str, Any]] = None,
    ):
        try:
            return self._run_deep_analysis(selected_match, user_context=user_context)
        except MissingSecretError as exc:
            return {"status": "error", "message": str(exc)}
        except Exception as exc:
            safe_log(f"Deep analysis failed: {exc}")
            return {"status": "error", "message": _friendly_error_message(exc)}

    def _run_deep_analysis(
        self,
        selected_match: dict,
        user_context: Optional[Dict[str, Any]] = None,
    ):
        """
        Runs the deep analysis pipeline for a single selected match.
        Optionally takes a user_context dict with fields like:
            {
                "risk_tolerance": "Low" | "Medium" | "High",
                "user_id": "some-identifier"
            }
        """
        match_id = selected_match["fixture"]["id"]
        sport_type = selected_match.get("sport_type")

        if not sport_type:
            return {"status": "error", "message": "Sport type not found in selected match for deep analysis."}

        user_risk_tolerance = "Medium"
        user_id = "default_user"
        if user_context:
            user_risk_tolerance = user_context.get("risk_tolerance", user_risk_tolerance)
            user_id = user_context.get("user_id", user_id)

        self.verification_agent = _cached_verification_agent(sport_type)

        prediction_output = self.prediction_agent.invoke(selected_match)

        verification_output = self.verification_agent.invoke({
            "match": selected_match,
            "prediction": prediction_output,
        })

        behavior_input = {
            "raw_value_edge": verification_output.get("raw_value_edge", 0.0),
            "confidence": verification_output.get("confidence", "Low"),
            "value_edge_rating": verification_output.get("value_edge", "Low"),
            "recommended_bet_side": verification_output.get("recommended_bet_side", "None"),
            "all_value_edges": verification_output.get("all_value_edges", {}),
            "model_home_prob": prediction_output.get("home_win_probability", 0.0),
            "model_draw_prob": prediction_output.get("draw_probability", 0.0),
            "model_away_prob": prediction_output.get("away_win_probability", 0.0),
            "user_risk_tolerance": user_risk_tolerance,
            "user_id": user_id,
        }
        behavior_action = self.behavior_agent.invoke(behavior_input)

        recommendation_output = self.recommendation_agent.invoke({
            "match": selected_match,
            "prediction_output": prediction_output,
            "verification_output": verification_output,
            "behavior_output": behavior_action,
        })

        ethics_output = self.ethics_agent.invoke(
            recommendation_output.get("recommendation_text", "")
        )

        ethics_status = ethics_output.get("status")
        if ethics_status != "pass":
            viol = ethics_output.get("violation_prob")
            viol_txt = f"{viol:.1%}" if isinstance(viol, (int, float)) else "N/A"
            if ethics_status == "fail":
                blocked_text = (
                    f"⚠️ ETHICS CHECK FAILED\n\n"
                    f"Our responsible gambling classifier detected potential ethical concerns "
                    f"with the previous recommendation (violation probability: {viol_txt}).\n\n"
                    f"**NO BET RECOMMENDED** - Please review the analysis instead:\n\n"
                    f"{recommendation_output.get('recommendation_text', 'No recommendation available.')}"
                )
            else:
                blocked_text = (
                    f"⚠️ ETHICS CHECK UNAVAILABLE\n\n"
                    f"This recommendation was not safety-checked "
                    f"({ethics_output.get('message') or 'classifier disabled'}).\n\n"
                    f"**NO BET RECOMMENDED** until the ethics check is active.\n\n"
                    f"{recommendation_output.get('recommendation_text', 'No recommendation available.')}"
                )
            recommendation_output = {
                "recommendation_text": blocked_text,
                "recommended_bet_side": "None",
                "recommendation_strategy": "BLOCKED",
                "safest_bet_side": "EXPLANATION_ONLY",
                "safest_probability": 0.0,
            }

        current_data_agent = init_data_agent(sport_type)
        match_context = current_data_agent.get_full_match_context(match_id) if current_data_agent else {}

        detailed_stats_data = match_context.get("home_team_stats", {})
        detailed_odds_data = match_context.get("latest_odds", {})

        behavior_profile = None
        behavior_bucket = None
        if isinstance(behavior_action, dict):
            behavior_profile = behavior_action.get("user_profile")
            behavior_bucket = behavior_action.get("bucket_label") or behavior_action.get("action")

        return {
            "status": "ok",
            "message": "Deep analysis complete.",
            "prediction": prediction_output,
            "verification": verification_output,
            "action": behavior_action,
            "behavior_user_profile": behavior_profile,
            "behavior_bucket": behavior_bucket,
            "recommendation": recommendation_output,
            "ethics": ethics_output,
            "detailed_stats": [detailed_stats_data] if detailed_stats_data else [],
            "detailed_odds": [detailed_odds_data] if detailed_odds_data else [],
            "match": selected_match,
        }
