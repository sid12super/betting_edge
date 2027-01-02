# /agent_modules/verification_agent_wrapper.py

from langchain_core.runnables import Runnable
from data_agent import DataAgent
from typing import Dict, Any, Optional

from config import DB_PATH, get_secret, sport_has_draw


def _implied_probability(odds: Any) -> Optional[float]:
    """Convert decimal odds to implied probability. Missing/invalid odds return None."""
    if odds is None:
        return None
    try:
        odds_value = float(odds)
    except (TypeError, ValueError):
        return None
    if odds_value <= 0:
        return None
    return 1.0 / odds_value


def calculate_value_edges(
    prediction_probs: Dict,
    market_odds: Dict,
    match_details: Dict,
) -> Dict:
    """
    Calculate value edges for home/away and, when available, draw.

    Missing draw odds (typical for basketball / college football) are skipped
    instead of raising 1/None.
    """
    actual_home_team_name = match_details.get("teams", {}).get("home", {}).get("name", "Home Team")
    actual_away_team_name = match_details.get("teams", {}).get("away", {}).get("name", "Away Team")
    sport_type = match_details.get("sport_type", "football")

    market_prob_home = _implied_probability(market_odds.get("home_team_odds"))
    market_prob_away = _implied_probability(market_odds.get("away_team_odds"))
    market_prob_draw = _implied_probability(market_odds.get("draw_odds"))

    model_prob_home = prediction_probs.get("home_win_probability", 0.0) or 0.0
    model_prob_away = prediction_probs.get("away_win_probability", 0.0) or 0.0
    model_prob_draw = prediction_probs.get("draw_probability", 0.0) or 0.0

    all_value_edges = {}
    if market_prob_home is not None:
        all_value_edges[f"{actual_home_team_name}_win"] = model_prob_home - market_prob_home
    if market_prob_away is not None:
        all_value_edges[f"{actual_away_team_name}_win"] = model_prob_away - market_prob_away

    include_draw = sport_has_draw(sport_type) and market_prob_draw is not None
    if include_draw:
        all_value_edges["Draw"] = model_prob_draw - market_prob_draw

    best_bet_side = "None"
    max_positive_edge = 0.0
    for outcome_label, edge_value in all_value_edges.items():
        if edge_value > max_positive_edge:
            max_positive_edge = edge_value
            best_bet_side = outcome_label

    confidence_rating = "Low"
    if max_positive_edge > 0.2:
        confidence_rating = "High"
    elif max_positive_edge > 0.15:
        confidence_rating = "Medium"

    return {
        "value_edge_raw": float(round(max_positive_edge, 4)),
        "confidence_rating": confidence_rating,
        "bet_side": best_bet_side,
        "all_value_edges": {k: float(round(v, 4)) for k, v in all_value_edges.items()},
    }


class VerificationAgentLC(Runnable):
    """
    Verification Agent: Calculates the mathematical Value Edge by comparing
    Model Probability vs. Market Implied Probability (IP).
    """

    def __init__(self, sport_type: str = "football"):
        self.sport_type = sport_type

        odds_api_key = get_secret("ODDS_API_KEY")
        if not odds_api_key:
            print("WARNING: ODDS_API_KEY not found. DataAgent might fail initialization.")

        try:
            self.data_agent = DataAgent(
                sport_type=self.sport_type,
                db_path=DB_PATH,
                odds_api_key=odds_api_key,
            )
        except ValueError as e:
            print(f"ERROR: VerificationAgentLC failed to initialize DataAgent: {e}")
            self.data_agent = None
        except Exception as e:
            print(f"ERROR: An unexpected error occurred initializing DataAgent in VerificationAgentLC: {e}")
            self.data_agent = None

    def _calculate_value(self, prediction_probs: Dict, market_odds: Dict, match_details: Dict) -> Dict:
        return calculate_value_edges(prediction_probs, market_odds, match_details)

    def invoke(self, inputs: Dict[str, Any], **kwargs) -> Dict:
        """
        Performs the verification step.
        Input: {'match': match_details, 'prediction': prediction_data}
        """
        match_details = inputs.get("match")
        prediction_data = inputs.get("prediction")

        if self.data_agent is None:
            return {
                "value_edge": "--",
                "confidence": "--",
                "message": "DataAgent not initialized, cannot fetch odds.",
                "raw_value_edge": "--",
                "recommended_bet_side": "None",
            }

        if not match_details or match_details.get("status") == "error":
            return {
                "value_edge": "--",
                "confidence": "--",
                "message": "Match details missing.",
                "raw_value_edge": "--",
                "recommended_bet_side": "None",
            }

        match_id = match_details["fixture"]["id"]
        market_odds = self.data_agent.fetch_odds(match_id)

        if not market_odds or market_odds.get("home_team_odds") is None:
            fixture_data = match_details.get("fixture", {})
            match_status = fixture_data.get("status") if isinstance(fixture_data, dict) else "Unknown"
            if isinstance(match_status, dict):
                match_status = match_status.get("long", "Unknown")

            message = "Market odds unavailable - The Odds API does not have coverage for this match."
            if match_status and str(match_status).upper() in ["FINISHED", "COMPLETED", "MATCH FINISHED"]:
                message = "Match is already finished - no live odds available for edge calculation."
            print(
                f"DEBUG: Market odds unavailable or incomplete for match_id {match_id}. "
                f"Returned: {market_odds}. Match status: {match_status}"
            )
            return {
                "value_edge": "--",
                "confidence": "--",
                "message": message,
                "raw_value_edge": "--",
                "recommended_bet_side": "None",
            }

        value_analysis = self._calculate_value(prediction_data, market_odds, match_details)

        return {
            "value_edge": value_analysis["confidence_rating"],
            "confidence": value_analysis["confidence_rating"],
            "raw_value_edge": value_analysis["value_edge_raw"],
            "recommended_bet_side": value_analysis["bet_side"],
            "message": "Verification complete.",
            "all_value_edges": value_analysis["all_value_edges"],
        }
