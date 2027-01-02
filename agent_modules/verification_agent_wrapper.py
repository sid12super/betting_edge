# /agent_modules/verification_agent_wrapper.py

from typing import Any, Dict, Optional

from langchain_core.runnables import Runnable

from betting_edge.config import DB_PATH, get_secret, odds_api_sport_key, sport_has_draw
from betting_edge.data import repository
from betting_edge.data.team_names import normalize_team_name
from data_agent import DataAgent
from training.constants import odds_staleness_hours
from training.odds_math import (
    average_fair_probabilities,
    best_available_prices,
    extract_h2h_prices,
    fair_probabilities,
    match_odds_event,
    odds_are_fresh,
)
from training.schema import load_odds, table_exists


def calculate_value_edges(
    prediction_probs: Dict,
    market_odds: Dict,
    match_details: Dict,
) -> Dict:
    """
    Calculate value edges for home/away and, when available, draw.

    Market probabilities are de-vigged. Missing draw odds (typical for
    basketball / college football) are skipped instead of raising 1/None.
    """
    actual_home_team_name = match_details.get("teams", {}).get("home", {}).get("name", "Home Team")
    actual_away_team_name = match_details.get("teams", {}).get("away", {}).get("name", "Away Team")
    sport_type = match_details.get("sport_type", "football")

    include_draw = sport_has_draw(sport_type)
    fair = fair_probabilities(
        market_odds.get("home_team_odds"),
        market_odds.get("away_team_odds"),
        market_odds.get("draw_odds"),
        include_draw=include_draw,
    )
    # If a caller already supplied averaged fair probabilities, prefer those.
    if market_odds.get("fair_home") is not None:
        fair["home"] = market_odds.get("fair_home")
        fair["away"] = market_odds.get("fair_away")
        fair["draw"] = market_odds.get("fair_draw")

    model_prob_home = prediction_probs.get("home_win_probability", 0.0) or 0.0
    model_prob_away = prediction_probs.get("away_win_probability", 0.0) or 0.0
    model_prob_draw = prediction_probs.get("draw_probability", 0.0) or 0.0

    all_value_edges = {}
    if fair["home"] is not None:
        all_value_edges[f"{actual_home_team_name}_win"] = model_prob_home - fair["home"]
    if fair["away"] is not None:
        all_value_edges[f"{actual_away_team_name}_win"] = model_prob_away - fair["away"]

    if include_draw and fair["draw"] is not None:
        all_value_edges["Draw"] = model_prob_draw - fair["draw"]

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


def _fresh_stored_rows(match_id: int, db_path: str = DB_PATH):
    if not table_exists(db_path, "odds"):
        return []
    odds_df = load_odds(db_path, match_id=match_id)
    if odds_df.empty:
        return []
    rows = []
    for rec in odds_df.to_dict("records"):
        if odds_are_fresh(rec.get("last_updated")):
            rows.append(rec)
    return rows


def _live_book_rows(data_agent: DataAgent, match_details: Dict) -> list:
    if data_agent is None or getattr(data_agent, "odds_agent", None) is None:
        return []
    home_team = match_details.get("teams", {}).get("home", {}).get("name")
    away_team = match_details.get("teams", {}).get("away", {}).get("name")
    sport_type = match_details.get("sport_type") or getattr(data_agent, "sport_type", "football")
    league_name = (match_details.get("league") or {}).get("name")
    odds_api_sport = odds_api_sport_key(sport_type, league_name)
    if not odds_api_sport or not home_team or not away_team:
        return []
    events = data_agent.odds_agent.get_upcoming_odds(
        sport=odds_api_sport,
        regions="us,eu,au,uk",
        markets="h2h",
    )
    event = match_odds_event(events, home_team, away_team, normalize_team_name)
    if event is None and odds_api_sport == "soccer_uefa_champs_league":
        events = data_agent.odds_agent.get_upcoming_odds(
            sport="soccer",
            regions="us,eu,au,uk",
            markets="h2h",
        )
        event = match_odds_event(events, home_team, away_team, normalize_team_name)
    if event is None:
        return []
    return extract_h2h_prices(
        event,
        home_team,
        away_team,
        normalize_team_name(home_team),
        normalize_team_name(away_team),
        normalize_team_name,
    )


def resolve_market_odds(
    match_id: int,
    match_details: Dict,
    data_agent: Optional[DataAgent],
    db_path: str = DB_PATH,
) -> Optional[Dict]:
    """Return best available fresh prices plus de-vig inputs.

    Stored odds older than ODDS_STALENESS_HOURS are ignored. If nothing fresh is
    stored, a live Odds API lookup is attempted. Stale rows are never reused.
    """
    sport_type = match_details.get("sport_type", "football")
    include_draw = sport_has_draw(sport_type)
    rows = _fresh_stored_rows(match_id, db_path=db_path)
    if not rows:
        rows = _live_book_rows(data_agent, match_details)
        if rows and table_exists(db_path, "odds"):
            _store_live_rows(match_id, rows, db_path)

    if not rows:
        # Last resort: DataAgent path, but only if the stored snapshot is still fresh.
        if data_agent is not None:
            fetched = data_agent.fetch_odds(match_id)
            stored = load_odds(db_path, match_id=match_id) if table_exists(db_path, "odds") else None
            if fetched and stored is not None and not stored.empty:
                latest = stored.sort_values("last_updated").iloc[-1]
                if odds_are_fresh(latest.get("last_updated")):
                    rows = [fetched]
            elif fetched and (stored is None or stored.empty):
                rows = [fetched]
        if not rows:
            return None

    best = best_available_prices(rows, include_draw=include_draw)
    fair = average_fair_probabilities(rows, include_draw=include_draw)
    if best.get("home_team_odds") is None or best.get("away_team_odds") is None:
        return None
    payload = {
        "home_team_odds": best["home_team_odds"],
        "away_team_odds": best["away_team_odds"],
        "draw_odds": best["draw_odds"] if include_draw else None,
        "fair_home": fair.get("home"),
        "fair_away": fair.get("away"),
        "fair_draw": fair.get("draw") if include_draw else None,
        "n_books": len(rows),
        "staleness_hours": odds_staleness_hours(),
    }
    return payload


def _store_live_rows(match_id: int, rows: list, db_path: str) -> None:
    for row in rows:
        repository.store_odds(
            match_id,
            row.get("bookmaker") or "Unknown Bookmaker",
            row.get("home_team_odds"),
            row.get("draw_odds"),
            row.get("away_team_odds"),
            db_path=db_path,
        )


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

        prediction_status = (prediction_data or {}).get("status")
        if prediction_status in {"insufficient_history", "error"}:
            return {
                "value_edge": "Low",
                "confidence": "Low",
                "message": (prediction_data or {}).get("message")
                or "Prediction is not reliable enough for a value bet.",
                "raw_value_edge": 0.0,
                "recommended_bet_side": "None",
                "all_value_edges": {},
            }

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
        market_odds = resolve_market_odds(match_id, match_details, self.data_agent, db_path=DB_PATH)

        if not market_odds or market_odds.get("home_team_odds") is None:
            fixture_data = match_details.get("fixture", {})
            match_status = fixture_data.get("status") if isinstance(fixture_data, dict) else "Unknown"
            if isinstance(match_status, dict):
                match_status = match_status.get("long", "Unknown")

            message = "Market odds unavailable - The Odds API does not have coverage for this match."
            if match_status and str(match_status).upper() in ["FINISHED", "COMPLETED", "MATCH FINISHED"]:
                message = "Match is already finished - no live odds available for edge calculation."
            elif table_exists(DB_PATH, "odds"):
                stored = load_odds(DB_PATH, match_id=match_id)
                if stored is not None and not stored.empty:
                    latest = stored.sort_values("last_updated").iloc[-1]
                    if not odds_are_fresh(latest.get("last_updated")):
                        message = (
                            "Stored odds are stale "
                            f"(older than {odds_staleness_hours():g} hours) and no fresh price was available."
                        )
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
