"""Live-odds lookup and team-name matching for a stored match.

HTTP stays in betting_edge.data.providers. This module owns the workflow that
used to live on DataAgent.fetch_odds: DB cache, finished-match skip, Odds API
fetch, and fuzzy event matching.
"""

from __future__ import annotations

from typing import Dict, Optional

from betting_edge.config import (
    DB_PATH,
    FINISHED_MATCH_STATUSES,
    get_secret,
    odds_api_sport_key,
)
from betting_edge.data import repository
from betting_edge.data.providers import OddsAgent
from betting_edge.data.team_names import normalize_team_name
from security import safe_log


def _names_match(left: str, right: str) -> bool:
    return left == right or left in right or right in left


def match_odds_event(events, home_team: str, away_team: str) -> Optional[Dict]:
    """Return the Odds API event whose teams match the stored fixture."""
    home_normalized = normalize_team_name(home_team)
    away_normalized = normalize_team_name(away_team)
    for event in events or []:
        event_home = normalize_team_name(event.get("home_team", ""))
        event_away = normalize_team_name(event.get("away_team", ""))
        if _names_match(home_normalized, event_home) and _names_match(away_normalized, event_away):
            return event
    return None


def extract_h2h_odds(
    event: Dict,
    home_team: str,
    away_team: str,
    sport_type: str,
) -> Optional[Dict[str, Optional[float]]]:
    """Pick the first complete h2h bookmaker line from a matched Odds API event."""
    home_normalized = normalize_team_name(home_team)
    away_normalized = normalize_team_name(away_team)
    for bookmaker in event.get("bookmakers", []) or []:
        for market in bookmaker.get("markets", []) or []:
            if market.get("key") != "h2h":
                continue
            temp_odds = {"home": None, "draw": None, "away": None}
            for outcome in market.get("outcomes", []) or []:
                name = outcome.get("name", "")
                price = outcome.get("price")
                outcome_normalized = normalize_team_name(name)
                if _names_match(home_normalized, outcome_normalized):
                    temp_odds["home"] = price
                elif _names_match(away_normalized, outcome_normalized):
                    temp_odds["away"] = price
                elif str(name).lower() == "draw":
                    temp_odds["draw"] = price
            if temp_odds["home"] is None or temp_odds["away"] is None:
                continue
            if sport_type == "football" and temp_odds["draw"] is None:
                continue
            return {
                "home_team_odds": temp_odds["home"],
                "away_team_odds": temp_odds["away"],
                "draw_odds": temp_odds["draw"],
                "bookmaker": bookmaker.get("title", "Unknown Bookmaker"),
            }
    return None


def fetch_odds_for_match(
    match_id: int,
    db_path: str = DB_PATH,
    odds_agent: Optional[OddsAgent] = None,
    odds_api_key: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    """Return home/away/draw decimal odds for a stored match, or None."""
    db_odds = repository.get_latest_odds_tuple(match_id, db_path)
    if db_odds:
        safe_log(f"Using database odds for match ID {match_id}.")
        return {
            "home_team_odds": db_odds[0],
            "away_team_odds": db_odds[1],
            "draw_odds": db_odds[2],
        }

    match_details = repository.get_match_odds_lookup(match_id, db_path)
    if not match_details:
        safe_log(f"Match ID {match_id} not found in database to fetch live odds.")
        return None

    home_team, away_team, sport_type_from_db, league_name, match_status = match_details
    if match_status and str(match_status).upper() in FINISHED_MATCH_STATUSES:
        safe_log(
            f"Match ID {match_id} ({home_team} vs {away_team}) is already finished. Skipping odds fetch."
        )
        return None

    odds_api_sport = odds_api_sport_key(sport_type_from_db, league_name)
    if not odds_api_sport:
        safe_log(f"Unable to determine Odds API sport key for {sport_type_from_db}.")
        return None

    agent = odds_agent
    if agent is None:
        api_key = odds_api_key if odds_api_key is not None else get_secret("ODDS_API_KEY")
        if not api_key:
            safe_log("ODDS_API_KEY is not set. Cannot fetch live odds.")
            return None
        try:
            agent = OddsAgent(api_key=api_key)
        except ValueError as exc:
            safe_log(f"Failed to initialize OddsAgent: {exc}")
            return None

    odds_data_from_api = agent.get_upcoming_odds(
        sport=odds_api_sport,
        regions="us,eu,au,uk",
        markets="h2h",
    )
    if not odds_data_from_api and odds_api_sport == "soccer_uefa_champs_league":
        safe_log("No Champions League odds returned; trying generic soccer fallback.")
        odds_data_from_api = agent.get_upcoming_odds(
            sport="soccer",
            regions="us,eu,au,uk",
            markets="h2h",
        )
        odds_api_sport = "soccer"

    if not odds_data_from_api:
        safe_log(
            f"No raw odds data returned from Odds API for {home_team} vs {away_team} "
            f"using sport key '{odds_api_sport}'."
        )
        return None

    target_match_odds = match_odds_event(odds_data_from_api, home_team, away_team)
    if not target_match_odds:
        safe_log(
            f"Could not find odds for '{home_team} vs {away_team}' in API response "
            f"({len(odds_data_from_api)} events, sport key '{odds_api_sport}')."
        )
        return None

    extracted = extract_h2h_odds(
        target_match_odds, home_team, away_team, sport_type_from_db
    )
    if not extracted:
        safe_log(
            f"Could not find complete H2H odds for '{home_team} vs {away_team}' "
            f"from any bookmaker for sport key '{odds_api_sport}'."
        )
        return None

    try:
        repository.store_odds(
            match_id,
            extracted.get("bookmaker") or "Unknown Bookmaker",
            extracted["home_team_odds"],
            extracted["draw_odds"],
            extracted["away_team_odds"],
            db_path,
        )
    except Exception as exc:
        safe_log(f"Error storing odds for match ID {match_id}: {exc}")

    return {
        "home_team_odds": extracted["home_team_odds"],
        "away_team_odds": extracted["away_team_odds"],
        "draw_odds": extracted["draw_odds"],
    }
