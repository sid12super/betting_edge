"""Deprecated compatibility wrapper around betting_edge.data providers and repository.

Existing callers can keep importing DataAgent from this module. New code should
use betting_edge.data.providers and betting_edge.data.repository directly.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from betting_edge.config import (
    DB_PATH,
    FINISHED_MATCH_STATUSES,
    get_secret,
    odds_api_sport_key,
)
from betting_edge.data import repository
from betting_edge.data.providers import OddsAgent, fetch_matches as fetch_provider_matches
from betting_edge.data.providers import sport_request_config
from betting_edge.data.team_names import normalize_team_name


class DataAgent:
    """
    Data Agent for fetching and managing sports data.
    Provides tools for API fetching, storage, SQL-Augmented Context retrieval,
    and fetching live bookmaker odds.
    """

    def __init__(
        self,
        sport_type: str = "football",
        db_path: str = DB_PATH,
        odds_api_key: Optional[str] = None,
    ):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        self.logger = logging.getLogger(__name__)

        api_keys = {
            "football": get_secret("API_KEY_FOOTBALL"),
            "college_football": get_secret("API_KEY_CFB"),
            "basketball": get_secret("API_KEY_BASKETBALL"),
        }

        self.sport_type = sport_type
        self.api_key = api_keys.get(sport_type)

        if not self.api_key:
            self.api_key = get_secret("API_KEY_FOOTBALL_DATA")

        if not self.api_key:
            raise ValueError(
                f"API key for {sport_type} not found. Check Streamlit secrets or your .env file."
            )

        request_config = sport_request_config(sport_type, api_key=self.api_key)
        self.base_url = request_config["base_url"]
        self.headers = request_config["headers"]

        self.db_path = db_path
        self._init_database()

        if odds_api_key:
            try:
                self.odds_agent = OddsAgent(api_key=odds_api_key)
                self.logger.info("OddsAgent initialized successfully within DataAgent.")
            except ValueError as e:
                self.logger.error(f"Failed to initialize OddsAgent: {e}")
                self.odds_agent = None
        else:
            self.logger.warning(
                "No ODDS_API_KEY provided to DataAgent. Odds fetching functionality will be limited."
            )
            self.odds_agent = None

    def _init_database(self):
        """Initialize SQLite database with required schemas."""
        repository.init_database(self.db_path)
        self.logger.info(f"Database initialized at {self.db_path}")

    def fetch_matches(
        self,
        league_id: int = None,
        season: int = None,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        year: Optional[int] = None,
        week: Optional[int] = None,
    ) -> List[Dict]:
        del from_date, to_date
        return fetch_provider_matches(
            sport_type=self.sport_type,
            api_key=self.api_key,
            league_id=league_id,
            season=season,
            year=year,
            week=week,
            logger=self.logger,
        )

    def _fetch_football_data_org(self, competition_code: str, season: int) -> List[Dict]:
        from betting_edge.data.providers import fetch_football_matches

        return fetch_football_matches(
            competition_code=competition_code,
            season=season,
            base_url=self.base_url,
            headers=self.headers,
            logger=self.logger,
        )

    def _fetch_college_data(
        self, path: str, year: int, week: Optional[int] = None
    ) -> List[Dict]:
        from betting_edge.data.providers import fetch_college_games

        del path
        return fetch_college_games(
            sport_type=self.sport_type,
            year=year,
            base_url=self.base_url,
            headers=self.headers,
            week=week,
            logger=self.logger,
        )

    def store_match(self, match_data: Dict):
        try:
            repository.store_match(match_data, self.sport_type, self.db_path)
        except Exception as e:
            self.logger.error(f"Error storing match: {e}")

    def _safe_fetch_one(self, query: str, params: tuple) -> Dict:
        """Safely executes a query and returns a dictionary or an empty dict {}."""
        try:
            return repository._safe_fetch_one(query, params, self.db_path)
        except Exception as e:
            self.logger.error(f"SQL Error in safe_fetch: {e}")
            return {}

    def get_full_match_context(self, match_id: int) -> Dict:
        """
        Retrieves all necessary structured data for the Recommendation Agent.
        """
        return repository.get_full_match_context(match_id, self.db_path)

    def fetch_odds(self, match_id: int) -> Optional[Dict[str, float]]:
        """
        Fetches the latest bookmaker odds for a given match_id.
        Tries to get from DB first, if not found or stale, fetches from Odds API.
        Returns None for finished matches (no live odds available).
        """
        if self.odds_agent is None:
            self.logger.error("OddsAgent not initialized. Cannot fetch live odds.")
            return None

        db_odds = repository.get_latest_odds_tuple(match_id, self.db_path)
        if db_odds:
            self.logger.info(f"Using database odds for match ID {match_id}.")
            return {
                "home_team_odds": db_odds[0],
                "away_team_odds": db_odds[1],
                "draw_odds": db_odds[2],
            }

        match_details = repository.get_match_odds_lookup(match_id, self.db_path)
        if not match_details:
            self.logger.warning(
                f"Match ID {match_id} not found in database to fetch live odds."
            )
            return None

        home_team, away_team, sport_type_from_db, league_name, match_status = match_details

        if match_status and match_status.upper() in FINISHED_MATCH_STATUSES:
            self.logger.info(
                f"Match ID {match_id} ({home_team} vs {away_team}) is already finished. Skipping odds fetch."
            )
            return None

        odds_api_sport = odds_api_sport_key(sport_type_from_db, league_name)
        if not odds_api_sport:
            self.logger.error(
                f"Unable to determine Odds API sport key for {sport_type_from_db}."
            )
            return None

        self.logger.info(
            f"🔍 DataAgent: Calling OddsAgent for '{home_team} vs {away_team}' "
            f"(League: '{league_name}') with Odds API sport key: '{odds_api_sport}'..."
        )

        odds_data_from_api = self.odds_agent.get_upcoming_odds(
            sport=odds_api_sport,
            regions="us,eu,au,uk",
            markets="h2h",
        )

        if not odds_data_from_api and odds_api_sport == "soccer_uefa_champs_league":
            self.logger.info(
                f"   ⚠️ No results for '{odds_api_sport}', trying generic 'soccer' fallback..."
            )
            odds_data_from_api = self.odds_agent.get_upcoming_odds(
                sport="soccer",
                regions="us,eu,au,uk",
                markets="h2h",
            )
            odds_api_sport = "soccer"

        if not odds_data_from_api:
            self.logger.warning(
                f"No raw odds data returned from Odds API for {home_team} vs {away_team} using sport key '{odds_api_sport}'."
            )
            return None

        target_match_odds = None
        home_normalized = normalize_team_name(home_team)
        away_normalized = normalize_team_name(away_team)

        self.logger.info(
            f"DEBUG: Looking for normalized match: '{home_normalized}' vs '{away_normalized}'"
        )
        self.logger.info(f"DEBUG: Total API events returned: {len(odds_data_from_api)}")
        if odds_data_from_api:
            self.logger.info(
                f"DEBUG: Sample API teams (first 3): {[(e.get('home_team'), e.get('away_team')) for e in odds_data_from_api[:3]]}"
            )

        for event in odds_data_from_api:
            event_home_normalized = normalize_team_name(event.get("home_team", ""))
            event_away_normalized = normalize_team_name(event.get("away_team", ""))

            home_match = (
                (home_normalized == event_home_normalized)
                or (home_normalized in event_home_normalized)
                or (event_home_normalized in home_normalized)
            )
            away_match = (
                (away_normalized == event_away_normalized)
                or (away_normalized in event_away_normalized)
                or (event_away_normalized in away_normalized)
            )

            if home_match and away_match:
                target_match_odds = event
                self.logger.info(
                    f"✅ DataAgent: Matched API event '{event['home_team']} vs {event['away_team']}' for DB match '{home_team} vs {away_team}'."
                )
                break
            else:
                self.logger.debug(
                    f"DEBUG: No match - API event: '{event_home_normalized}' vs '{event_away_normalized}' | DB teams: '{home_normalized}' vs '{away_normalized}'"
                )

        if not target_match_odds:
            self.logger.warning(
                f"❌ DataAgent: Could not find odds for '{home_team} vs {away_team}' in API response."
            )
            self.logger.info(f"   League: {league_name} | Sport Key: {odds_api_sport}")
            self.logger.info(
                f"   API returned {len(odds_data_from_api)} matches but none matched the team names."
            )
            self.logger.info(
                "   This match may not have live odds available from The Odds API yet."
            )
            return None

        odds_to_store = {"home_team_odds": None, "draw_odds": None, "away_team_odds": None}

        bookmakers = target_match_odds.get("bookmakers", [])
        if not bookmakers:
            self.logger.warning(
                f"No bookmakers found for match {home_team} vs {away_team} in API response."
            )
            return None

        for bookmaker in bookmakers:
            for market in bookmaker.get("markets", []):
                if market.get("key") == "h2h":
                    temp_odds = {"home": None, "draw": None, "away": None}
                    for outcome in market.get("outcomes", []):
                        name = outcome.get("name", "").lower()
                        price = outcome.get("price")
                        outcome_normalized = normalize_team_name(name)

                        if (
                            outcome_normalized == home_normalized
                            or home_normalized in outcome_normalized
                            or outcome_normalized in home_normalized
                        ):
                            temp_odds["home"] = price
                        elif (
                            outcome_normalized == away_normalized
                            or away_normalized in outcome_normalized
                            or outcome_normalized in away_normalized
                        ):
                            temp_odds["away"] = price
                        elif name == "draw":
                            temp_odds["draw"] = price

                    if temp_odds["home"] is not None and temp_odds["away"] is not None:
                        if sport_type_from_db == "football" and temp_odds["draw"] is None:
                            continue

                        odds_to_store["home_team_odds"] = temp_odds["home"]
                        odds_to_store["away_team_odds"] = temp_odds["away"]
                        odds_to_store["draw_odds"] = temp_odds["draw"]

                        try:
                            repository.store_odds(
                                match_id,
                                bookmaker.get("title", "Unknown Bookmaker"),
                                odds_to_store["home_team_odds"],
                                odds_to_store["draw_odds"],
                                odds_to_store["away_team_odds"],
                                self.db_path,
                            )
                            self.logger.info(
                                f"Stored H2H odds from {bookmaker.get('title', 'Unknown')} for match ID {match_id}."
                            )
                        except Exception as e:
                            self.logger.error(
                                f"Error storing odds for match ID {match_id}: {e}"
                            )

                        self.logger.info(
                            f"✅ DataAgent: Extracted and stored odds for '{home_team} vs {away_team}': {odds_to_store}"
                        )
                        return odds_to_store

        self.logger.warning(
            f"Could not find complete H2H odds for '{home_team} vs {away_team}' from any bookmaker "
            f"in the API response for sport key '{odds_api_sport}'."
        )
        return None

    def get_recent_matches(self, team_id: int, limit: int = 5) -> List[Dict]:
        return repository.get_recent_matches(team_id, limit, self.db_path)
