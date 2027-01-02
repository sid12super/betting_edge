"""Deprecated compatibility wrapper around betting_edge.data providers and repository.

Existing callers can keep importing DataAgent from this module. New code should
use betting_edge.data.providers and betting_edge.data.repository directly.
Live-odds matching lives in betting_edge.agents.odds.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from betting_edge.config import DB_PATH, get_secret
from betting_edge.data import repository
from betting_edge.data.providers import OddsAgent, fetch_matches as fetch_provider_matches
from betting_edge.data.providers import sport_request_config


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
        from betting_edge.agents.odds import fetch_odds_for_match

        if self.odds_agent is None:
            db_odds = repository.get_latest_odds_tuple(match_id, self.db_path)
            if db_odds:
                return {
                    "home_team_odds": db_odds[0],
                    "away_team_odds": db_odds[1],
                    "draw_odds": db_odds[2],
                }
            self.logger.error("OddsAgent not initialized. Cannot fetch live odds.")
            return None

        return fetch_odds_for_match(
            match_id,
            db_path=self.db_path,
            odds_agent=self.odds_agent,
        )

    def get_recent_matches(self, team_id: int, limit: int = 5) -> List[Dict]:
        return repository.get_recent_matches(team_id, limit, self.db_path)
